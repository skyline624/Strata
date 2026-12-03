// src/magi2/kernels.cu - see kernels.cuh.  Targets sm_86 (mma.sync m16n8k32 s8, cp.async); the kernel bodies are empty below sm_80.
//
// Kernels (sm_86; measured on an RTX 3090 held at 250 W, memory clock 5001 MHz = ~450 GB/s in practice):
//  - rq256_kernel: rotation (H256 butterflies in registers, one shared-memory exchange per group) + per-row int8 quantization, one half-warp per group, the
//    output bit-identical to rot_quant_kernel (the first version, one block per row and a barrier per butterfly level, kept for the other group sizes and as
//    the test reference);
//  - gemm_dense_kernel: 128 x 256 / 256 x 128 block tiles, 64 x 64 warp tiles, swizzled 64-byte smem rows, ldmatrix fragments double-buffered across k32 steps,
//    scales staged in smem, bf16 output staged through smem for 16-byte stores;
//  - gemm_s8_kernel: the first-version 128 x 128 kernel, still the one of the grouped MoE modes (GU, DOWN) - two blocks per SM, tile-major 1D grid, one
//    64-byte TileDesc per tile (scan_kernel), row / output scales fetched with cp.async during the mainloop - and the fallback (MAGI2_DENSE=-1) of the dense one.
// Layout of gemm_s8_kernel: a block computes a 128 x 128 tile with 8 warps (2 along M x 4 along N, warp tile 64 x 32 =
// 4 x 4 mma m16n8k32), K in steps of 64 through a cp.async ring.  A (activations, rows) and B (weights, one row per output)
// are both stored [rows][k] so the same smem layout serves both: rows of 64 bytes padded to 80 (conflict-free 32-bit fragment loads).
// Fragments (PTX m16n8k32, s8): a0/a1 = A rows g / g+8 at k 4*tig..+3, a2/a3 = the same at k 16 + 4*tig; b0/b1 = B row (output) g at
// k 4*tig.. and 16 + 4*tig; c0/c1 = row g, columns 2*tig, 2*tig+1; c2/c3 = row g+8 (g = lane >> 2, tig = lane & 3).
// The grouped variants (GU, DOWN) are the same kernel with the rows of one expert's tile and that expert's weights (moe_fused.cu's
// scheme: counts / scan / placement on the GPU, a tile list, one launch for all experts).
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "kernels.cuh"

namespace magi2::k {

size_t& budget_used() { static thread_local size_t v = 0; return v; }
size_t& budget_limit() { static thread_local size_t v = size_t(900) << 20; return v; }

namespace {

void launch_ck(const char* what) { ck(cudaGetLastError(), what); }

// cudaFuncSetAttribute is per device: the "done" flags of the kernels needing more than 48 KiB of dynamic shared memory are indexed by the current device
int cur_device() {
    int d = 0;
    cudaGetDevice(&d);
    return d < 0 ? 0 : d > 15 ? 15 : d;
}

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <typename T> __device__ __forceinline__ float ldf(const T* p);
template <> __device__ __forceinline__ float ldf<bf16>(const bf16* p) { return __bfloat162float(*p); }
template <> __device__ __forceinline__ float ldf<float>(const float* p) { return *p; }
// 4 consecutive elements (the pointer is 8-byte aligned for bf16, 16 for float: K % 4 == 0 and rows start at multiples of K)
__device__ __forceinline__ void ld4(const bf16* p, float (&o)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    o[0] = __uint_as_float(u.x << 16); o[1] = __uint_as_float(u.x & 0xffff0000u);
    o[2] = __uint_as_float(u.y << 16); o[3] = __uint_as_float(u.y & 0xffff0000u);
}
__device__ __forceinline__ void ld4(const float* p, float (&o)[4]) {
    const float4 f = *reinterpret_cast<const float4*>(p);
    o[0] = f.x; o[1] = f.y; o[2] = f.z; o[3] = f.w;
}
template <typename T> __device__ __forceinline__ void stf(T* p, float v);
template <> __device__ __forceinline__ void stf<bf16>(bf16* p, float v) { *p = __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ void stf<float>(float* p, float v) { *p = v; }

// gate * sigmoid(1.702 gate) * (lin + 1), gate <= 7, lin in [-7, 7]  (model.py swiglu7_pair)
__device__ __forceinline__ float swiglu7f(float gate, float lin) {
    gate = fminf(gate, 7.0f);
    lin = fminf(fmaxf(lin, -7.0f), 7.0f);
    return gate * (1.0f / (1.0f + expf(-1.702f * gate))) * (lin + 1.0f);
}

// ======================================================================================================================================
// rotation + quantization
// ======================================================================================================================================
template <typename TIn, bool PORT, int PLANES>
__global__ void rot_quant_kernel(const TIn* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s, bf16* __restrict__ xr, int K, int g) {
    extern __shared__ float v[];
    __shared__ float red[32];
    const int row = blockIdx.x, tid = threadIdx.x, nthr = blockDim.x;
    const TIn* xp = x + (size_t) row * K;
    for (int i = 4 * tid; i < K; i += 4 * nthr) {
        float t4[4];
        ld4(xp + i, t4);
        *reinterpret_cast<float4*>(v + i) = make_float4(t4[0], t4[1], t4[2], t4[3]);
    }
    // H = H4 (x) H4 ... / sqrt(g): H4 along each base-4 digit of the index inside the group, one 4-tuple per thread and level
    const int per = g >> 2, ntup = K >> 2;
    for (int sd = 1; sd < g; sd <<= 2) {
        __syncthreads();
        for (int t = tid; t < ntup; t += nthr) {
            const int grp = t / per, u = t - grp * per, lo = u % sd, hi = u / sd;
            const int b = grp * g + hi * 4 * sd + lo;
            const float a0 = v[b], a1 = v[b + sd], a2 = v[b + 2 * sd], a3 = v[b + 3 * sd];
            v[b] = a0 + a1 + a2 - a3;
            v[b + sd] = a0 + a1 - a2 + a3;
            v[b + 2 * sd] = a0 - a1 + a2 + a3;
            v[b + 3 * sd] = -a0 + a1 + a2 + a3;
        }
    }
    __syncthreads();
    const float inv = g == 4 ? 0.5f : g == 16 ? 0.25f : g == 64 ? 0.125f : 0.0625f;   // 1/sqrt(g), exact
    float amax = 0.0f;
    for (int i = 4 * tid; i < K; i += 4 * nthr) {
        float4 y4 = *reinterpret_cast<float4*>(v + i);
        float* y = &y4.x;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            y[e] *= inv;
            if (PORT) y[e] = bf16r(y[e]);   // the reference rotates in bf16: one rounding of the fp32-accumulated sum
            amax = fmaxf(amax, fabsf(y[e]));
        }
        *reinterpret_cast<float4*>(v + i) = y4;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((tid & 31) == 0) red[tid >> 5] = amax;
    __syncthreads();
    amax = 0.0f;
    for (int w = 0; w < (nthr >> 5); ++w) amax = fmaxf(amax, red[w]);
    const float sc = fmaxf(amax / 127.0f, 1e-30f);
    if (tid == 0) s[row] = sc;
    const float sb = bf16r(sc);   // PORT: x / scale.to(bf16)
    int8_t* qp = q + (size_t) row * PLANES * K;
    for (int i = 4 * tid; i < K; i += 4 * nthr) {
        const float4 y4 = *reinterpret_cast<const float4*>(v + i);
        const float* y = &y4.x;
        if (xr) {
            __nv_bfloat162 lo = __floats2bfloat162_rn(y[0], y[1]), hi = __floats2bfloat162_rn(y[2], y[3]);
            uint2 u = make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
            *reinterpret_cast<uint2*>(xr + (size_t) row * K + i) = u;
        }
        uint32_t pk1 = 0, pk2 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float r;
            if (PORT) r = bf16r(y[e] / sb);   // bf16 division: fp32 quotient rounded to bf16
            else r = y[e] / sc;
            const int q1 = max(-128, min(127, (int) rintf(r)));
            pk1 |= (uint32_t)(q1 & 0xff) << (8 * e);
            if (PLANES == 2) {
                const float res = (y[e] - (float) q1 * sc) * (128.0f / sc);   // |res| <= 64
                pk2 |= (uint32_t)(max(-128, min(127, (int) rintf(res))) & 0xff) << (8 * e);
            }
        }
        *reinterpret_cast<uint32_t*>(qp + i) = pk1;
        if (PLANES == 2) *reinterpret_cast<uint32_t*>(qp + K + i) = pk2;
    }
}

// --------------------------------------------------------------------------------------------------------------------------------------
// fast path, K % 256 == 0 (the rotation group is 256 whatever K is): no block-wide barrier per butterfly level.
// A half-warp (16 lanes) owns one 256-group: lane l holds the 16 contiguous elements [16 l, 16 l + 16) in registers and does the first two base-4
// levels (strides 1, 4) there; one exchange through shared memory (padded so that both the float4 stores and the strided reads are conflict-free)
// gives it the 16 elements l + 16 j for the last two levels (strides 16, 64).  The arithmetic - every H4 butterfly, in the same order, the same
// roundings - is the one of rot_quant_kernel above, so the outputs are bit-identical.  A row's groups sit in the half-warps of the block (16 half-warps;
// a row needs G = K / 256 of them, or 16 half-warps looping over GPH groups each when G > 16); the row's absmax is the only block-level step (one barrier).
// The rotated values stay in registers until the scale is known; the int8 result is packed through shared memory into 16-byte coalesced stores.
// --------------------------------------------------------------------------------------------------------------------------------------
struct RqLd { int x, q, s; };   // elements between the rows of x, of q, of s (K, planes * K, 1 when the rows are contiguous)
constexpr int RQ_HW_WORDS = 304;   // shared words per half-warp: 256 floats + 4 pad words per 32, then 16 more so that two half-warps use opposite banks

__device__ __forceinline__ void h4(float& r0, float& r1, float& r2, float& r3) {
    // the same four IEEE expressions as rot_quant_kernel, with the two shared partial results written once: -a0 + a1 == -(a0 - a1) exactly
    const float a0 = r0, a1 = r1, a2 = r2, a3 = r3;
    const float s01 = a0 + a1, d01 = a0 - a1;
    r0 = (s01 + a2) - a3;
    r1 = (s01 - a2) + a3;
    r2 = (d01 + a2) + a3;
    r3 = (a2 - d01) + a3;
}
// two floats -> bf16x2 (one conversion instruction) -> the two rounded values as floats
__device__ __forceinline__ void bf16r2(float& a, float& b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    const uint32_t w = *reinterpret_cast<const uint32_t*>(&p);
    a = __uint_as_float(w << 16);
    b = __uint_as_float(w & 0xffff0000u);
}
// 16 consecutive input elements, as loaded (bf16: two 16-byte loads; fp32: four)
template <typename TIn> struct Raw16;
template <> struct Raw16<bf16> {
    uint4 a, b;
    __device__ __forceinline__ void load(const bf16* p) { a = *reinterpret_cast<const uint4*>(p); b = *reinterpret_cast<const uint4*>(p + 8); }
    __device__ __forceinline__ void zero() { a = b = make_uint4(0, 0, 0, 0); }
    __device__ __forceinline__ void unpack(float (&o)[16]) const {
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) { o[2 * i] = __uint_as_float(w[i] << 16); o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
    }
};
template <> struct Raw16<float> {
    float4 f[4];
    __device__ __forceinline__ void load(const float* p) {
#pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = *reinterpret_cast<const float4*>(p + 4 * i);
    }
    __device__ __forceinline__ void zero() {
#pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __device__ __forceinline__ void unpack(float (&o)[16]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) { o[4 * i] = f[i].x; o[4 * i + 1] = f[i].y; o[4 * i + 2] = f[i].z; o[4 * i + 3] = f[i].w; }
    }
};

// RIT: row slots per block (all their loads are issued before the first one is processed: the latency of the next rows hides behind the work on the current)
template <typename TIn, bool PORT, int PLANES, int GPH, int RIT>
__global__ void __launch_bounds__(256) rq256_kernel(const TIn* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ s, bf16* __restrict__ xr, int rows, int K, RqLd ld) {
    __shared__ __align__(16) float scr[16][RQ_HW_WORDS];
    __shared__ float red[2][16];
    const int tid = threadIdx.x, hw = tid >> 4, l = tid & 15;
    const int G = K >> 8, HPR = G < 16 ? G : 16, RPB = 16 / HPR;
    const int rib = hw / HPR, hr = hw - rib * HPR;
    const int row0 = blockIdx.x * RPB * RIT + rib;
    float* const sc_hw = scr[hw];
    uint8_t* const sb_hw = reinterpret_cast<uint8_t*>(sc_hw);

    Raw16<TIn> raw[RIT][GPH];
#pragma unroll
    for (int ri = 0; ri < RIT; ++ri)
#pragma unroll
        for (int gi = 0; gi < GPH; ++gi) {
            const int row = row0 + ri * RPB, grp = hr + HPR * gi;
            if (rib < RPB && row < rows && grp < G) raw[ri][gi].load(x + (size_t) row * ld.x + (size_t) grp * 256 + 16 * l);
            else raw[ri][gi].zero();
        }

#pragma unroll
    for (int ri = 0; ri < RIT; ++ri) {
        const int row = row0 + ri * RPB;
        const bool active = rib < RPB && row < rows;
        float y[GPH][16];
        float amax = 0.0f;
#pragma unroll
        for (int gi = 0; gi < GPH; ++gi) {
            float v[16];
            raw[ri][gi].unpack(v);
            // strides 1 and 4 (digits d0, d1 of the index), elements e = d0 + 4 d1
#pragma unroll
            for (int t = 0; t < 4; ++t) h4(v[4 * t], v[4 * t + 1], v[4 * t + 2], v[4 * t + 3]);
#pragma unroll
            for (int k = 0; k < 4; ++k) h4(v[k], v[k + 4], v[k + 8], v[k + 12]);
            // exchange: element i = 16 l + e goes to word i + 4 (i >> 5); lane l reads the elements l + 16 j
#pragma unroll
            for (int c = 0; c < 4; ++c)
                *reinterpret_cast<float4*>(sc_hw + 16 * l + 4 * c + 4 * (l >> 1)) = make_float4(v[4 * c], v[4 * c + 1], v[4 * c + 2], v[4 * c + 3]);
            __syncwarp();
            float u[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) u[j] = sc_hw[l + 16 * j + 4 * (j >> 1)];
            __syncwarp();
            // strides 16 and 64: j = d2 + 4 d3
#pragma unroll
            for (int d3 = 0; d3 < 4; ++d3) h4(u[4 * d3], u[4 * d3 + 1], u[4 * d3 + 2], u[4 * d3 + 3]);
#pragma unroll
            for (int d2 = 0; d2 < 4; ++d2) h4(u[d2], u[d2 + 4], u[d2 + 8], u[d2 + 12]);
#pragma unroll
            for (int j = 0; j < 16; ++j) u[j] *= 0.0625f;   // 1 / sqrt(256), exact
            if (PORT) {   // the reference rotates in bf16: one rounding of the fp32-accumulated sum
#pragma unroll
                for (int j = 0; j < 16; j += 2) bf16r2(u[j], u[j + 1]);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                y[gi][j] = u[j];
                amax = fmaxf(amax, fabsf(u[j]));
            }
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (l == 0) red[ri & 1][hw] = amax;
        __syncthreads();
        float ramax = 0.0f;
        for (int t = 0; t < HPR; ++t) ramax = fmaxf(ramax, red[ri & 1][rib * HPR + t]);
        const float sc = fmaxf(ramax / 127.0f, 1e-30f);
        if (active && hr == 0 && l == 0) s[(size_t) row * ld.s] = sc;
        const float sbf = bf16r(sc);   // PORT: x / scale.to(bf16)
        const float rcp = __frcp_rn(sbf);

#pragma unroll
        for (int gi = 0; gi < GPH; ++gi) {
            const int grp = hr + HPR * gi;
            const bool ok = active && grp < G;
            if (xr && ok) {
#pragma unroll
                for (int j = 0; j < 16; ++j) xr[(size_t) row * K + (size_t) grp * 256 + l + 16 * j] = __float2bfloat16_rn(y[gi][j]);
            }
            if (PORT) {
                // x / scale.to(bf16): the reference divides two bf16 values (fp32 quotient rounded to bf16).  Both operands have 8 significant bits, so the exact
                // quotient is either representable in bf16 or at least 2^-18 (relative) away from every rounding midpoint: the rounded quotient is the same
                // for any estimate within 2^-22, y * (1 / scale) in particular (checked exhaustively on the mantissas by test-ops).  rint by the 1.5 * 2^23 trick
                // (round to nearest even, exact for |r| < 2^22), the int8 is the low byte.
#pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    float r0 = y[gi][j] * rcp, r1 = y[gi][j + 1] * rcp;
                    bf16r2(r0, r1);
                    r0 = fminf(fmaxf(r0, -128.0f), 127.0f) + 12582912.0f;
                    r1 = fminf(fmaxf(r1, -128.0f), 127.0f) + 12582912.0f;
                    sb_hw[l + 16 * j] = (uint8_t) __float_as_uint(r0);
                    sb_hw[l + 16 * (j + 1)] = (uint8_t) __float_as_uint(r1);
                }
            } else {
#pragma unroll
                for (int p = 0; p < PLANES; ++p) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int qv;
                        float r = y[gi][j] / sc;
                        qv = max(-128, min(127, (int) rintf(r)));
                        if (p == 1) {
                            const float res = (y[gi][j] - (float) qv * sc) * (128.0f / sc);   // |res| <= 64
                            qv = max(-128, min(127, (int) rintf(res)));
                        }
                        sb_hw[256 * p + l + 16 * j] = (uint8_t)(qv & 0xff);
                    }
                }
            }
            __syncwarp();
            if (ok) {
#pragma unroll
                for (int p = 0; p < PLANES; ++p)
                    *reinterpret_cast<uint4*>(q + (size_t) row * ld.q + (size_t) p * K + (size_t) grp * 256 + 16 * l) = *reinterpret_cast<const uint4*>(sb_hw + 256 * p + 16 * l);
            }
            __syncwarp();
        }
    }
}

template <typename TIn, bool PORT, int PLANES, int GPH, int RIT>
void launch_rq256_r(const TIn* x, int8_t* q, float* s, bf16* xr, int rows, int K, RqLd ld, int rpb, cudaStream_t st) {
    const unsigned blocks = (unsigned)((rows + rpb * RIT - 1) / (rpb * RIT));
    rq256_kernel<TIn, PORT, PLANES, GPH, RIT><<<blocks, 256, 0, st>>>(x, q, s, xr, rows, K, ld);
}

template <typename TIn, bool PORT, int PLANES>
void launch_rq256(const TIn* x, int8_t* q, float* s, bf16* xr, int rows, int K, RqLd ld, cudaStream_t st) {
    const int G = K >> 8, hpr = G < 16 ? G : 16, rpb = 16 / hpr, gph = (G + hpr - 1) / hpr;
    // RIT = 1: two or four row slots per block (loads of the next rows in flight during the work on the current one) gave no speed-up - the kernel runs at the
    // memory-system limit - and compute-sanitizer's racecheck flags the barrier pattern of the multi-slot variant, so only the one-slot kernel is launched
    if (gph == 1) launch_rq256_r<TIn, PORT, PLANES, 1, 1>(x, q, s, xr, rows, K, ld, rpb, st);
    else if (gph == 2) launch_rq256_r<TIn, PORT, PLANES, 2, 1>(x, q, s, xr, rows, K, ld, rpb, st);
    else launch_rq256_r<TIn, PORT, PLANES, 3, 1>(x, q, s, xr, rows, K, ld, rpb, st);
}

template <typename TIn>
void rot_quant_t(const TIn* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st, bool force_ref, RqLd ld = {0, 0, 1}) {
    if (rows <= 0) return;
    if (K <= 0 || K > 12288) throw std::runtime_error("rot_quant: K out of range");
    if (planes != 1 && planes != 2) throw std::runtime_error("rot_quant: planes must be 1 or 2");
    if (planes == 2 && f == Flavor::Port) throw std::runtime_error("rot_quant: two planes need Flavor::Fp32");
    const int g = group_size_for(K);
    const bool ref_env = std::getenv("MAGI2_ROTQ_REF") != nullptr;
    const bool aligned = (((uintptr_t) x | (uintptr_t) q) % 16) == 0;   // the fast path moves 16 bytes per access
    const bool strided = ld.x != 0;   // rows apart in x / q / s (one head's rows of the MoE input): the fast path only, it does not look at MAGI2_ROTQ_REF
    if (strided && !(g == 256 && aligned)) throw std::runtime_error("rot_quant: strided rows need K % 256 == 0 and 16-byte aligned x and q");
    if (!strided) ld = {K, planes * K, 1};
    if (g == 256 && (strided || (!force_ref && !ref_env)) && aligned) {
        if (f == Flavor::Port) launch_rq256<TIn, true, 1>(x, q, s, xr, rows, K, ld, st);
        else if (planes == 1) launch_rq256<TIn, false, 1>(x, q, s, xr, rows, K, ld, st);
        else launch_rq256<TIn, false, 2>(x, q, s, xr, rows, K, ld, st);
        launch_ck("rot_quant");
        return;
    }
    const int threads = std::min(256, std::max(32, ((K / 4) + 31) / 32 * 32));
    const size_t smem = size_t(K) * 4;
    if (smem + 256 > 49152) throw std::runtime_error("rot_quant: K too large for the one-block-per-row kernel (group size < 256)");
    if (f == Flavor::Port) rot_quant_kernel<TIn, true, 1><<<rows, threads, smem, st>>>(x, q, s, xr, K, g);
    else if (planes == 1) rot_quant_kernel<TIn, false, 1><<<rows, threads, smem, st>>>(x, q, s, xr, K, g);
    else rot_quant_kernel<TIn, false, 2><<<rows, threads, smem, st>>>(x, q, s, xr, K, g);
    launch_ck("rot_quant");
}

// ======================================================================================================================================
// int8 GEMM
// ======================================================================================================================================
constexpr int BM = 128, BN = 128, BK = 64, LDS = 80;   // cp.async ring depth ST (2..4) is a template parameter: 2 stages = 40 KiB, two blocks per SM
constexpr int GU_FEATS = 64;                           // features (of gate and of up) per GU block: 64 + 64 weight rows

enum { MODE_DENSE = 0, MODE_GU = 1, MODE_DOWN = 2 };

// one row tile of one expert (the scan kernel fills the list; the grouped kernels read their whole job in one 64-byte load)
struct TileDesc {
    int gid, row0, nrows, lrow;   // row0: first slot of the tile; lrow: its row in the group's hb / hq / yd (= row0 when the group is every head)
    const int8_t *wg, *wu, *wd;   // gate / up / down weights of the expert (null: not resident)
    const float *sg, *su, *sd;    // their per-output-row scales
};
static_assert(sizeof(TileDesc) == 64, "TileDesc is 64 bytes");

struct GemmArgs {
    const int8_t* A;
    const float* sx;
    int K, planes;
    // dense
    const int8_t* W;
    const float* sw;
    int M, N;
    void* out;
    int out_f32;
    // grouped (tab layout: cnt[E] | off[E+1] | fill[E] | ts[E+1]); tiles = TileDesc[cap_tiles]
    const int32_t* tab;
    int E, e0, e1;   // experts [e0, e1) are the ones with tiles in `tiles` (tile i of expert e at ts[e] - ts[e0] + i)
    const int2* tiles;
    const int32_t* src;
    bf16* hb;
    float* yd;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {   // bytes = 16, or 0 to zero-fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {   // 4 bytes, through L1
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const uint8_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}

// block-wide exclusive prefix sum (blockDim a multiple of 32, <= 1024); *total = the block's sum
__device__ int block_excl_sum(int v, int* total, int* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();   // sh is reused by the next call
    return r;
}
#endif

template <int MODE, int ST>
__global__ void __launch_bounds__(256, ST == 2 ? 2 : 1) gemm_s8_kernel(const GemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const As = smem;
    uint8_t* const Bs = smem + ST * BM * LDS;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int K = a.K, planes = a.planes, lda = planes * K;
    __shared__ float s_sx[BM], s_sw[BN];   // grouped modes: the row scales (gathered) and the output-row scales of this block, fetched with cp.async during the mainloop

    int m0 = 0, n0 = 0, nrows = BM, gid = 0, row0 = 0, lrow = 0;
    const int8_t* wB = a.W;
    const int8_t* wU = nullptr;
    const float* sB = a.sw;
    const float* sU = nullptr;
    if (MODE == MODE_DENSE) {
        const int grid_m = (a.M + BM - 1) / BM, grid_n = a.N / BN, GM = 8;
        const int npig = GM * grid_n, bid = blockIdx.x, grp = bid / npig;
        const int first_m = grp * GM, gsm = min(grid_m - first_m, GM), in_g = bid - grp * npig;
        m0 = (first_m + in_g % gsm) * BM;
        n0 = (in_g / gsm) * BN;
        nrows = min(BM, a.M - m0);
    } else {
        const int E = a.E;
        // 1D grid, tile-major: the feature blocks of one row tile are neighbours in the launch order, so the tile's gathered rows are read from DRAM once
        // (then from L2) and the weights of an expert stay hot for its tiles
        constexpr int NFB = MODE == MODE_GU ? kExpertHid / GU_FEATS : kExpertIn / BN;
        const int tile = blockIdx.x / NFB, fb = blockIdx.x - tile * NFB;
        const int32_t* ts = a.tab + 3 * E + 1;
        if (tile >= ts[a.e1] - ts[a.e0]) return;   // the number of tiles of the group
        const TileDesc td = reinterpret_cast<const TileDesc*>(a.tiles)[tile];
        gid = td.gid;
        row0 = td.row0;
        lrow = td.lrow;
        nrows = td.nrows;
        wB = MODE == MODE_GU ? td.wg : td.wd;
        sB = MODE == MODE_GU ? td.sg : td.sd;
        if (MODE == MODE_GU) { wU = td.wu; sU = td.su; }
        if (!wB || (MODE == MODE_GU && !wU)) return;   // expert not resident
        n0 = fb * (MODE == MODE_GU ? GU_FEATS : BN);
    }

    // loader: thread -> 16-byte chunk (tid & 3) of rows tid >> 2 and (tid >> 2) + 64 of the A tile and of the B tile
    const int lr = tid >> 2, lc = (tid & 3) * 16;
    const int8_t* ap[2];
    const int8_t* bp[2];
    int av[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int r = lr + 64 * c;
        av[c] = r < nrows ? 16 : 0;
        int arow = 0;
        if (r < nrows) arow = MODE == MODE_DENSE ? m0 + r : MODE == MODE_GU ? a.src[row0 + r] : lrow + r;
        ap[c] = a.A + (size_t) arow * lda + lc;
        if (MODE != MODE_DENSE && (tid & 3) == 0) {
            if (r < nrows) cp4(s_sx + r, a.sx + arow);
            else s_sx[r] = 0.0f;
        }
        if (MODE == MODE_GU) {   // smem weight row r: warp group r >> 5, then 16 gate rows, then the same 16 features of up
            const int w = r & 31, f = n0 + 16 * (r >> 5) + (w & 15);
            bp[c] = (w >= 16 ? wU : wB) + (size_t) f * K + lc;
        } else {
            bp[c] = wB + (size_t)(n0 + r) * K + lc;
        }
    }

    if (MODE == MODE_GU && tid < 2 * GU_FEATS) cp4(s_sw + tid, (tid < GU_FEATS ? sB + n0 + tid : sU + n0 + tid - GU_FEATS));
    if (MODE == MODE_DOWN && tid < BN) cp4(s_sw + tid, sB + n0 + tid);
    const int ktiles = planes * K / BK, k1 = K / BK;
    auto load_stage = [&](int stage, int kt) {
        const int kk = kt * BK, kb = kk >= K ? kk - K : kk;
        uint8_t* as = As + stage * BM * LDS;
        uint8_t* bs = Bs + stage * BN * LDS;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            cp16(as + (lr + 64 * c) * LDS + lc, ap[c] + kk, av[c]);
            cp16(bs + (lr + 64 * c) * LDS + lc, bp[c] + kb, 16);
        }
    };

    int acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < ktiles) load_stage(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < ktiles; ++kt) {
        cp_wait<ST - 2>();
        __syncthreads();
        const int nk = kt + ST - 1;
        if (nk < ktiles) load_stage(nk % ST, nk);
        cp_commit();
        const uint8_t* as = As + (kt % ST) * BM * LDS;
        const uint8_t* bs = Bs + (kt % ST) * BN * LDS;
        // fragments with ldmatrix.x4 (an 8x8 b16 matrix = 8 rows of 16 bytes): A (16 x 32 bytes) = rows 0-7 / 8-15 at k 0-15, then the same at k 16-31;
        // B = for two n8 tiles: tile j at k 0-15, tile j at k 16-31, tile j+1 at k 0-15, tile j+1 at k 16-31
        uint32_t af[2][4][4], bf[2][4][2];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ldsm4(af[ks][i], as + (64 * wm + 16 * i + (lane & 7) + 8 * ((lane >> 3) & 1)) * LDS + ks * 32 + 16 * (lane >> 4));
#pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                uint32_t r[4];
                ldsm4(r, bs + (32 * wn + 16 * pr + 8 * (lane >> 4) + (lane & 7)) * LDS + ks * 32 + 16 * ((lane >> 3) & 1));
                bf[ks][2 * pr][0] = r[0]; bf[ks][2 * pr][1] = r[1]; bf[ks][2 * pr + 1][0] = r[2]; bf[ks][2 * pr + 1][1] = r[3];
            }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_s8(acc[i][j], af[ks][i], bf[ks][j][0], bf[ks][j][1]);
        if (planes == 2 && kt + 1 == k1) {   // plane 1 done: its sum counts 128 times the residual plane's
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] <<= 7;
        }
    }
    cp_wait<0>();

    const float pscale = planes == 2 ? (1.0f / 128.0f) : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = 64 * wm + 16 * i + g + 8 * h;
            if (r >= nrows) continue;
            const float sxv = MODE == MODE_DENSE ? a.sx[m0 + r] * pscale : s_sx[r] * pscale;
            if (MODE == MODE_GU) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int fl = 16 * wn + 8 * j + 2 * tig, f = n0 + fl;
                    float o[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gt = bf16r(((float) acc[i][j][2 * h + e] * sxv) * s_sw[fl + e]);
                        const float up = bf16r(((float) acc[i][j + 2][2 * h + e] * sxv) * s_sw[GU_FEATS + fl + e]);
                        o[e] = swiglu7f(gt, up);
                    }
                    *(__nv_bfloat162*) (a.hb + (size_t)(lrow + r) * kExpertHid + f) = __floats2bfloat162_rn(o[0], o[1]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cl = 32 * wn + 8 * j + 2 * tig, c = n0 + cl;
                    const float sw0 = MODE == MODE_DENSE ? sB[c] : s_sw[cl], sw1 = MODE == MODE_DENSE ? sB[c + 1] : s_sw[cl + 1];
                    const float v0 = ((float) acc[i][j][2 * h] * sxv) * sw0;
                    const float v1 = ((float) acc[i][j][2 * h + 1] * sxv) * sw1;
                    if (MODE == MODE_DOWN) {
                        *(float2*) (a.yd + (size_t)(lrow + r) * kExpertIn + c) = make_float2(v0, v1);
                    } else if (a.out_f32) {
                        *(float2*) ((float*) a.out + (size_t)(m0 + r) * a.N + c) = make_float2(v0, v1);
                    } else {
                        *(__nv_bfloat162*) ((bf16*) a.out + (size_t)(m0 + r) * a.N + c) = __floats2bfloat162_rn(v0, v1);
                    }
                }
            }
        }
    }
#endif
}

template <int MODE, int ST>
void launch_gemm(dim3 grid, const GemmArgs& a, cudaStream_t st) {
    constexpr int SMEM = ST * (BM + BN) * LDS;
    static bool done[16] = {};
    if (!done[cur_device()]) {
        ck(cudaFuncSetAttribute(gemm_s8_kernel<MODE, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM), "cudaFuncSetAttribute");
        done[cur_device()] = true;
    }
    gemm_s8_kernel<MODE, ST><<<grid, 256, SMEM, st>>>(a);
}
// ring depth: 4 for the long K of the dense layers; the expert kernels (K = 256 and 1280) default to 2 (two blocks per SM) (env MAGI2_ST_DENSE / _GU /
// _DOWN override, for tuning)
int stages_of(const char* env, int def) {
    const char* v = std::getenv(env);
    const int n = v ? std::atoi(v) : def;
    return n < 2 ? 2 : n > 4 ? 4 : n;
}
template <int MODE>
void launch_mode(int stages, dim3 grid, const GemmArgs& a, cudaStream_t st) {
    if (stages == 2) launch_gemm<MODE, 2>(grid, a, st);
    else if (stages == 3) launch_gemm<MODE, 3>(grid, a, st);
    else launch_gemm<MODE, 4>(grid, a, st);
    launch_ck("gemm_s8");
}

// ======================================================================================================================================
// dense int8 GEMM, second version (the grouped MoE kernels above keep the first one)
// ======================================================================================================================================
// Block tile BM2 x BN2 (256 x 128 or 128 x 256), BK = 64, 8 warps each owning a 64 x 64 tile (4 x 8 mma m16n8k32), ST-stage cp.async ring, smem rows of
// 64 bytes with the 16-byte chunk index XOR-swizzled by (row >> 1) & 3 (ldmatrix and cp.async both conflict-free, no padding: 24 KiB per stage),
// fragments double-buffered across the two k32 steps of a stage (the next step's / stage's ldmatrix is issued before the current mma), the scale vectors
// staged in shared memory, bf16 output staged through shared memory for 16-byte coalesced stores.  Same arithmetic as gemm_s8_kernel (int32 accumulation,
// planes handling, epilogue expression order): the results are bit-identical.
template <int BM2, int BN2, int ST, int GM2>
struct DenseCfg {
    static constexpr int kWarpsM = BM2 / 64, kWarpsN = BN2 / 64;
    static_assert(kWarpsM * kWarpsN == 8, "8 warps of 64 x 64");
    static constexpr int kStageBytes = (BM2 + BN2) * 64;
    static constexpr int kSmem = ST * kStageBytes;
};

template <int BM2, int BN2, int ST, int GM2>
__global__ void __launch_bounds__(256, 1) gemm_dense_kernel(const GemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = DenseCfg<BM2, BN2, ST, GM2>;
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ float s_sx[BM2], s_sw[BN2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wm = warp / C::kWarpsN, wn = warp % C::kWarpsN;
    const int K = a.K, planes = a.planes, lda = planes * K;

    // tile of this block: groups of GM2 m-tiles sweep all the n-tiles (A stays in L2, each weight tile is read once per group)
    const int grid_m = (a.M + BM2 - 1) / BM2, grid_n = a.N / BN2;
    const int npig = GM2 * grid_n, bid = blockIdx.x, grp = bid / npig;
    const int first_m = grp * GM2, gsm = min(grid_m - first_m, GM2), in_g = bid - grp * npig;
    const int m0 = (first_m + in_g % gsm) * BM2, n0 = (in_g / gsm) * BN2;
    const int nrows = min(BM2, a.M - m0);

    const float pscale = planes == 2 ? (1.0f / 128.0f) : 1.0f;
    for (int i = tid; i < BM2; i += 256) s_sx[i] = i < nrows ? a.sx[m0 + i] * pscale : 0.0f;
    for (int i = tid; i < BN2; i += 256) s_sw[i] = a.sw[n0 + i];

    // loader: thread -> chunk (tid & 3) of rows (tid >> 2) + 64 j; the destination chunk is swizzled by (row >> 1) & 3 = (tid >> 3) & 3
    const int lc = (tid & 3) * 16, lrow = tid >> 2, dchunk = ((tid & 3) ^ ((tid >> 3) & 3)) * 16;
    const int8_t* ap[BM2 / 64];
    const int8_t* bp[BN2 / 64];
    int av[BM2 / 64];
#pragma unroll
    for (int j = 0; j < BM2 / 64; ++j) {
        const int r = lrow + 64 * j;
        av[j] = r < nrows ? 16 : 0;
        ap[j] = a.A + (size_t)(r < nrows ? m0 + r : 0) * lda + lc;
    }
#pragma unroll
    for (int j = 0; j < BN2 / 64; ++j) bp[j] = a.W + (size_t)(n0 + lrow + 64 * j) * K + lc;

    const int ktiles = planes * K / 64, k1 = K / 64;
    auto load_tile = [&](int stage, int kt) {
        const int kk = kt * 64, kb = kk >= K ? kk - K : kk;
        uint8_t* as = smem + stage * C::kStageBytes;
        uint8_t* bs = as + BM2 * 64;
#pragma unroll
        for (int j = 0; j < BM2 / 64; ++j) cp16(as + (lrow + 64 * j) * 64 + dchunk, ap[j] + kk, av[j]);
#pragma unroll
        for (int j = 0; j < BN2 / 64; ++j) cp16(bs + (lrow + 64 * j) * 64 + dchunk, bp[j] + kb, 16);
    };

    int acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

    // ldmatrix addressing.  A: matrices = rows 0-7 / 8-15 at k 0-15, then the same at k 16-31; B: tile 2p at k 0-15, 16-31, tile 2p+1 at k 0-15, 16-31.
    // The swizzle term (row >> 1) & 3 only depends on lane & 7 (the warp's row bases are multiples of 16).
    const int xr = (lane & 7) >> 1;
    const int a_row = 64 * wm + (lane & 7) + 8 * ((lane >> 3) & 1), a_ch = lane >> 4;
    const int b_row = 64 * wn + (lane & 7) + 8 * (lane >> 4), b_ch = (lane >> 3) & 1;
    const uint32_t a_base = (uint32_t) __cvta_generic_to_shared(smem) + a_row * 64, b_base = (uint32_t) __cvta_generic_to_shared(smem) + BM2 * 64 + b_row * 64;
    uint32_t fa[2][4][4], fb[2][8][2];
    auto load_frags = [&](int buf, int stage, int ks) {
        const uint32_t so = stage * C::kStageBytes;
        const uint32_t ao = a_base + so + (((2 * ks + a_ch) ^ xr) << 4), bo = b_base + so + (((2 * ks + b_ch) ^ xr) << 4);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(fa[buf][i][0]), "=r"(fa[buf][i][1]), "=r"(fa[buf][i][2]), "=r"(fa[buf][i][3])
                         : "r"(ao + i * 16 * 64));
#pragma unroll
        for (int p = 0; p < 4; ++p)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(fb[buf][2 * p][0]), "=r"(fb[buf][2 * p][1]), "=r"(fb[buf][2 * p + 1][0]), "=r"(fb[buf][2 * p + 1][1])
                         : "r"(bo + p * 16 * 64));
    };
    auto mma_all = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) mma_s8(acc[i][j], fa[buf][i], fb[buf][j][0], fb[buf][j][1]);
    };

#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < ktiles) load_tile(s, s);
        cp_commit();
    }
    cp_wait<ST - 2>();
    __syncthreads();
    load_frags(0, 0, 0);
    int rd = 0, wr = ST - 1;
    for (int kt = 0; kt < ktiles; ++kt) {
        load_frags(1, rd, 1);
        if (kt + ST - 1 < ktiles) load_tile(wr, kt + ST - 1);
        cp_commit();
        cp_wait<ST - 2>();
        __syncthreads();
        mma_all(0);
        if (++rd == ST) rd = 0;
        if (++wr == ST) wr = 0;
        if (kt + 1 < ktiles) load_frags(0, rd, 0);
        mma_all(1);
        if (planes == 2 && kt + 1 == k1) {   // plane 1 done: its sum counts 128 times the residual plane's
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] <<= 7;
        }
    }
    cp_wait<0>();
    __syncthreads();   // the ring is free: the epilogue stages the bf16 tile in it

    if (a.out_f32) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = 64 * wm + 16 * i + g + 8 * h;
                if (r >= nrows) continue;
                const float sxv = s_sx[r];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c = 64 * wn + 8 * j + 2 * tig;
                    const float v0 = ((float) acc[i][j][2 * h] * sxv) * s_sw[c];
                    const float v1 = ((float) acc[i][j][2 * h + 1] * sxv) * s_sw[c + 1];
                    *(float2*) ((float*) a.out + (size_t)(m0 + r) * a.N + n0 + c) = make_float2(v0, v1);
                }
            }
    } else {
        // each warp stages its 64 x 64 bf16 tile (128-byte rows, chunk index XOR (row & 7)) and writes it back 8 lanes per row (4 rows per instruction)
        uint8_t* ts = smem + warp * (64 * 128);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = 16 * i + g + 8 * h, gr = 64 * wm + r;
                const float sxv = s_sx[gr];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int c = 64 * wn + 8 * j + 2 * tig;
                    const float v0 = ((float) acc[i][j][2 * h] * sxv) * s_sw[c];
                    const float v1 = ((float) acc[i][j][2 * h + 1] * sxv) * s_sw[c + 1];
                    const __nv_bfloat162 pv = __floats2bfloat162_rn(v0, v1);
                    *(uint32_t*) (ts + r * 128 + (((j ^ (r & 7)) << 4) | (tig << 2))) = *reinterpret_cast<const uint32_t*>(&pv);
                }
            }
        __syncwarp();
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int r = it * 4 + (lane >> 3), ch = lane & 7, gr = 64 * wm + r;
            const uint4 v = *(const uint4*) (ts + r * 128 + ((ch ^ (r & 7)) << 4));
            if (gr < nrows) *(uint4*) ((bf16*) a.out + (size_t)(m0 + gr) * a.N + n0 + 64 * wn + 8 * ch) = v;
        }
    }
#endif
}

template <int BM2, int BN2, int ST, int GM2>
void launch_dense(const GemmArgs& a, cudaStream_t st) {
    using C = DenseCfg<BM2, BN2, ST, GM2>;
    static bool done[16] = {};
    if (!done[cur_device()]) {
        ck(cudaFuncSetAttribute(gemm_dense_kernel<BM2, BN2, ST, GM2>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem), "cudaFuncSetAttribute");
        done[cur_device()] = true;
    }
    const int64_t blocks = (int64_t)((a.M + BM2 - 1) / BM2) * (a.N / BN2);
    gemm_dense_kernel<BM2, BN2, ST, GM2><<<(unsigned) blocks, 256, C::kSmem, st>>>(a);
    launch_ck("gemm_dense");
}

// configurations (MAGI2_DENSE env: index into this table, for tuning)
bool launch_dense_cfg(int cfg, const GemmArgs& a, cudaStream_t st) {
    switch (cfg) {
        case 0: if (a.N % 128) return false; launch_dense<256, 128, 3, 8>(a, st); return true;
        case 1: if (a.N % 256) return false; launch_dense<128, 256, 3, 8>(a, st); return true;
        case 2: if (a.N % 128) return false; launch_dense<256, 128, 4, 8>(a, st); return true;
        case 3: if (a.N % 256) return false; launch_dense<128, 256, 4, 8>(a, st); return true;
        default: return false;
    }
}

// ======================================================================================================================================
// elementwise
// ======================================================================================================================================
template <typename TI, typename TO>
__global__ void swiglu7_kernel(const TI* __restrict__ x, TO* __restrict__ y, int rows, int F, int ld_in, int col0, int ld_out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * F) return;
    const int64_t r = i / F, c = i - r * F;
    const TI* p = x + r * ld_in + col0 + 2 * c;
    stf<TO>(y + r * ld_out + c, swiglu7f(ldf<TI>(p), ldf<TI>(p + 1)));
}

__global__ void add_bf16_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ o, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __float2bfloat16_rn(bf2f(a[i]) + bf2f(b[i]));
}

// ======================================================================================================================================
// router: one block = 16 tokens x one head; thread e computes the 16 logits of expert e, then a warp per token picks the top 6
// ======================================================================================================================================
constexpr int ROUTE_TOK = 16;

__global__ void __launch_bounds__(256) route_kernel(const bf16* __restrict__ x, const float* __restrict__ gate, const float* __restrict__ bias, int N,
                                                    int H, float rscale, int32_t* __restrict__ idx, float* __restrict__ probs,
                                                    float* __restrict__ scores_out) {
    __shared__ __align__(16) float xs[ROUTE_TOK][256];
    __shared__ float sc[ROUTE_TOK][256];
    __shared__ float sbias[256];
    const int t0 = blockIdx.x * ROUTE_TOK, h = blockIdx.y, tid = threadIdx.x;
    const size_t ld = (size_t) H * 256;
#pragma unroll
    for (int i = 0; i < ROUTE_TOK; ++i) {
        const int t = t0 + i;
        xs[i][tid] = t < N ? bf2f(x[(size_t) t * ld + (size_t) h * 256 + tid]) : 0.0f;
    }
    sbias[tid] = bias[h * 256 + tid];
    __syncthreads();
    const float4* gr = reinterpret_cast<const float4*>(gate + (size_t)(h * 256 + tid) * 256);
    float acc[ROUTE_TOK];
#pragma unroll
    for (int i = 0; i < ROUTE_TOK; ++i) acc[i] = 0.0f;
    for (int d4 = 0; d4 < 64; ++d4) {
        const float4 gv = __ldg(gr + d4);
#pragma unroll
        for (int i = 0; i < ROUTE_TOK; ++i) {
            const float4 xv = *reinterpret_cast<const float4*>(&xs[i][4 * d4]);
            acc[i] = fmaf(gv.x, xv.x, acc[i]);
            acc[i] = fmaf(gv.y, xv.y, acc[i]);
            acc[i] = fmaf(gv.z, xv.z, acc[i]);
            acc[i] = fmaf(gv.w, xv.w, acc[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < ROUTE_TOK; ++i) {
        const float s = 1.0f / (1.0f + expf(-acc[i]));
        sc[i][tid] = s;
        if (scores_out && t0 + i < N) scores_out[((size_t)(t0 + i) * H + h) * 256 + tid] = s;
    }
    __syncthreads();
    const int w = tid >> 5, lane = tid & 31;
    for (int i = w; i < ROUTE_TOK; i += 8) {
        const int t = t0 + i;
        if (t >= N) continue;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = sc[i][lane + 32 * j] + sbias[lane + 32 * j];
        int sel[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = -INFINITY;
            int be = INT_MAX;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (v[j] > bv) { bv = v[j]; be = lane + 32 * j; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            sel[k] = be;
            if ((be & 31) == lane) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j == (be >> 5)) v[j] = -INFINITY;
            }
        }
        if (lane == 0) {
            float sk[kTopK], sum = 0.0f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) { sk[k] = sc[i][sel[k]]; sum += sk[k]; }
            const float denom = fmaxf(sum, 1e-12f);
            const size_t o = ((size_t) t * H + h) * kTopK;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) { idx[o + k] = sel[k]; probs[o + k] = sk[k] / denom * rscale; }
        }
    }
}

// ======================================================================================================================================
// MoE grouping and combination
// ======================================================================================================================================
// tab layout: cnt[E] | off[E+1] | fill[E] | ts[E+1]  (4E + 2 ints)
__global__ void gid_kernel(const int32_t* __restrict__ idx, int32_t* __restrict__ ids, int64_t n, int H) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = (int32_t)((i / kTopK) % H) * kPerHead + idx[i];
}

__global__ void count_kernel(const int32_t* __restrict__ ids, int64_t n, int E, int32_t* __restrict__ cnt) {
    extern __shared__ int32_t hist[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int e = ids[i];
        if ((unsigned) e < (unsigned) E) atomicAdd(&hist[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        if (hist[e]) atomicAdd(&cnt[e], hist[e]);
}

// one block of 1024 threads, a run of ceil(E / 1024) experts each
__global__ void scan_kernel(int32_t* tab, int E) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int sh[32];
    int32_t *cnt = tab, *off = tab + E, *fill = tab + 2 * E + 1, *ts = tab + 3 * E + 1;
    const int per = (E + blockDim.x - 1) / blockDim.x;
    const int e0 = min(E, (int) threadIdx.x * per), e1 = min(E, e0 + per);
    int c = 0, nt = 0;
    for (int e = e0; e < e1; ++e) { c += cnt[e]; nt += (cnt[e] + BM - 1) / BM; }
    int rows = 0, ntiles = 0;
    int o = block_excl_sum(c, &rows, sh), to = block_excl_sum(nt, &ntiles, sh);
    for (int e = e0; e < e1; ++e) {
        const int cc = cnt[e], n = (cc + BM - 1) / BM;
        off[e] = o;
        fill[e] = o;
        ts[e] = to;
        o += cc;
        to += n;
    }
    if (threadIdx.x == 0) { off[E] = rows; ts[E] = ntiles; }
#endif
}

// the tiles of the experts [e0, e0 + gridDim.x) (a group of heads), whose weights are `bank`'s: slots of the group are contiguous (experts in id order), so lrow starts at 0
__global__ void tiles_kernel(const int32_t* __restrict__ tab, TileDesc* __restrict__ tiles, int E, int e0, MoeBank bank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int32_t *cnt = tab, *off = tab + E, *ts = tab + 3 * E + 1;
    const int e = e0 + blockIdx.x, cc = cnt[e], n = (cc + BM - 1) / BM;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        TileDesc d{};
        d.gid = e; d.row0 = off[e] + i * BM; d.lrow = off[e] - off[e0] + i * BM; d.nrows = min(BM, cc - i * BM);
        d.wg = bank.gate[e]; d.wu = bank.up[e]; d.wd = bank.down[e];
        d.sg = bank.gate_s[e]; d.su = bank.up_s[e]; d.sd = bank.down_s[e];
        tiles[ts[e] - ts[e0] + i] = d;
    }
#endif
}

__global__ void place_kernel(const int32_t* __restrict__ ids, int64_t n, int E, int32_t* __restrict__ fill, int32_t* __restrict__ slot,
                             int32_t* __restrict__ src) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    if ((unsigned) e >= (unsigned) E) { slot[i] = 0; return; }
    const int p = atomicAdd(&fill[e], 1);
    slot[i] = p;
    src[p] = (int32_t)(i / kTopK);
}

// out[t][h*256 + c] = bf16(sum_k probs[t][h][k] * yd[slot[t][h][k] - *slot0][c]) for h in [head_lo, head_lo + gridDim.y); yd starts at the first slot of the group (*slot0 = off[head_lo * 256])
__global__ void combine_kernel(const float* __restrict__ yd, const int32_t* __restrict__ slot, const float* __restrict__ probs, int H, int head_lo,
                               const int32_t* __restrict__ slot0, bf16* __restrict__ out) {
    const int t = blockIdx.x, h = head_lo + blockIdx.y, c = threadIdx.x;
    const size_t row = (size_t) t * H + h;
    const int base = *slot0;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) acc += probs[row * kTopK + k] * yd[(size_t)(slot[row * kTopK + k] - base) * kExpertIn + c];
    out[row * 256 + c] = __float2bfloat16_rn(acc);
}

}  // namespace

// ======================================================================================================================================
// host entry points
// ======================================================================================================================================
int group_size_for(int K) {
    for (int g : {256, 64, 16, 4})
        if (K % g == 0) return g;
    throw std::runtime_error("no ConvRot group divides " + std::to_string(K));
}

void rot_quant(const bf16* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st) {
    rot_quant_t<bf16>(x, q, s, xr, rows, K, f, planes, st, false);
}
void rot_quant(const float* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st) {
    rot_quant_t<float>(x, q, s, xr, rows, K, f, planes, st, false);
}
void rot_quant_strided(const bf16* x, int ldx, int8_t* q, int ldq, float* s, int lds, int rows, int K, Flavor f, int planes, cudaStream_t st) {
    rot_quant_t<bf16>(x, q, s, nullptr, rows, K, f, planes, st, false, {ldx, ldq, lds});
}
void rot_quant_ref(const bf16* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st) {
    rot_quant_t<bf16>(x, q, s, xr, rows, K, f, planes, st, true);
}
void rot_quant_ref(const float* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st) {
    rot_quant_t<float>(x, q, s, xr, rows, K, f, planes, st, true);
}

void gemm_s8(const DenseGemm& d, cudaStream_t st) {
    if (d.M <= 0) return;
    if (d.N % BN != 0 || d.K % BK != 0 || d.N <= 0) throw std::runtime_error("gemm_s8: N must be a multiple of 128 and K of 64");
    if (d.planes != 1 && d.planes != 2) throw std::runtime_error("gemm_s8: planes must be 1 or 2");
    GemmArgs a{};
    a.A = d.A; a.sx = d.sx; a.K = d.K; a.planes = d.planes;
    a.W = d.W; a.sw = d.sw; a.M = d.M; a.N = d.N; a.out = d.out; a.out_f32 = d.out_f32 ? 1 : 0;
    // MAGI2_DENSE: index into launch_dense_cfg's table (tuning); -1 = the first-version kernel.  Default: 128 x 256 tiles when N allows (the long-K
    // shapes, K >= 6144, do slightly better with 256 x 128 and a 4-stage ring)
    const char* ev = std::getenv("MAGI2_DENSE");
    const int cfg = ev ? std::atoi(ev) : (d.N % 256 == 0 && d.K < 6144 ? 3 : 2);
    if (cfg >= 0 && launch_dense_cfg(cfg, a, st)) return;
    const int64_t blocks = (int64_t)((d.M + BM - 1) / BM) * (d.N / BN);
    launch_mode<MODE_DENSE>(stages_of("MAGI2_ST_DENSE", 4), dim3((unsigned) blocks), a, st);
}

void swiglu7(const bf16* x, bf16* y, int rows, int F, int ld_in, int col0, int ld_out, cudaStream_t st) {
    const int64_t n = (int64_t) rows * F;
    if (n <= 0) return;
    swiglu7_kernel<bf16, bf16><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, rows, F, ld_in, col0, ld_out);
    launch_ck("swiglu7");
}
void swiglu7(const float* x, float* y, int rows, int F, int ld_in, int col0, int ld_out, cudaStream_t st) {
    const int64_t n = (int64_t) rows * F;
    if (n <= 0) return;
    swiglu7_kernel<float, float><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, rows, F, ld_in, col0, ld_out);
    launch_ck("swiglu7");
}

void add_bf16(const bf16* a, const bf16* b, bf16* out, size_t n, cudaStream_t st) {
    if (!n) return;
    add_bf16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(a, b, out, n);
    launch_ck("add_bf16");
}

void route(const bf16* xh, const float* gate, const float* bias, int N, int H, float route_scale, int32_t* idx, float* probs, float* scores,
           cudaStream_t st) {
    if (N <= 0) return;
    route_kernel<<<dim3((N + ROUTE_TOK - 1) / ROUTE_TOK, H), 256, 0, st>>>(xh, gate, bias, N, H, route_scale, idx, probs, scores);
    launch_ck("route");
}

namespace {
__global__ void route_count_kernel(const int32_t* __restrict__ idx, int64_t n, int H, uint32_t* __restrict__ cnt) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        atomicAdd(&cnt[((i / kTopK) % H) * kPerHead + idx[i]], 1u);
}
}  // namespace

void route_count(const int32_t* idx, int64_t n, int H, uint32_t* cnt, cudaStream_t st) {
    if (n <= 0) return;
    route_count_kernel<<<(unsigned) std::min<int64_t>(1024, (n + 255) / 256), 256, 0, st>>>(idx, n, H, cnt);
    launch_ck("route_count");
}

void MoeWork::alloc(int cap_tokens_, int heads_, int mode_) {
    cap_tokens = cap_tokens_; heads = heads_; mode = mode_;
    const size_t R = size_t(cap_tokens) * heads * kTopK, rows = size_t(cap_tokens) * heads, E = size_t(heads) * kPerHead, P = size_t(planes());
    cap_tiles = int((R + BM - 1) / BM + E);
    xq.alloc(rows * kExpertIn * P);
    xs.alloc(rows);
    ids.alloc(R);
    slot.alloc(R);
    src.alloc(R);
    tab.alloc(4 * E + 2);
    tiles.alloc(size_t(cap_tiles) * (sizeof(TileDesc) / sizeof(int2)));
    hb.alloc(R * kExpertHid);
    hq.alloc(R * kExpertHid * P);
    hs.alloc(R);
    yd.alloc(R * kExpertIn);
}

MoePlan MoeWork::plan(int32_t* base) const {
    const size_t R = size_t(cap_tokens) * heads * kTopK;
    return {base, base + R, base + 2 * R};
}

size_t MoeWork::bytes() const {
    return xq.size() + xs.size() * 4 + (ids.size() + slot.size() + src.size() + tab.size()) * 4 + tiles.size() * 8 + hb.size() * 2 + hq.size() +
           hs.size() * 4 + yd.size() * 4;
}

namespace {
struct Stamps {
    cudaEvent_t e[8] = {};
    int n = 0;
    bool on;
    explicit Stamps(bool on_, cudaStream_t st) : on(on_) {
        if (!on) return;
        for (auto& ev : e) cudaEventCreate(&ev);
        mark(st);
    }
    void mark(cudaStream_t st) { if (on) cudaEventRecord(e[n++], st); }
    float ms(int a, int b) { float t = 0; cudaEventElapsedTime(&t, e[a], e[b]); return t; }
    ~Stamps() { if (on) for (auto ev : e) cudaEventDestroy(ev); }
};
}  // namespace

void moe_plan(const int32_t* idx, int nc, int H, MoeWork& w, const MoePlan& p, cudaStream_t st) {
    if (nc <= 0) return;
    if (nc > w.cap_tokens || H != w.heads) throw std::runtime_error("moe_plan: scratch too small for this call");
    const int E = H * kPerHead;
    const int64_t R = (int64_t) nc * H * kTopK;
    gid_kernel<<<(unsigned)((R + 255) / 256), 256, 0, st>>>(idx, w.ids, R, H);
    ck(cudaMemsetAsync(p.tab, 0, size_t(4 * E + 2) * 4, st), "memset tab");
    count_kernel<<<(unsigned) std::min<int64_t>(1024, (R + 255) / 256), 256, size_t(E) * 4, st>>>(w.ids, R, E, p.tab);
    scan_kernel<<<1, 1024, 0, st>>>(p.tab, E);
    place_kernel<<<(unsigned)((R + 255) / 256), 256, 0, st>>>(w.ids, R, E, p.tab + 2 * E + 1, p.slot, p.src);
    launch_ck("moe grouping");
}

namespace {
// the work of the heads [head_lo, head_hi) on a plan: only their experts' tiles, hb / hq / yd hold only their routes (nc * heads * 6 rows, the experts of a head being contiguous slots)
void moe_run(const bf16* xh, const float* probs, int nc, int H, const MoeBank& bank, MoeWork& w, const MoePlan& p, int head_lo, int head_hi, bf16* out, cudaStream_t st,
             Stamps& ts) {
    if (nc <= 0) return;
    if (nc > w.cap_tokens || H != w.heads) throw std::runtime_error("moe_routed: scratch too small for this call");
    if (head_lo < 0 || head_hi > H || head_lo >= head_hi) throw std::runtime_error("moe_routed: bad head range");
    const int E = H * kPerHead, P = w.planes(), gh = head_hi - head_lo, e0 = head_lo * kPerHead, e1 = head_hi * kPerHead;
    const int64_t Rg = (int64_t) nc * gh * kTopK;
    const int cap_tiles = int((Rg + BM - 1) / BM + (e1 - e0));
    const Flavor fl = w.mode == 1 ? Flavor::Fp32 : Flavor::Port;

    // one row per (token, head), K = 256, one rotation group; the group's heads only, at the row t * H + h the plan's src points to
    if (gh == H) rot_quant(xh, w.xq, w.xs, nullptr, nc * H, kExpertIn, fl, P, st);
    else
        for (int h = head_lo; h < head_hi; ++h)
            rot_quant_strided(xh + (size_t) h * kExpertIn, H * kExpertIn, w.xq.get() + (size_t) h * P * kExpertIn, H * P * kExpertIn, w.xs.get() + h, H, nc, kExpertIn, fl, P, st);
    tiles_kernel<<<e1 - e0, 64, 0, st>>>(p.tab, reinterpret_cast<TileDesc*>(w.tiles.get()), E, e0, bank);
    launch_ck("moe tiles");
    ts.mark(st);

    GemmArgs a{};
    a.K = kExpertIn; a.planes = P;
    a.A = w.xq; a.sx = w.xs;
    a.tab = p.tab; a.E = E; a.e0 = e0; a.e1 = e1; a.tiles = w.tiles; a.src = p.src; a.hb = w.hb;
    launch_mode<MODE_GU>(stages_of("MAGI2_ST_GU", 2), dim3((unsigned)(cap_tiles * (kExpertHid / GU_FEATS))), a, st);
    ts.mark(st);

    rot_quant(w.hb.get(), w.hq, w.hs, nullptr, (int) Rg, kExpertHid, fl, P, st);   // 1280 = 5 rotation groups of 256
    ts.mark(st);

    GemmArgs d{};
    d.K = kExpertHid; d.planes = P;
    d.A = w.hq; d.sx = w.hs;
    d.tab = p.tab; d.E = E; d.e0 = e0; d.e1 = e1; d.tiles = w.tiles; d.src = p.src; d.yd = w.yd;
    launch_mode<MODE_DOWN>(stages_of("MAGI2_ST_DOWN", 2), dim3((unsigned)(cap_tiles * (kExpertIn / BN))), d, st);
    ts.mark(st);

    combine_kernel<<<dim3((unsigned) nc, (unsigned) gh), 256, 0, st>>>(w.yd, p.slot, probs, H, head_lo, p.tab + E + e0, out);
    launch_ck("moe combine");
    ts.mark(st);
}
}  // namespace

void moe_experts(const bf16* xh, const float* probs, int nc, int H, const MoeBank& bank, MoeWork& w, const MoePlan& p, int head_lo, int head_hi, bf16* out, cudaStream_t st) {
    Stamps ts(false, st);
    moe_run(xh, probs, nc, H, bank, w, p, head_lo, head_hi, out, st, ts);
}

void moe_routed(const bf16* xh, const int32_t* idx, const float* probs, int nc, int H, const MoeBank& bank, MoeWork& w, int head_lo, int head_hi,
                bf16* out, cudaStream_t st, MoeTimes* times) {
    if (nc <= 0) return;
    const MoePlan p{w.slot, w.src, w.tab};
    Stamps ts(times != nullptr, st);
    moe_plan(idx, nc, H, w, p, st);
    ts.mark(st);
    moe_run(xh, probs, nc, H, bank, w, p, head_lo, head_hi, out, st, ts);
    if (times) {
        ck(cudaEventSynchronize(ts.e[ts.n - 1]), "moe timing");
        times->group = ts.ms(0, 1); times->quant_x = ts.ms(1, 2); times->gate_up = ts.ms(2, 3);
        times->quant_h = ts.ms(3, 4); times->down = ts.ms(4, 5); times->combine = ts.ms(5, 6);
    }
}

}  // namespace magi2::k
