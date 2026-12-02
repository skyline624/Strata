// src/magi2/kernels.cu - see kernels.cuh.  Targets sm_86 (mma.sync m16n8k32 s8, cp.async); the kernel bodies are empty below sm_80.
//
// Layout of the int8 GEMM (gemm_s8_kernel): a block computes a 128 x 128 tile with 8 warps (2 along M x 4 along N, warp tile 64 x 32 =
// 4 x 4 mma m16n8k32), K in steps of 64 through a 4-stage cp.async ring.  A (activations, rows) and B (weights, one row per output)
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

size_t& budget_used() { static size_t v = 0; return v; }
size_t& budget_limit() { static size_t v = size_t(900) << 20; return v; }

namespace {

void launch_ck(const char* what) { ck(cudaGetLastError(), what); }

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

template <typename TIn>
void rot_quant_t(const TIn* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st) {
    if (rows <= 0) return;
    if (K <= 0 || K > 12288) throw std::runtime_error("rot_quant: K out of range");
    if (planes != 1 && planes != 2) throw std::runtime_error("rot_quant: planes must be 1 or 2");
    if (planes == 2 && f == Flavor::Port) throw std::runtime_error("rot_quant: two planes need Flavor::Fp32");
    const int g = group_size_for(K);
    const int threads = std::min(256, std::max(32, ((K / 4) + 31) / 32 * 32));
    const size_t smem = size_t(K) * 4;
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
    // grouped (tab layout: cnt[E] | off[E+1] | fill[E] | ts[E+1])
    const int8_t* const* wb;
    const float* const* sb;
    const int8_t* const* wu;
    const float* const* su;
    const int32_t* tab;
    int E;
    const int2* tiles;
    const int32_t* src;
    bf16* hb;
    float* yd;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {   // bytes = 16, or 0 to zero-fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(bytes));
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

    int m0 = 0, n0 = 0, nrows = BM, gid = 0, row0 = 0;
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
        if ((int) blockIdx.x >= a.tab[4 * E + 1]) return;   // ts[E]: the number of tiles
        const int2 tl = a.tiles[blockIdx.x];
        gid = tl.x;
        row0 = tl.y;
        nrows = min(BM, a.tab[E + gid + 1] - row0);   // off[gid + 1]
        wB = a.wb[gid];
        sB = a.sb[gid];
        if (MODE == MODE_GU) { wU = a.wu[gid]; sU = a.su[gid]; }
        if (!wB || (MODE == MODE_GU && !wU)) return;   // expert not resident
        n0 = blockIdx.y * (MODE == MODE_GU ? GU_FEATS : BN);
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
        if (r < nrows) arow = MODE == MODE_DENSE ? m0 + r : MODE == MODE_GU ? a.src[row0 + r] : row0 + r;
        ap[c] = a.A + (size_t) arow * lda + lc;
        if (MODE == MODE_GU) {   // smem weight row r: warp group r >> 5, then 16 gate rows, then the same 16 features of up
            const int w = r & 31, f = n0 + 16 * (r >> 5) + (w & 15);
            bp[c] = (w >= 16 ? wU : wB) + (size_t) f * K + lc;
        } else {
            bp[c] = wB + (size_t)(n0 + r) * K + lc;
        }
    }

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
            const int arow = MODE == MODE_DENSE ? m0 + r : MODE == MODE_GU ? a.src[row0 + r] : row0 + r;
            const float sxv = a.sx[arow] * pscale;
            if (MODE == MODE_GU) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int f = n0 + 16 * wn + 8 * j + 2 * tig;
                    float o[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gt = bf16r(((float) acc[i][j][2 * h + e] * sxv) * sB[f + e]);
                        const float up = bf16r(((float) acc[i][j + 2][2 * h + e] * sxv) * sU[f + e]);
                        o[e] = swiglu7f(gt, up);
                    }
                    *(__nv_bfloat162*) (a.hb + (size_t)(row0 + r) * kExpertHid + f) = __floats2bfloat162_rn(o[0], o[1]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = n0 + 32 * wn + 8 * j + 2 * tig;
                    const float v0 = ((float) acc[i][j][2 * h] * sxv) * sB[c];
                    const float v1 = ((float) acc[i][j][2 * h + 1] * sxv) * sB[c + 1];
                    if (MODE == MODE_DOWN) {
                        *(float2*) (a.yd + (size_t)(row0 + r) * kExpertIn + c) = make_float2(v0, v1);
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
    static bool done = false;
    if (!done) {
        ck(cudaFuncSetAttribute(gemm_s8_kernel<MODE, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM), "cudaFuncSetAttribute");
        done = true;
    }
    gemm_s8_kernel<MODE, ST><<<grid, 256, SMEM, st>>>(a);
}
// ring depth: 4 for the long K of the dense layers; the expert kernels (K = 256 and 1280) default to 2 and 3 (env MAGI2_ST_DENSE / _GU /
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
__global__ void scan_kernel(int32_t* tab, int2* tiles, int E) {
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
        for (int i = 0; i < n; ++i) tiles[to + i] = make_int2(e, o + i * BM);
        o += cc;
        to += n;
    }
    if (threadIdx.x == 0) { off[E] = rows; ts[E] = ntiles; }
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

// out[t][h*256 + c] = bf16(sum_k probs[t][h][k] * yd[slot[t][h][k]][c]) for h in [head_lo, head_lo + gridDim.y)
__global__ void combine_kernel(const float* __restrict__ yd, const int32_t* __restrict__ slot, const float* __restrict__ probs, int H, int head_lo,
                               bf16* __restrict__ out) {
    const int t = blockIdx.x, h = head_lo + blockIdx.y, c = threadIdx.x;
    const size_t row = (size_t) t * H + h;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) acc += probs[row * kTopK + k] * yd[(size_t) slot[row * kTopK + k] * kExpertIn + c];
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
    rot_quant_t<bf16>(x, q, s, xr, rows, K, f, planes, st);
}
void rot_quant(const float* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st) {
    rot_quant_t<float>(x, q, s, xr, rows, K, f, planes, st);
}

void gemm_s8(const DenseGemm& d, cudaStream_t st) {
    if (d.M <= 0) return;
    if (d.N % BN != 0 || d.K % BK != 0 || d.N <= 0) throw std::runtime_error("gemm_s8: N must be a multiple of 128 and K of 64");
    if (d.planes != 1 && d.planes != 2) throw std::runtime_error("gemm_s8: planes must be 1 or 2");
    GemmArgs a{};
    a.A = d.A; a.sx = d.sx; a.K = d.K; a.planes = d.planes;
    a.W = d.W; a.sw = d.sw; a.M = d.M; a.N = d.N; a.out = d.out; a.out_f32 = d.out_f32 ? 1 : 0;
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
    tiles.alloc(size_t(cap_tiles));
    hb.alloc(R * kExpertHid);
    hq.alloc(R * kExpertHid * P);
    hs.alloc(R);
    yd.alloc(R * kExpertIn);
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

void moe_routed(const bf16* xh, const int32_t* idx, const float* probs, int nc, int H, const MoeBank& bank, MoeWork& w, int head_lo, int head_hi,
                bf16* out, cudaStream_t st, MoeTimes* times) {
    if (nc <= 0) return;
    if (nc > w.cap_tokens || H != w.heads) throw std::runtime_error("moe_routed: scratch too small for this call");
    if (head_lo < 0 || head_hi > H || head_lo >= head_hi) throw std::runtime_error("moe_routed: bad head range");
    const int E = H * kPerHead, P = w.planes();
    const int64_t R = (int64_t) nc * H * kTopK, rows = (int64_t) nc * H;
    const Flavor fl = w.mode == 1 ? Flavor::Fp32 : Flavor::Port;
    Stamps ts(times != nullptr, st);

    rot_quant(xh, w.xq, w.xs, nullptr, (int) rows, kExpertIn, fl, P, st);   // one row per (token, head): K = 256, one rotation group
    ts.mark(st);

    gid_kernel<<<(unsigned)((R + 255) / 256), 256, 0, st>>>(idx, w.ids, R, H);
    ck(cudaMemsetAsync(w.tab, 0, size_t(4 * E + 2) * 4, st), "memset tab");
    count_kernel<<<(unsigned) std::min<int64_t>(1024, (R + 255) / 256), 256, size_t(E) * 4, st>>>(w.ids, R, E, w.tab);
    scan_kernel<<<1, 1024, 0, st>>>(w.tab, w.tiles, E);
    place_kernel<<<(unsigned)((R + 255) / 256), 256, 0, st>>>(w.ids, R, E, w.tab + 2 * E + 1, w.slot, w.src);
    launch_ck("moe grouping");
    ts.mark(st);

    GemmArgs a{};
    a.K = kExpertIn; a.planes = P;
    a.A = w.xq; a.sx = w.xs;
    a.wb = bank.gate; a.sb = bank.gate_s; a.wu = bank.up; a.su = bank.up_s;
    a.tab = w.tab; a.E = E; a.tiles = w.tiles; a.src = w.src; a.hb = w.hb;
    launch_mode<MODE_GU>(stages_of("MAGI2_ST_GU", 2), dim3((unsigned) w.cap_tiles, kExpertHid / GU_FEATS), a, st);
    ts.mark(st);

    rot_quant(w.hb.get(), w.hq, w.hs, nullptr, (int) R, kExpertHid, fl, P, st);   // 1280 = 5 rotation groups of 256
    ts.mark(st);

    GemmArgs d{};
    d.K = kExpertHid; d.planes = P;
    d.A = w.hq; d.sx = w.hs;
    d.wb = bank.down; d.sb = bank.down_s;
    d.tab = w.tab; d.E = E; d.tiles = w.tiles; d.src = w.src; d.yd = w.yd;
    launch_mode<MODE_DOWN>(stages_of("MAGI2_ST_DOWN", 3), dim3((unsigned) w.cap_tiles, kExpertIn / BN), d, st);
    ts.mark(st);

    combine_kernel<<<dim3((unsigned) nc, (unsigned)(head_hi - head_lo)), 256, 0, st>>>(w.yd, w.slot, probs, H, head_lo, out);
    launch_ck("moe combine");
    ts.mark(st);
    if (times) {
        ck(cudaEventSynchronize(ts.e[ts.n - 1]), "moe timing");
        times->quant_x = ts.ms(0, 1); times->group = ts.ms(1, 2); times->gate_up = ts.ms(2, 3);
        times->quant_h = ts.ms(3, 4); times->down = ts.ms(4, 5); times->combine = ts.ms(5, 6);
    }
}

}  // namespace magi2::k
