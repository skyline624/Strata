// src/magi2/attention.cu - the J3 kernels of strata-magi2: RoPE table, q/k RMSNorm + partial 3D RoPE prologue, non-causal flash attention
// with a learned sink per head and a fused sigmoid gate, and its int8 variant (flash_attn_int8, SageAttention-style: S = Q K^T on the int8 tensor cores).  See kernels.cuh for the contract.  Targets sm_86 (mma.sync m16n8k16 bf16, ldmatrix,
// cp.async); the kernel bodies are empty below sm_80.
//
// Why bf16: SandAI casts q, k, v to bf16 right before flash_attn_with_sink (magi2_preview.py:2173) and the gate / sink path is bf16 /
// fp32 around it; bf16 inputs are therefore the model's own values (no extra rounding), and fp16 would only buy mantissa bits the
// reference does not have, at the price of an overflow risk on v.  The tensor-core rate is the same for both (fp32 accumulation).
//
// flash_kernel (FlashAttention-2 shape, D = 128):
//  - a block = 128 query rows of one head, 4 warps, 32 rows (two m16 tiles) per warp; the loop walks the keys in tiles of BN (64 default);
//  - Q (32 KiB) stays in smem and is re-read with ldmatrix per k16 step; K and V tiles are double-buffered with cp.async (one
//    __syncthreads per tile: tile j+1 is requested right after the barrier that proves everybody left the buffer it lands in);
//  - every smem row is 256 bytes with its 16-byte chunk index XOR-ed with (row & 7): ldmatrix (8 rows, same logical chunk) and cp.async hit
//    8 distinct chunks = all 32 banks;
//  - S = Q K^T with K read non-transposed (a K row is a column of K^T), O += P V with V read through ldmatrix.trans; the C fragment of S
//    is bit-for-bit the A fragment of the next mma once packed to bf16x2 (the FA2 register trick), no smem round trip for P;
//  - online softmax in log2 units, fp32 accumulation; the sink is the initial state (m = sink, l = 1, O = 0), which is exactly the
//    softmax over [s_1 .. s_N, sink] with a value-less last key (the sink logit is NOT scaled by 1/sqrt(D), docs/magi2/etude-magi2.md 1.3);
//  - the epilogue divides by l, rounds to bf16 (the reference's `.to(bf16)` of the core output), multiplies by bf16(sigmoid(g)) and rounds
//    again, stages the warp's 32 x 128 tile through its own (now dead) Q rows and writes 16-byte coalesced stores;
//  - N is arbitrary: rows >= N are zero-filled by cp.async (src-size 0) and not stored, keys >= N get -inf logits in the last tile.
#include <cmath>
#include <cstdint>

#include "kernels.cuh"

namespace magi2::k {
namespace {

constexpr int kD = 128;       // head dim
constexpr int kRope = 96;     // rotated channels
constexpr int kBM = 128;      // query rows per block
constexpr int kThreads = 128;
constexpr float kLog2e = 1.4426950408889634f;

int cur_device() {   // cudaFuncSetAttribute is per device: the "done" flags are indexed by it
    int d = 0;
    cudaGetDevice(&d);
    return d < 0 ? 0 : d > 15 ? 15 : d;
}

__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// ======================================================================================================================================
// RoPE table
// ======================================================================================================================================
// coords [N, 9] = (t, h, w, T, H, W, refT, refH, refW) fp32  ->  table [N, 96] = [sin (3 axes x 16 bands) | cos (same)]   (model.py rope_table)
// proj = ((coord - center) * scale) * band, scale = (ref - 1) / (size - 1) (1 when ref = size = 1), center = (size - 1) / 2, 0 for the time axis.
__global__ void rope_table_kernel(const float* __restrict__ coords, const float* __restrict__ bands, int N, float* __restrict__ table) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float bnd[16];
#pragma unroll
    for (int b = 0; b < 16; ++b) bnd[b] = bands[b];
    const float* c = coords + size_t(n) * 9;
    float* t = table + size_t(n) * kRope;
#pragma unroll
    for (int ax = 0; ax < 3; ++ax) {
        const float x = c[ax], size = c[3 + ax], ref = c[6 + ax];
        const float scale = (ref == 1.0f && size == 1.0f) ? 1.0f : (ref - 1.0f) / (size - 1.0f);
        const float center = ax == 0 ? 0.0f : (size - 1.0f) / 2.0f;
        const float xs = (x - center) * scale;
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const float p = xs * bnd[b];
            t[ax * 16 + b] = sinf(p);
            t[48 + ax * 16 + b] = cosf(p);
        }
    }
}

// ======================================================================================================================================
// prologue: RMSNorm (fp32, per head, per-modality weight (w + 1)) then split-half RoPE on channels 0..95, rounded to bf16, in place
// ======================================================================================================================================
// One warp per (token, q|k, head): lane l owns channels 4l .. 4l+3.  RoPE pairs channel i (i < 48) with i + 48, i.e. lane l (< 12) with lane
// l + 12; lanes 24..31 (channels 96..127) are not rotated.
__global__ void __launch_bounds__(256) attn_prep_kernel(bf16* __restrict__ qkv, int ld, int N, int heads, const float* __restrict__ qw,
                                                        const float* __restrict__ kw, int nmod, const int32_t* __restrict__ modality,
                                                        const float* __restrict__ rope) {
    const size_t gw = size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (gw >= size_t(N) * 2 * heads) return;
    const int n = int(gw / (2 * heads)), rem = int(gw % (2 * heads)), t = rem / heads, h = rem % heads;
    bf16* p = qkv + size_t(n) * ld + size_t(t) * heads * kD + h * kD + lane * 4;
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    float x[4] = {__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u)};
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = rsqrtf(ss * (1.0f / kD) + 1e-6f);
    const int mod = nmod > 1 ? modality[n] : 0;
    const float4 w = *reinterpret_cast<const float4*>((t ? kw : qw) + size_t(mod) * kD + lane * 4);
    float y[4] = {(x[0] * r) * (w.x + 1.0f), (x[1] * r) * (w.y + 1.0f), (x[2] * r) * (w.z + 1.0f), (x[3] * r) * (w.w + 1.0f)};
    float z[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) z[e] = __shfl_sync(0xffffffffu, y[e], lane < 12 ? lane + 12 : lane < 24 ? lane - 12 : lane);
    if (lane < 24) {
        const int i4 = lane < 12 ? lane : lane - 12;
        const float4 sn = *reinterpret_cast<const float4*>(rope + size_t(n) * kRope + 4 * i4);
        const float4 cs = *reinterpret_cast<const float4*>(rope + size_t(n) * kRope + 48 + 4 * i4);
        const float s4[4] = {sn.x, sn.y, sn.z, sn.w}, c4[4] = {cs.x, cs.y, cs.z, cs.w};
        const float sg = lane < 12 ? -1.0f : 1.0f;   // low half: x1 c - x2 s; high half: x2 c + x1 s
#pragma unroll
        for (int e = 0; e < 4; ++e) y[e] = y[e] * c4[e] + sg * z[e] * s4[e];
    }
    const __nv_bfloat162 lo = __floats2bfloat162_rn(y[0], y[1]), hi = __floats2bfloat162_rn(y[2], y[3]);
    *reinterpret_cast<uint2*>(p) = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

// ======================================================================================================================================
// flash attention
// ======================================================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {   // bytes = 16, or 0 to zero-fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// c += a (16 x 16, row) * b (16 x 8, col), bf16 inputs, fp32 accumulation
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
// byte offset of (row, 16-byte chunk) in a 256-byte-row tile, chunk index XOR-swizzled by the row
__device__ __forceinline__ uint32_t sw(int row, int chunk) { return uint32_t(row) * 256u + (uint32_t(chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// rows x 16 chunks of 16 bytes from g (token stride ld elements) to smem tile `dst`, rows >= n zero-filled
template <int ROWS>
__device__ __forceinline__ void load_tile(uint32_t dst, const bf16* g, int ld, int row0, int n) {
#pragma unroll
    for (int it = 0; it < ROWS * 16 / kThreads; ++it) {
        const int i = it * kThreads + int(threadIdx.x), r = i >> 4, c = i & 15, gr = row0 + r;
        const bool ok = gr < n;
        cp16(dst + sw(r, c), g + size_t(ok ? gr : n - 1) * ld + c * 8, ok ? 16 : 0);
    }
}
#endif

template <int BN>
__global__ void __launch_bounds__(kThreads, 1) flash_kernel(const FlashArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(BN == 32 || BN == 64, "BN: 32 or 64");
    constexpr int kQBytes = kBM * 256, kKBytes = BN * 256, kNT = BN / 8;
    extern __shared__ __align__(128) unsigned char smem[];
    const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int h = blockIdx.y, q0 = blockIdx.x * kBM, N = a.N;
    const bf16* qg = a.q + size_t(h) * kD;
    const bf16* kg = a.k + size_t(h) * kD;
    const bf16* vg = a.v + size_t(h) * kD;
    const int ntiles = (N + BN - 1) / BN;
    auto stage_k = [&](int s) { return sbase + kQBytes + uint32_t(s) * 2u * kKBytes; };
    auto stage_v = [&](int s) { return sbase + kQBytes + uint32_t(s) * 2u * kKBytes + kKBytes; };

    load_tile<kBM>(sbase, qg, a.ldq, q0, N);
    load_tile<BN>(stage_k(0), kg, a.ldk, 0, N);
    load_tile<BN>(stage_v(0), vg, a.ldv, 0, N);
    cp_commit();

    const float sc2 = 0.08838834764831845f * kLog2e;   // D^-0.5 in log2 units
    float o[2][16][4];
    float m[2][2], l[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int d = 0; d < 16; ++d) o[mi][d][0] = o[mi][d][1] = o[mi][d][2] = o[mi][d][3] = 0.0f;
        // the sink: a key of logit `sink` and no value.  One lane of the quad carries its weight 1 (the quad is summed at the end).
        const float s2 = a.sinks ? a.sinks[h] * kLog2e : -1e30f;
        m[mi][0] = m[mi][1] = s2;
        l[mi][0] = l[mi][1] = (a.sinks && tig == 0) ? 1.0f : 0.0f;
    }

    for (int j = 0; j < ntiles; ++j) {
        cp_wait_all();
        __syncthreads();   // tile j (and Q) landed for everybody; everybody left the buffers of tile j - 1
        if (j + 1 < ntiles) {
            load_tile<BN>(stage_k((j + 1) & 1), kg, a.ldk, (j + 1) * BN, N);
            load_tile<BN>(stage_v((j + 1) & 1), vg, a.ldv, (j + 1) * BN, N);
            cp_commit();
        }
        const uint32_t kb = stage_k(j & 1), vb = stage_v(j & 1);

        // ---- S = Q K^T
        float s[2][kNT][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) s[mi][nt][0] = s[mi][nt][1] = s[mi][nt][2] = s[mi][nt][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) ldsm4(af[mi], sbase + sw(warp * 32 + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ks * 2 + (lane >> 4)));
#pragma unroll
            for (int np = 0; np < BN / 16; ++np) {
                uint32_t bf[4];
                ldsm4(bf, kb + sw(np * 16 + (lane & 7) + (lane >> 4) * 8, ks * 2 + ((lane >> 3) & 1)));
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_bf16(s[mi][2 * np], af[mi], bf[0], bf[1]);
                    mma_bf16(s[mi][2 * np + 1], af[mi], bf[2], bf[3]);
                }
            }
        }

        // ---- keys >= N (last tile only)
        if ((j + 1) * BN > N) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const int c0 = j * BN + nt * 8 + 2 * tig;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (c0 >= N) { s[mi][nt][0] = -INFINITY; s[mi][nt][2] = -INFINITY; }
                    if (c0 + 1 >= N) { s[mi][nt][1] = -INFINITY; s[mi][nt][3] = -INFINITY; }
                }
            }
        }

        // ---- online softmax: p = 2^(s * sc2 - m), rows g (half 0) and g + 8 (half 1) of each m16 tile
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) mx = fmaxf(mx, fmaxf(s[mi][nt][2 * half], s[mi][nt][2 * half + 1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float mnew = fmaxf(m[mi][half], mx * sc2);
                const float alpha = ex2(m[mi][half] - mnew);
                m[mi][half] = mnew;
                float ls = 0.0f;
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const float p0 = ex2(fmaf(s[mi][nt][2 * half], sc2, -mnew)), p1 = ex2(fmaf(s[mi][nt][2 * half + 1], sc2, -mnew));
                    s[mi][nt][2 * half] = p0;
                    s[mi][nt][2 * half + 1] = p1;
                    ls += p0 + p1;
                }
                l[mi][half] = l[mi][half] * alpha + ls;
#pragma unroll
                for (int d = 0; d < 16; ++d) { o[mi][d][2 * half] *= alpha; o[mi][d][2 * half + 1] *= alpha; }
            }
        }

        // ---- O += P V : the S fragments of n-tiles 2c, 2c+1 are the A fragment of k16 chunk c of the keys
#pragma unroll
        for (int kc = 0; kc < BN / 16; ++kc) {
            uint32_t pf[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                pf[mi][0] = pack_bf16(s[mi][2 * kc][0], s[mi][2 * kc][1]);
                pf[mi][1] = pack_bf16(s[mi][2 * kc][2], s[mi][2 * kc][3]);
                pf[mi][2] = pack_bf16(s[mi][2 * kc + 1][0], s[mi][2 * kc + 1][1]);
                pf[mi][3] = pack_bf16(s[mi][2 * kc + 1][2], s[mi][2 * kc + 1][3]);
            }
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t vf[4];
                ldsm4t(vf, vb + sw(kc * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dp * 2 + (lane >> 4)));
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_bf16(o[mi][2 * dp], pf[mi], vf[0], vf[1]);
                    mma_bf16(o[mi][2 * dp + 1], pf[mi], vf[2], vf[3]);
                }
            }
        }
    }

    // ---- epilogue: O / l, bf16, gate, bf16; staged through this warp's own Q rows (nobody else reads them)
    __syncwarp();
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float lt = l[mi][half];
            lt += __shfl_xor_sync(0xffffffffu, lt, 1);
            lt += __shfl_xor_sync(0xffffffffu, lt, 2);
            const float inv = 1.0f / lt;
            const int rt = warp * 32 + mi * 16 + g + 8 * half, gr = q0 + rt;
            float sg = 1.0f;
            if (a.gate) {
                const float gv = gr < N ? __bfloat162float(a.gate[size_t(gr) * a.ldg + h]) : 0.0f;
                sg = bf16r(1.0f / (1.0f + __expf(-gv)));
            }
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                float v0 = bf16r(o[mi][d][2 * half] * inv), v1 = bf16r(o[mi][d][2 * half + 1] * inv);
                if (a.gate) { v0 *= sg; v1 *= sg; }
                *reinterpret_cast<uint32_t*>(smem + sw(rt, d) + tig * 4) = pack_bf16(v0, v1);
            }
        }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = it * 32 + lane, rt = warp * 32 + (idx >> 4), c = idx & 15, gr = q0 + rt;
        if (gr < N) *reinterpret_cast<uint4*>(a.out + size_t(gr) * a.ldo + h * kD + c * 8) = *reinterpret_cast<const uint4*>(smem + sw(rt, c));
    }
#endif
}

template <int BN>
void launch_flash(const FlashArgs& a, cudaStream_t st) {
    constexpr int smem = kBM * 256 + 4 * BN * 256;
    static bool done[16] = {};
    if (!done[cur_device()]) {
        ck(cudaFuncSetAttribute(flash_kernel<BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem), "cudaFuncSetAttribute");
        done[cur_device()] = true;
    }
    flash_kernel<BN><<<dim3(unsigned((a.N + kBM - 1) / kBM), unsigned(a.heads)), kThreads, smem, st>>>(a);
    ck(cudaGetLastError(), "flash_kernel launch");
}

// ======================================================================================================================================
// int8 flash attention (SageAttention v1 recipe): S = Q K^T on the int8 tensor cores, P V as above
// ======================================================================================================================================
// Why it is the same answer as the bf16 kernel: (1) K is smoothed, K' = K - mean over the tokens (per head and channel): s'_j = s_j - c with c = q . mean / sqrt(D) the same
// for every key of a query row, so softmax over the keys is unchanged, but the sink is a fixed logit and does not move with c: its logit becomes sink - c, per row, computed
// here from the exact bf16 q (ss, already in log2 units).  The smoothing removes the large common component of K, which is what lets an 8-bit grid hold the rest.
// (2) Q is quantized per group of 32 rows (one warp's rows of the main kernel) and head, K per key tile of 64 rows and head, both symmetric: scale = absmax / 127.  Q's scale
// also carries D^-0.5 * log2(e), so the dequantized score is already in the log2 units of the online softmax: s = acc * (sq * sk).
// (3) acc is an int32 sum of at most 128 products of two values <= 127 in magnitude (|acc| < 2^21): the mma accumulator starts at the bit pattern 0x4B400000, so after the
// product the register read as a float is 2^23 + 2^22 + acc, and one exact subtraction gives acc as a float (no cvt, that unit runs at 1/8 of the FP32 rate).
constexpr int kQG = 32;                           // query rows per int8 scale (a warp's rows)
constexpr int kKT = 64;                           // key rows per int8 scale = the key tile of flash_i8_kernel
constexpr int kMeanChunk = 256;                   // tokens per block of the K mean
constexpr float kScale = 0.08838834764831845f;    // D^-0.5
constexpr float kMagic = 12582912.0f;             // 2^23 + 2^22, bit pattern 0x4B400000
constexpr int kMagicBits = 0x4B400000;

__device__ __forceinline__ void ld4(const bf16* p, float (&x)[4]) {   // 4 consecutive bf16 -> fp32
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    x[0] = __uint_as_float(u.x << 16);
    x[1] = __uint_as_float(u.x & 0xffff0000u);
    x[2] = __uint_as_float(u.y << 16);
    x[3] = __uint_as_float(u.y & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pack_s8(const float (&x)[4], float inv) {   // round(x * inv) clamped to +-127, first value in the low byte
    uint32_t r = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) r |= (uint32_t(__float2int_rn(fminf(fmaxf(x[e] * inv, -127.0f), 127.0f))) & 0xffu) << (8 * e);
    return r;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// sum of K over a chunk of 256 tokens: block (chunk, head), a warp walks every 8th row, each lane owns 4 channels.  part [nchunk, heads, 128]; fixed summation order (deterministic)
__global__ void __launch_bounds__(256) kmean_part_kernel(const bf16* __restrict__ k, int ld, int N, int heads, float* __restrict__ part) {
    __shared__ float red[8][kD];
    const int h = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * kMeanChunk, r1 = min(r0 + kMeanChunk, N);
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = r0 + w; r < r1; r += 8) {
        float x[4];
        ld4(k + size_t(r) * ld + h * kD + lane * 4, x);
#pragma unroll
        for (int e = 0; e < 4; ++e) s[e] += x[e];
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) red[w][lane * 4 + e] = s[e];
    __syncthreads();
    if (threadIdx.x < kD) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i][threadIdx.x];
        part[(size_t(blockIdx.x) * heads + h) * kD + threadIdx.x] = t;
    }
}
__global__ void kmean_fin_kernel(const float* __restrict__ part, int nchunk, int heads, int N, float* __restrict__ mean) {   // block = head, thread = channel
    float t = 0.0f;
    for (int c = 0; c < nchunk; ++c) t += part[(size_t(c) * heads + blockIdx.x) * kD + threadIdx.x];
    mean[blockIdx.x * kD + threadIdx.x] = t / float(N);
}

// Q -> int8 [heads, N, 128] (head-major: a tile is contiguous), scale per (head, group of 32 rows) in qs [heads, ngroups], and for the sink: ss [heads, N] = (sink - q.mean D^-0.5) log2e.
// One warp per (group, head); two passes over the group's rows (the second one hits the cache).
__global__ void __launch_bounds__(256) quant_q_kernel(const bf16* __restrict__ q, int ld, int N, int heads, const float* __restrict__ kmean, const float* __restrict__ sinks,
                                                      int8_t* __restrict__ q8, float* __restrict__ qs, float* __restrict__ ss) {
    const int h = blockIdx.y, lane = threadIdx.x & 31, grp = blockIdx.x * 8 + (threadIdx.x >> 5), r0 = grp * kQG;
    if (r0 >= N) return;
    const int nr = min(kQG, N - r0), ngroups = (N + kQG - 1) / kQG;
    const bf16* p = q + size_t(h) * kD + lane * 4;
    const float4 mv = *reinterpret_cast<const float4*>(kmean + h * kD + lane * 4);
    const float mean[4] = {mv.x, mv.y, mv.z, mv.w};
    float amax = 0.0f;
    for (int r = 0; r < nr; ++r) {
        float x[4];
        ld4(p + size_t(r0 + r) * ld, x);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
    }
    amax = warp_max(amax);
    const float sq = fmaxf(amax * (1.0f / 127.0f), 1e-12f), inv = 1.0f / sq;   // the floor keeps every scale product > 0 (a zero would turn the -inf mask into NaN)
    if (lane == 0) qs[size_t(h) * ngroups + grp] = sq * (kScale * kLog2e);
    for (int r = 0; r < nr; ++r) {
        float x[4];
        ld4(p + size_t(r0 + r) * ld, x);
        *reinterpret_cast<uint32_t*>(q8 + (size_t(h) * N + r0 + r) * kD + lane * 4) = pack_s8(x, inv);
        if (sinks) {
            float d = x[0] * mean[0] + x[1] * mean[1] + x[2] * mean[2] + x[3] * mean[3];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) ss[size_t(h) * N + r0 + r] = (sinks[h] - d * kScale) * kLog2e;
        }
    }
}
// K - mean -> int8 [heads, N, 128], scale per (head, tile of 64 rows) in ks [heads, ntiles]
__global__ void __launch_bounds__(256) quant_k_kernel(const bf16* __restrict__ k, int ld, int N, int heads, const float* __restrict__ kmean, int8_t* __restrict__ k8,
                                                      float* __restrict__ ks) {
    const int h = blockIdx.y, lane = threadIdx.x & 31, t = blockIdx.x * 8 + (threadIdx.x >> 5), r0 = t * kKT;
    if (r0 >= N) return;
    const int nr = min(kKT, N - r0), ntiles = (N + kKT - 1) / kKT;
    const bf16* p = k + size_t(h) * kD + lane * 4;
    const float4 mv = *reinterpret_cast<const float4*>(kmean + h * kD + lane * 4);
    const float mean[4] = {mv.x, mv.y, mv.z, mv.w};
    float amax = 0.0f;
#pragma unroll 4
    for (int r = 0; r < nr; ++r) {
        float x[4];
        ld4(p + size_t(r0 + r) * ld, x);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x[0] - mean[0]), fabsf(x[1] - mean[1])), fmaxf(fabsf(x[2] - mean[2]), fabsf(x[3] - mean[3]))));
    }
    amax = warp_max(amax);
    const float sk = fmaxf(amax * (1.0f / 127.0f), 1e-12f), inv = 1.0f / sk;
    if (lane == 0) ks[size_t(h) * ntiles + t] = sk;
#pragma unroll 4
    for (int r = 0; r < nr; ++r) {
        float x[4];
        ld4(p + size_t(r0 + r) * ld, x);
#pragma unroll
        for (int e = 0; e < 4; ++e) x[e] -= mean[e];
        *reinterpret_cast<uint32_t*>(k8 + (size_t(h) * N + r0 + r) * kD + lane * 4) = pack_s8(x, inv);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// c += a (16 x 32, row) * b (32 x 8, col), int8 inputs, int32 accumulation
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// byte offset of (row, 16-byte chunk) in a 128-byte-row tile (one int8 row of D = 128), chunk index XOR-swizzled by the row: 8 rows of ldmatrix hit 8 distinct chunks
__device__ __forceinline__ uint32_t sw8(int row, int chunk) { return uint32_t(row) * 128u + (uint32_t(chunk ^ (row & 7)) << 4); }
// rows x 8 chunks of 16 bytes from the head-major int8 array g (row stride 128 bytes) to smem tile `dst`, rows >= n zero-filled
template <int ROWS>
__device__ __forceinline__ void load_tile8(uint32_t dst, const int8_t* g, int row0, int n) {
#pragma unroll
    for (int it = 0; it < ROWS * 8 / kThreads; ++it) {
        const int i = it * kThreads + int(threadIdx.x), r = i >> 3, c = i & 7, gr = row0 + r;
        const bool ok = gr < n;
        cp16(dst + sw8(r, c), g + size_t(ok ? gr : n - 1) * kD + c * 16, ok ? 16 : 0);
    }
}
#endif

// Same block shape as flash_kernel<64> (128 query rows of a head, 4 warps x 32 rows, double-buffered K / V tiles of 64 keys, one barrier per tile).  Only S changes: Q and K tiles are
// int8 (16 KiB + 8 KiB per stage instead of 32 + 16), S = 4 k32 steps of m16n8k32 instead of 8 k16 steps; P V is the bf16 code of flash_kernel verbatim.
// smem: Q 16 KiB | 2 x (K 8 KiB + V 16 KiB) = 64 KiB; the epilogue stages the output through the (dead) K / V buffers, 8 KiB per warp.
__global__ void __launch_bounds__(kThreads, 1) flash_i8_kernel(const FlashArgs a, const int8_t* __restrict__ q8, const int8_t* __restrict__ k8, const float* __restrict__ qs,
                                                               const float* __restrict__ ks, const float* __restrict__ ss) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = kKT, kNT = BN / 8, kQBytes = kBM * kD, kKBytes = BN * kD, kStage = kKBytes + BN * 256;
    extern __shared__ __align__(128) unsigned char smem[];
    const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int h = blockIdx.y, q0 = blockIdx.x * kBM, N = a.N;
    const int8_t* qg = q8 + size_t(h) * N * kD;
    const int8_t* kg = k8 + size_t(h) * N * kD;
    const bf16* vg = a.v + size_t(h) * kD;
    const int ntiles = (N + BN - 1) / BN, ngroups = (N + kQG - 1) / kQG;
    auto stage_k = [&](int s) { return sbase + kQBytes + uint32_t(s) * kStage; };
    auto stage_v = [&](int s) { return sbase + kQBytes + uint32_t(s) * kStage + kKBytes; };

    load_tile8<kBM>(sbase, qg, q0, N);
    load_tile8<BN>(stage_k(0), kg, 0, N);
    load_tile<BN>(stage_v(0), vg, a.ldv, 0, N);
    cp_commit();

    const float qsw = qs[size_t(h) * ngroups + min(q0 / kQG + warp, ngroups - 1)];   // this warp's Q scale (D^-0.5 log2e inside)
    float o[2][16][4];
    float m[2][2], l[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int d = 0; d < 16; ++d) o[mi][d][0] = o[mi][d][1] = o[mi][d][2] = o[mi][d][3] = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {   // the sink of the smoothed problem: logit sink - c of the row (ss), weight 1 on one lane of the quad
            const int row = min(q0 + warp * 32 + mi * 16 + g + 8 * half, N - 1);
            m[mi][half] = a.sinks ? ss[size_t(h) * N + row] : -1e30f;
            l[mi][half] = (a.sinks && tig == 0) ? 1.0f : 0.0f;
        }
    }

    for (int j = 0; j < ntiles; ++j) {
        cp_wait_all();
        __syncthreads();   // tile j (and Q) landed for everybody; everybody left the buffers of tile j - 1
        if (j + 1 < ntiles) {
            load_tile8<BN>(stage_k((j + 1) & 1), kg, (j + 1) * BN, N);
            load_tile<BN>(stage_v((j + 1) & 1), vg, a.ldv, (j + 1) * BN, N);
            cp_commit();
        }
        const uint32_t kb = stage_k(j & 1), vb = stage_v(j & 1);

        // ---- S = Q K^T in int32, accumulators started at the magic pattern
        int acc[2][kNT][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) acc[mi][nt][0] = acc[mi][nt][1] = acc[mi][nt][2] = acc[mi][nt][3] = kMagicBits;
#pragma unroll
        for (int ksn = 0; ksn < 4; ++ksn) {
            uint32_t af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) ldsm4(af[mi], sbase + sw8(warp * 32 + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ksn * 2 + (lane >> 4)));
#pragma unroll
            for (int np = 0; np < BN / 16; ++np) {
                uint32_t bf[4];
                ldsm4(bf, kb + sw8(np * 16 + (lane & 7) + (lane >> 4) * 8, ksn * 2 + ((lane >> 3) & 1)));
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_s8(acc[mi][2 * np], af[mi], bf[0], bf[1]);
                    mma_s8(acc[mi][2 * np + 1], af[mi], bf[2], bf[3]);
                }
            }
        }

        // ---- acc -> float (exact), keys >= N (last tile only) -> -inf
        float s[2][kNT][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) s[mi][nt][e] = __int_as_float(acc[mi][nt][e]) - kMagic;
        if ((j + 1) * BN > N) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const int c0 = j * BN + nt * 8 + 2 * tig;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (c0 >= N) { s[mi][nt][0] = -INFINITY; s[mi][nt][2] = -INFINITY; }
                    if (c0 + 1 >= N) { s[mi][nt][1] = -INFINITY; s[mi][nt][3] = -INFINITY; }
                }
            }
        }

        // ---- online softmax: p = 2^(acc * cs - m), cs = sq * sk (> 0), rows g (half 0) and g + 8 (half 1) of each m16 tile
        const float cs = qsw * ks[size_t(h) * ntiles + j];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) mx = fmaxf(mx, fmaxf(s[mi][nt][2 * half], s[mi][nt][2 * half + 1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float mnew = fmaxf(m[mi][half], mx * cs);
                const float alpha = ex2(m[mi][half] - mnew);
                m[mi][half] = mnew;
                float ls = 0.0f;
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const float p0 = ex2(fmaf(s[mi][nt][2 * half], cs, -mnew)), p1 = ex2(fmaf(s[mi][nt][2 * half + 1], cs, -mnew));
                    s[mi][nt][2 * half] = p0;
                    s[mi][nt][2 * half + 1] = p1;
                    ls += p0 + p1;
                }
                l[mi][half] = l[mi][half] * alpha + ls;
#pragma unroll
                for (int d = 0; d < 16; ++d) { o[mi][d][2 * half] *= alpha; o[mi][d][2 * half + 1] *= alpha; }
            }
        }

        // ---- O += P V (bf16, fp32 accumulation): exactly flash_kernel
#pragma unroll
        for (int kc = 0; kc < BN / 16; ++kc) {
            uint32_t pf[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                pf[mi][0] = pack_bf16(s[mi][2 * kc][0], s[mi][2 * kc][1]);
                pf[mi][1] = pack_bf16(s[mi][2 * kc][2], s[mi][2 * kc][3]);
                pf[mi][2] = pack_bf16(s[mi][2 * kc + 1][0], s[mi][2 * kc + 1][1]);
                pf[mi][3] = pack_bf16(s[mi][2 * kc + 1][2], s[mi][2 * kc + 1][3]);
            }
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t vf[4];
                ldsm4t(vf, vb + sw(kc * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dp * 2 + (lane >> 4)));
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_bf16(o[mi][2 * dp], pf[mi], vf[0], vf[1]);
                    mma_bf16(o[mi][2 * dp + 1], pf[mi], vf[2], vf[3]);
                }
            }
        }
    }

    // ---- epilogue as flash_kernel (O / l, bf16, gate, bf16), staged through the K / V buffers: a barrier first, another warp may still read the last V tile
    __syncthreads();
    unsigned char* stg = smem + kQBytes + warp * 8192;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float lt = l[mi][half];
            lt += __shfl_xor_sync(0xffffffffu, lt, 1);
            lt += __shfl_xor_sync(0xffffffffu, lt, 2);
            const float inv = 1.0f / lt;
            const int rt = mi * 16 + g + 8 * half, gr = q0 + warp * 32 + rt;
            float sg = 1.0f;
            if (a.gate) {
                const float gv = gr < N ? __bfloat162float(a.gate[size_t(gr) * a.ldg + h]) : 0.0f;
                sg = bf16r(1.0f / (1.0f + __expf(-gv)));
            }
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                float v0 = bf16r(o[mi][d][2 * half] * inv), v1 = bf16r(o[mi][d][2 * half + 1] * inv);
                if (a.gate) { v0 *= sg; v1 *= sg; }
                *reinterpret_cast<uint32_t*>(stg + sw(rt, d) + tig * 4) = pack_bf16(v0, v1);
            }
        }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = it * 32 + lane, rt = idx >> 4, c = idx & 15, gr = q0 + warp * 32 + rt;
        if (gr < N) *reinterpret_cast<uint4*>(a.out + size_t(gr) * a.ldo + h * kD + c * 8) = *reinterpret_cast<const uint4*>(stg + sw(rt, c));
    }
#endif
}

// the scratch of flash_attn_int8: int8 Q and K (head-major), their scales, the sink logits, the K mean and its partial sums, each part 256-byte aligned
struct I8Layout {
    size_t q8, k8, qs, ks, ss, kmean, part, total;
    int ngroups, ntiles, nchunk;
    I8Layout(int N, int heads) {
        ngroups = (N + kQG - 1) / kQG;
        ntiles = (N + kKT - 1) / kKT;
        nchunk = (N + kMeanChunk - 1) / kMeanChunk;
        const size_t H = size_t(heads), n = size_t(N);
        size_t o = 0;
        auto take = [&](size_t& at, size_t bytes) { at = o; o += (bytes + 255) & ~size_t(255); };
        take(q8, H * n * kD);
        take(k8, H * n * kD);
        take(qs, H * size_t(ngroups) * 4);
        take(ks, H * size_t(ntiles) * 4);
        take(ss, H * n * 4);
        take(kmean, H * kD * 4);
        take(part, size_t(nchunk) * H * kD * 4);
        total = o;
    }
};

}  // namespace

void rope_table(const float* coords, const float* bands, int N, float* table, cudaStream_t st) {
    if (N <= 0) return;
    rope_table_kernel<<<(N + 127) / 128, 128, 0, st>>>(coords, bands, N, table);
    ck(cudaGetLastError(), "rope_table launch");
}

void attn_prep(bf16* qkv, int ld, int N, int heads, const float* q_norm_w, const float* k_norm_w, int nmod, const int32_t* modality, const float* rope,
               cudaStream_t st) {
    if (N <= 0) return;
    if (ld % 8 != 0 || nmod < 1 || (nmod > 1 && !modality)) throw std::runtime_error("attn_prep: bad arguments");
    const size_t warps = size_t(N) * 2 * heads;
    attn_prep_kernel<<<unsigned((warps + 7) / 8), 256, 0, st>>>(qkv, ld, N, heads, q_norm_w, k_norm_w, nmod, modality, rope);
    ck(cudaGetLastError(), "attn_prep launch");
}

void flash_attn(const FlashArgs& a, int bn, cudaStream_t st) {
    if (a.N <= 0) return;
    auto al = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    if (!a.q || !a.k || !a.v || !a.out || a.heads < 1 || a.ldq % 8 || a.ldk % 8 || a.ldv % 8 || a.ldo % 8 || !al(a.q) || !al(a.k) || !al(a.v) || !al(a.out))
        throw std::runtime_error("flash_attn: bad arguments (pointers 16-byte aligned, strides multiples of 8 elements)");
    if (a.gate && a.ldg < a.heads) throw std::runtime_error("flash_attn: ldg < heads");
    if (bn == 32) launch_flash<32>(a, st);
    else launch_flash<64>(a, st);
}

size_t flash_int8_scratch_bytes(int N, int heads) { return N > 0 && heads > 0 ? I8Layout(N, heads).total : 0; }

void flash_attn_int8(const FlashArgs& a, void* scratch, size_t scratch_bytes, cudaStream_t st, bool prep_only) {
    if (a.N <= 0) return;
    auto al = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    if (!a.q || !a.k || !a.v || !a.out || a.heads < 1 || a.ldq % 8 || a.ldk % 8 || a.ldv % 8 || a.ldo % 8 || !al(a.q) || !al(a.k) || !al(a.v) || !al(a.out))
        throw std::runtime_error("flash_attn_int8: bad arguments (pointers 16-byte aligned, strides multiples of 8 elements)");
    if (a.gate && a.ldg < a.heads) throw std::runtime_error("flash_attn_int8: ldg < heads");
    const I8Layout L(a.N, a.heads);
    if (!scratch || !al(scratch) || scratch_bytes < L.total) throw std::runtime_error("flash_attn_int8: scratch missing, unaligned or smaller than flash_int8_scratch_bytes");
    unsigned char* s = static_cast<unsigned char*>(scratch);
    int8_t *q8 = reinterpret_cast<int8_t*>(s + L.q8), *k8 = reinterpret_cast<int8_t*>(s + L.k8);
    float *qs = reinterpret_cast<float*>(s + L.qs), *ks = reinterpret_cast<float*>(s + L.ks), *ss = reinterpret_cast<float*>(s + L.ss);
    float *kmean = reinterpret_cast<float*>(s + L.kmean), *part = reinterpret_cast<float*>(s + L.part);
    kmean_part_kernel<<<dim3(unsigned(L.nchunk), unsigned(a.heads)), 256, 0, st>>>(a.k, a.ldk, a.N, a.heads, part);
    kmean_fin_kernel<<<unsigned(a.heads), kD, 0, st>>>(part, L.nchunk, a.heads, a.N, kmean);
    quant_q_kernel<<<dim3(unsigned((L.ngroups + 7) / 8), unsigned(a.heads)), 256, 0, st>>>(a.q, a.ldq, a.N, a.heads, kmean, a.sinks, q8, qs, ss);
    quant_k_kernel<<<dim3(unsigned((L.ntiles + 7) / 8), unsigned(a.heads)), 256, 0, st>>>(a.k, a.ldk, a.N, a.heads, kmean, k8, ks);
    ck(cudaGetLastError(), "flash_attn_int8 prep launch");
    if (prep_only) return;
    constexpr int smem = kBM * kD + 2 * (kKT * kD + kKT * 256);
    static bool done[16] = {};
    if (!done[cur_device()]) {
        ck(cudaFuncSetAttribute(flash_i8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem), "cudaFuncSetAttribute");
        done[cur_device()] = true;
    }
    flash_i8_kernel<<<dim3(unsigned((a.N + kBM - 1) / kBM), unsigned(a.heads)), kThreads, smem, st>>>(a, q8, k8, qs, ks, ss);
    ck(cudaGetLastError(), "flash_i8_kernel launch");
}

}  // namespace magi2::k
