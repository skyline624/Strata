// src/magi2/attention.cu - the J3 kernels of strata-magi2: RoPE table, q/k RMSNorm + partial 3D RoPE prologue, non-causal flash attention
// with a learned sink per head and a fused sigmoid gate.  See kernels.cuh for the contract.  Targets sm_86 (mma.sync m16n8k16 bf16, ldmatrix,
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

}  // namespace magi2::k
