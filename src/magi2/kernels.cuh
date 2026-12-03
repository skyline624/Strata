// src/magi2/kernels.cuh - the J2 kernels of strata-magi2: ConvRot rotation + int8 quantization, int8 tensor-core GEMM (dense and
// grouped per expert), sigmoid router, SwiGLU7, grouped MoE.  Included by .cu files only.
//
// Conventions (docs/magi2/plan.md, tools/magi2_ref/convrot.py):
//  - a linear is W int8 [out, in] row-major, already rotated, with one fp32 scale per output row (weight_scale [out, 1]);
//  - an activation row x [K] is rotated per group of g = 256 (else 64, 16, 4) values by H = kron(H4...)/sqrt(g), then quantized to
//    int8 per row with an fp32 scale; y[m][n] = (acc_int32 * s_x[m]) * s_w[n];
//  - everything here is asynchronous on the given stream and reports launch errors through cudaGetLastError().
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace magi2::k {

using bf16 = __nv_bfloat16;

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---- device buffers with a global budget (the GPUs are shared with production engines: strata-magi2 refuses to go past it)
size_t& budget_used();
size_t& budget_limit();   // bytes; set by the CLI (--budget-mib)

template <typename T>
class Dev {
public:
    Dev() = default;
    explicit Dev(size_t n) { alloc(n); }
    ~Dev() { release(); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) { release(); p_ = o.p_; n_ = o.n_; o.p_ = nullptr; o.n_ = 0; }
        return *this;
    }
    void alloc(size_t n) {
        release();
        const size_t b = std::max<size_t>(n * sizeof(T), 16);
        if (budget_used() + b > budget_limit())
            throw std::runtime_error("device budget exceeded: " + std::to_string((budget_used() + b) >> 20) + " MiB wanted, limit " +
                                     std::to_string(budget_limit() >> 20) + " MiB (--budget-mib)");
        ck(cudaMalloc(&p_, b), "cudaMalloc");
        budget_used() += b;
        n_ = n;
    }
    void release() {
        if (p_) { cudaFree(p_); budget_used() -= std::max<size_t>(n_ * sizeof(T), 16); }
        p_ = nullptr;
        n_ = 0;
    }
    void up(const void* host, size_t n_elems, size_t at = 0) {
        ck(cudaMemcpy(p_ + at, host, n_elems * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    void down(void* host, size_t n_elems, size_t at = 0) const {
        ck(cudaMemcpy(host, p_ + at, n_elems * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    }
    void zero() { ck(cudaMemset(p_, 0, n_ * sizeof(T)), "memset"); }
    T* get() const { return p_; }
    size_t size() const { return n_; }
    operator T*() const { return p_; }

private:
    T* p_ = nullptr;
    size_t n_ = 0;
};

// ---- rotation + quantization ------------------------------------------------------------------------------------------------------
int group_size_for(int K);   // largest of 256, 64, 16, 4 dividing K (quantize_int8_convrot_weight's rule); throws if none

// Port: the comfy-kitchen / port arithmetic on bf16 activations - the rotated values are rounded to bf16, the quantization divides in
//       bf16 by the bf16-rounded scale (the reference's "w8a8").
// Fp32: rotation and quantization in fp32 (the reference's "exact" input side); planes = 2 adds a second int8 plane holding the
//       residual in units of s/128 (see gemm_s8): the activation is then represented to ~2^-14 of the row's absmax.
enum class Flavor { Port, Fp32 };

// x [rows, K] -> q [rows, planes*K] (plane 2 at column K), s [rows] fp32 (scale of plane 1).  xr (optional, bf16 [rows, K]): the
// rotated values rounded to bf16 (tests).  K <= 12288 (K % 256 != 0: K <= 12000 or so, one block per row).  x and q 16-byte aligned for the fast path
// (K % 256 == 0), which is bit-identical to rot_quant_ref.
void rot_quant(const bf16* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st);
void rot_quant(const float* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st);
// the rows of x, q and s `ldx`, `ldq`, `lds` elements apart (one head's rows of an [rows, H * 256] input: x + h * 256, ldx = H * 256, q + h * planes * 256,
// ldq = H * planes * 256, s + h, lds = H); K % 256 == 0 and aligned, always the fast path; the same values as the contiguous call
void rot_quant_strided(const bf16* x, int ldx, int8_t* q, int ldq, float* s, int lds, int rows, int K, Flavor f, int planes, cudaStream_t st);
// the first-version kernel (one block per row, a barrier per butterfly level): the reference the fast path (K % 256 == 0) is tested against bit for bit,
// and the path taken for the other group sizes
void rot_quant_ref(const bf16* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st);
void rot_quant_ref(const float* x, int8_t* q, float* s, bf16* xr, int rows, int K, Flavor f, int planes, cudaStream_t st);

// ---- dense GEMM ------------------------------------------------------------------------------------------------------------------
// out[m][n] = (acc[m][n] * sx[m] * (planes == 2 ? 1/128 : 1)) * sw[n] with acc = sum_k A[m][k] * W[n][k] (int32, exact), where for
// planes == 2 A is [M, 2K] and acc = 128 * (plane 1 . W) + (plane 2 . W).  Needs N % 128 == 0 and K % 64 == 0.
// The int32 sum of plane 1 times 128 must not overflow: |plane 1 . W| < 2^24, true for any real activation (K <= 8192 would need
// every product at the extreme and aligned).
struct DenseGemm {
    const int8_t* A = nullptr;
    const float* sx = nullptr;
    int planes = 1;
    const int8_t* W = nullptr;
    const float* sw = nullptr;
    int M = 0, N = 0, K = 0;
    void* out = nullptr;   // bf16 or float [M, N]
    bool out_f32 = false;
};
void gemm_s8(const DenseGemm& g, cudaStream_t st);

// ---- elementwise ----------------------------------------------------------------------------------------------------------------
// y[r][c] = swiglu7(x[r][col0 + 2c], x[r][col0 + 2c + 1]) for c < F (gate = even column, linear = odd, as the reference)
void swiglu7(const bf16* x, bf16* y, int rows, int F, int ld_in, int col0, int ld_out, cudaStream_t st);
void swiglu7(const float* x, float* y, int rows, int F, int ld_in, int col0, int ld_out, cudaStream_t st);
void add_bf16(const bf16* a, const bf16* b, bf16* out, size_t n, cudaStream_t st);   // bf16(a + b)

// ---- router ---------------------------------------------------------------------------------------------------------------------
// xh [N, H*256] bf16 (the MoE input after split_linear), gate [H*256, 256] fp32 (head h's expert e = row h*256+e), bias [H*256] fp32.
// scores = sigmoid(x_h . gate_e) fp32; top-6 of scores + bias (ties: lowest expert); probs = scores of the kept experts / their sum
// (eps 1e-12) * route_scale.  idx, probs: [N, H, 6] (descending selection score); scores (optional): [N, H, 256].
void route(const bf16* xh, const float* gate, const float* bias, int N, int H, float route_scale, int32_t* idx, float* probs, float* scores,
           cudaStream_t st);

// cnt[head * 256 + expert] += 1 for each of the n picks of idx [n / 6, H, 6] (J5: the routing profile that ranks the experts); cnt: u32 [H * 256], accumulated across calls
void route_count(const int32_t* idx, int64_t n, int H, uint32_t* cnt, cudaStream_t st);

// ---- grouped MoE ------------------------------------------------------------------------------------------------------------------
// Per-global-expert device pointer tables (E = H*256 entries each, gid = head*256 + expert); an entry may be null for an expert whose
// weights are not resident - its rows are skipped and their outputs are undefined.  gate/up: int8 [1280, 256] + scale [1280];
// down: int8 [256, 1280] + scale [256].
struct MoeBank {
    const int8_t* const* gate = nullptr;
    const float* const* gate_s = nullptr;
    const int8_t* const* up = nullptr;
    const float* const* up_s = nullptr;
    const int8_t* const* down = nullptr;
    const float* const* down_s = nullptr;
};

constexpr int kExpertIn = 256, kExpertHid = 1280, kTopK = 6, kPerHead = 256;

// The grouping of one block of tokens (which slot of the expert-sorted rows each (token, head, k) route takes), independent of the heads: slot, src [nc * H * 6], tab [4 * H * 256 + 2].
// moe_plan builds it once, moe_experts then runs any group of heads on it, so a layer that streams its experts a head at a time groups and quantizes each block once.
struct MoePlan { int32_t *slot = nullptr, *src = nullptr, *tab = nullptr; };

// scratch for up to cap_tokens tokens x H heads; mode 0: W8A8 (Port flavor, one plane), mode 1: W8A8x2 (Fp32 flavor, two planes: the
// activation error drops to ~1e-5, standing in for the reference's W8A16)
struct MoeWork {
    int cap_tokens = 0, heads = 0, mode = 0;
    int planes() const { return mode == 1 ? 2 : 1; }
    Dev<int8_t> xq;
    Dev<float> xs;
    Dev<int32_t> ids, slot, src, tab;   // slot, src, tab: the plan moe_routed keeps for itself (the fed path keeps one per block instead, see MoePlan)
    Dev<int2> tiles;
    Dev<bf16> hb;
    Dev<int8_t> hq;
    Dev<float> hs, yd;
    int cap_tiles = 0;
    void alloc(int cap_tokens, int heads, int mode);
    size_t bytes() const;
    size_t plan_ints() const { return 2 * size_t(cap_tokens) * heads * kTopK + 4 * size_t(heads) * kPerHead + 2; }   // ints of one MoePlan (~2.4 MB at 4096 tokens)
    MoePlan plan(int32_t* base) const;
};

void moe_plan(const int32_t* idx, int nc, int H, MoeWork& w, const MoePlan& p, cudaStream_t st);   // idx [nc, H, 6]; w.ids is scratch
// heads [head_lo, head_hi) of the block planned in `p`: out [nc, H*256] columns of those heads only; `bank` holds their experts (null entries skipped).  hb / hq / yd take
// only the group's routes.  Same values as moe_routed on the same data.
void moe_experts(const bf16* xh, const float* probs, int nc, int H, const MoeBank& bank, MoeWork& w, const MoePlan& p, int head_lo, int head_hi, bf16* out, cudaStream_t st);

struct MoeTimes { float quant_x = 0, group = 0, gate_up = 0, quant_h = 0, down = 0, combine = 0; };   // ms, filled when `times` != null

// xh [nc, H*256] bf16, idx/probs [nc, H, 6]; out [nc, H*256] bf16 written for heads head_lo..head_hi-1 only (the other columns are left
// alone: the test runs the heads in groups to keep the resident experts small).
void moe_routed(const bf16* xh, const int32_t* idx, const float* probs, int nc, int H, const MoeBank& bank, MoeWork& w, int head_lo, int head_hi,
                bf16* out, cudaStream_t st, MoeTimes* times = nullptr);

// ---- attention (J3, attention.cu) -----------------------------------------------------------------------------------------------------
// MAGI-2 attention: 24 heads x 128, fully bidirectional, q/k RMSNorm (fp32, weight + 1, per modality), partial split-half RoPE on channels
// 0..95, one learned sink logit per head (an extra key with no value), sigmoid gate per head on the output.  bf16 q/k/v, fp32 accumulation.
// All tensors are "token-major": element (n, h, d) at base[n * ld + h * 128 + d]; ld % 8 == 0, bases 16-byte aligned.
constexpr int kHeadDim = 128, kRopeDim = 96;

// coords [N, 9] fp32 (t, h, w, T, H, W, refT, refH, refW) and bands [16] fp32 -> table [N, 96] fp32 = [sin(3 axes x 16 bands) | cos(...)]
// (tools/magi2_ref/model.py rope_table).  size = 1 with ref != 1 is not handled (inf), the model never produces it.
void rope_table(const float* coords, const float* bands, int N, float* table, cudaStream_t st);

// In place on the output of linear_qkv ([N, ld] bf16, q at column 0, k at heads*128, v at 2*heads*128 left alone): q and k per head are
// RMS-normalized, rotated by the table (fp32 math) and rounded to bf16.  q_norm_w / k_norm_w: fp32 [nmod * 128] (the stored delta, the
// kernel adds 1); modality [N] int32 selects the slice when nmod > 1 (layers 0, 1, 38, 39: nmod = 3).
void attn_prep(bf16* qkv, int ld, int N, int heads, const float* q_norm_w, const float* k_norm_w, int nmod, const int32_t* modality, const float* rope,
               cudaStream_t st);

struct FlashArgs {
    const bf16* q = nullptr;
    const bf16* k = nullptr;
    const bf16* v = nullptr;
    int ldq = 0, ldk = 0, ldv = 0;      // elements between tokens (9216 when q, k, v are the three slices of the qkv buffer)
    const float* sinks = nullptr;       // [heads] fp32 sink logits; null = plain softmax
    const bf16* gate = nullptr;         // [N, ldg] bf16 linear_g output; null = no gate (the "core" output of the reference)
    int ldg = 0;
    bf16* out = nullptr;                // [N, ldo] bf16
    int ldo = 0;
    int N = 0, heads = 24;
};
// out = bf16(bf16(softmax([q k^T / sqrt(128), sink]) [v; 0]) * bf16(sigmoid(gate))).  bn = key tile: 32 or 64 (0: 64).
void flash_attn(const FlashArgs& a, int bn, cudaStream_t st);

// The int8 variant (SageAttention v1): same arguments, same output layout and gate / sink semantics, S = Q K^T on the int8 tensor cores.  K is smoothed (minus its mean over the
// tokens, per head and channel), Q is quantized per 32 rows and head, K per 64 rows and head (absmax / 127); P V stays bf16 with fp32 accumulation.  The sink logit of each row
// is corrected for the smoothing.  Needs scratch of flash_int8_scratch_bytes(N, heads) bytes (16-byte aligned, device): int8 Q and K (2 x heads x N x 128), scales, the K mean.
// Four small kernels (mean, mean, Q, K quantization), then the flash kernel; prep_only = true stops after the quantization (to time it).
size_t flash_int8_scratch_bytes(int N, int heads);
void flash_attn_int8(const FlashArgs& a, void* scratch, size_t scratch_bytes, cudaStream_t st, bool prep_only = false);

// ---- what surrounds the layers (J4, layer_ops.cu) ----------------------------------------------------------------------------------------------
// y[r] = x[r] * (1 / sqrt(mean(x[r]^2) + 1e-6)) * (w + 1), fp32 math, one rounding to the output type.  w: fp32 [nmod * D]; nmod > 1: the slice of modality[r]
// (int32 [rows]).  The reference's MultiModalityRMSNorm: pre_norm of the attention and MLP branches (D = 3072), final norms (D = 12288, fp32 output).
void rmsnorm(const bf16* x, bf16* y, int rows, int D, const float* w, int nmod, const int32_t* modality, cudaStream_t st);
void rmsnorm(const bf16* x, float* y, int rows, int D, const float* w, int nmod, const int32_t* modality, cudaStream_t st);

// mHC: the residual of a token is 4 streams of 3072 (bf16 [N, 12288]).  One branch's parameters (device pointers, fp32): norm [nmod * 12288] (shared by the
// attention and MLP branches), phi [12288, 24], alpha_* [1], bias_pre / bias_post [4], bias_res [4, 4].
struct MhcW {
    const float *norm = nullptr, *phi = nullptr, *a_pre = nullptr, *a_post = nullptr, *a_res = nullptr, *b_pre = nullptr, *b_post = nullptr, *b_res = nullptr;
    int nmod = 1;
};
// coef [N, 24] fp32 = pre(4) | post(4) | res(4 x 4, row by row), already rounded to bf16 as the reference does (the stream dtype)
void mhc_coef(const bf16* s, const MhcW& w, const int32_t* modality, int N, float* coef, cudaStream_t st);
void mhc_pre(const bf16* s, const float* coef, int N, bf16* u, cudaStream_t st);                 // u [N, 3072] = sum_j pre_j s_j (the branch input)
void mhc_connect(bf16* s, const bf16* y, const float* coef, int N, cudaStream_t st);              // s_i <- sum_j res_ij s_j + post_i y, in place

// t [N] fp32 (the normalized timestep of each token, 0 for text) -> out [N, 64] fp32 = cos | sin of 1000 t exp(-ln(10000) j / 32)
void time_embed(const float* t, int N, float* out, cudaStream_t st);
// y [rows, 12288] bf16 = the embedder output acc [rows, 12288] fp32 + bias, with the first 64 channels replaced by time [rows, 64]
void embed_finish(const float* acc, const float* bias, const float* time, int rows, bf16* y, cudaStream_t st);

// C[m][n] = sum_k A[m * lda + k] B[n * K + k] (+ bias[n]) for m < M, n < N: row-major A and weights B [N, K], fp32 accumulation, K % 16 == 0.  Not fast, simple:
// the adapters (fp32) and linear_g (bf16, N = 24) are far from the critical path.
void gemm_nt(const float* A, int lda, const float* B, const float* bias, float* C, int ldc, int M, int N, int K, cudaStream_t st);
void gemm_nt(const bf16* A, int lda, const bf16* B, const float* bias, bf16* C, int ldc, int M, int N, int K, cudaStream_t st);

}  // namespace magi2::k
