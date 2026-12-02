// src/magi2/layer_ops.cu - the J4 kernels of strata-magi2: what surrounds the layers.  Row RMSNorm, the mHC (4-stream residual) coefficients and
// mixes, the temporal embedding, the embedder epilogue, and one small fp32 / bf16 GEMM for the adapters and linear_g.  See kernels.cuh for the contract.
//
// Numerics follow tools/magi2_ref/model.py (itself checked against SandAI): fp32 math, bf16 only where the reference rounds to the stream dtype.  The
// products that the reference rounds separately are kept separate (__fmul_rn / __fadd_rn) so that the compiler does not contract them into an FMA.
#include <cmath>

#include "kernels.cuh"

namespace magi2::k {
namespace {

constexpr int kStreams = 4, kHidden = 3072, kStreamDim = kStreams * kHidden;   // the mHC residual: 4 streams of 3072 = 12288 per token
constexpr int kCoef = 24;                                                      // pre(4) | post(4) | res(4 x 4)
constexpr int kTimeDim = 64;

void launch_ck(const char* what) { ck(cudaGetLastError(), what); }

__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float ldf(const float& v) { return v; }
__device__ __forceinline__ float ldf(const bf16& v) { return __bfloat162float(v); }
__device__ __forceinline__ void stf(float* p, float v) { *p = v; }
__device__ __forceinline__ void stf(bf16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ float sigmoidf(float v) { return 1.0f / (1.0f + expf(-v)); }

// sum over the block (blockDim a multiple of 32); every thread gets the same value; red: 32 floats of shared memory
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();   // `red` may still be read by a previous call
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < int(blockDim.x >> 5); ++i) s += red[i];
    return s;
}

// ---- RMSNorm: y = x * (1 / sqrt(mean(x^2) + 1e-6)) * (w + 1), one block per row ---------------------------------------------------------
template <typename TO>
__global__ void rmsnorm_kernel(const bf16* __restrict__ x, TO* __restrict__ y, int D, const float* __restrict__ w, int nmod, const int32_t* __restrict__ modality) {
    __shared__ float red[32];
    const size_t row = blockIdx.x;
    const bf16* xr = x + row * size_t(D);
    float ss = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) { const float v = __bfloat162float(xr[c]); ss += v * v; }
    ss = block_sum(ss, red);
    const float r = 1.0f / sqrtf(ss / float(D) + 1e-6f);
    const float* wm = w + (nmod > 1 ? size_t(modality[row]) * size_t(D) : size_t(0));
    for (int c = threadIdx.x; c < D; c += blockDim.x) stf(y + row * size_t(D) + c, __fmul_rn(__fmul_rn(__bfloat162float(xr[c]), r), wm[c] + 1.0f));
}

// ---- mHC coefficients: one block per token ----------------------------------------------------------------------------------------------
// h = RMSNorm_fp32(stream row, mhc_norm) @ phi [12288, 24]; pre = bf16(sigmoid(alpha_pre * scale * h_pre + bias_pre)), post = bf16(2 sigmoid(..)),
// res = bf16(Sinkhorn(alpha_res * scale * h_res + bias_res)): exp(h - max), then 20 times (columns / (sum + eps), rows / (sum + eps)).
__global__ void mhc_coef_kernel(const bf16* __restrict__ s, MhcW w, const int32_t* __restrict__ modality, float scale, float* __restrict__ coef) {
    __shared__ float red[32], part[256][kCoef + 1], hs[kCoef];
    const size_t n = blockIdx.x;
    const bf16* x = s + n * kStreamDim;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < kStreamDim; c += 256) { const float v = __bfloat162float(x[c]); ss += v * v; }
    ss = block_sum(ss, red);
    const float r = 1.0f / sqrtf(ss / float(kStreamDim) + 1e-6f);
    const float* wn = w.norm + (w.nmod > 1 ? size_t(modality[n]) * kStreamDim : size_t(0));
    float acc[kCoef] = {};
    for (int c = threadIdx.x; c < kStreamDim; c += 256) {
        const float nv = __fmul_rn(__fmul_rn(__bfloat162float(x[c]), r), wn[c] + 1.0f);
        const float* ph = w.phi + size_t(c) * kCoef;
#pragma unroll
        for (int j = 0; j < kCoef; ++j) acc[j] += nv * ph[j];
    }
#pragma unroll
    for (int j = 0; j < kCoef; ++j) part[threadIdx.x][j] = acc[j];
    __syncthreads();
    if (threadIdx.x < kCoef) {
        float t = 0.0f;
        for (int i = 0; i < 256; ++i) t += part[i][threadIdx.x];
        hs[threadIdx.x] = t;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float* o = coef + n * kCoef;
    const float ap = __fmul_rn(w.a_pre[0], scale), aq = __fmul_rn(w.a_post[0], scale), ar = __fmul_rn(w.a_res[0], scale);
    for (int j = 0; j < 4; ++j) {
        o[j] = bf16r(sigmoidf(__fadd_rn(__fmul_rn(ap, hs[j]), w.b_pre[j])));
        o[4 + j] = bf16r(2.0f * sigmoidf(__fadd_rn(__fmul_rn(aq, hs[4 + j]), w.b_post[j])));
    }
    float m[16], mx = -INFINITY;
    for (int j = 0; j < 16; ++j) { m[j] = __fadd_rn(__fmul_rn(ar, hs[8 + j]), w.b_res[j]); mx = fmaxf(mx, m[j]); }
    for (int j = 0; j < 16; ++j) m[j] = expf(m[j] - mx);
    for (int it = 0; it < 20; ++it) {
        for (int j = 0; j < 4; ++j) {   // column sums (the reference's sum over dim -2), then row sums (dim -1)
            const float cs = m[j] + m[4 + j] + m[8 + j] + m[12 + j] + 1e-12f;
            for (int i = 0; i < 4; ++i) m[4 * i + j] /= cs;
        }
        for (int i = 0; i < 4; ++i) {
            const float rs = m[4 * i] + m[4 * i + 1] + m[4 * i + 2] + m[4 * i + 3] + 1e-12f;
            for (int j = 0; j < 4; ++j) m[4 * i + j] /= rs;
        }
    }
    for (int j = 0; j < 16; ++j) o[8 + j] = bf16r(m[j]);
}

// u[n][c] = bf16(sum_j pre_j * s[n][j][c])
__global__ void mhc_pre_kernel(const bf16* __restrict__ s, const float* __restrict__ coef, bf16* __restrict__ u) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kHidden) return;
    const size_t n = blockIdx.y;
    const float* cf = coef + n * kCoef;
    const bf16* x = s + n * kStreamDim + c;
    float a = 0.0f;
#pragma unroll
    for (int j = 0; j < kStreams; ++j) a += cf[j] * __bfloat162float(x[j * kHidden]);
    u[n * kHidden + c] = __float2bfloat16_rn(a);
}

// s[n][i][c] = bf16(sum_j res_ij s[n][j][c] + post_i * y[n][c]), in place (each thread owns the four streams of one (n, c))
__global__ void mhc_connect_kernel(bf16* __restrict__ s, const bf16* __restrict__ y, const float* __restrict__ coef) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kHidden) return;
    const size_t n = blockIdx.y;
    const float* cf = coef + n * kCoef;
    bf16* x = s + n * kStreamDim + c;
    float v[kStreams];
#pragma unroll
    for (int j = 0; j < kStreams; ++j) v[j] = __bfloat162float(x[j * kHidden]);
    const float yv = __bfloat162float(y[n * kHidden + c]);
#pragma unroll
    for (int i = 0; i < kStreams; ++i) {
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < kStreams; ++j) a += cf[8 + 4 * i + j] * v[j];
        x[i * kHidden] = __float2bfloat16_rn(__fadd_rn(a, __fmul_rn(cf[4 + i], yv)));
    }
}

// ---- temporal embedding (sinusoidal_embedding_1d(64, t)): cos | sin of t * 1000 * exp(-ln(10000) j / 32), j = 0..31 ---------------------------------
__global__ void time_embed_kernel(const float* __restrict__ t, float* __restrict__ out) {
    const int c = threadIdx.x, j = c & 31;
    const float freq = expf(__fdiv_rn(__fmul_rn(-9.210340371976184f, float(j)), 32.0f));
    const float arg = __fmul_rn(__fmul_rn(t[blockIdx.x], 1000.0f), freq);
    out[size_t(blockIdx.x) * kTimeDim + c] = c < 32 ? cosf(arg) : sinf(arg);
}

// y[r][c] = bf16(c < 64 ? time[r][c] : acc[r][c] + bias[c]), c < 12288: the embedders' output, the time overwriting the first 64 channels
__global__ void embed_finish_kernel(const float* __restrict__ acc, const float* __restrict__ bias, const float* __restrict__ time, bf16* __restrict__ y) {
    const size_t r = blockIdx.x;
    for (int c = threadIdx.x; c < kStreamDim; c += blockDim.x)
        y[r * kStreamDim + c] = __float2bfloat16_rn(c < kTimeDim ? time[r * kTimeDim + c] : acc[r * kStreamDim + c] + bias[c]);
}

// ---- C[m][n] = sum_k A[m * lda + k] * B[n * K + k] (+ bias[n]), fp32 accumulation: 64 x 64 tiles, 4 x 4 per thread, K % 16 == 0 ----------------------
template <typename TA, typename TB, typename TC>
__global__ void gemm_nt_kernel(const TA* __restrict__ A, int lda, const TB* __restrict__ B, const float* __restrict__ bias, TC* __restrict__ C, int ldc, int M, int N, int K) {
    __shared__ float As[64][17], Bs[64][17];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int e = threadIdx.x; e < 64 * 16; e += 256) {
            const int r = e >> 4, c = e & 15;
            As[r][c] = m0 + r < M ? ldf(A[size_t(m0 + r) * lda + k0 + c]) : 0.0f;
            Bs[r][c] = n0 + r < N ? ldf(B[size_t(n0 + r) * K + k0 + c]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = As[ty * 4 + i][kk]; b[i] = Bs[tx * 4 + i][kk]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + ty * 4 + i, n = n0 + tx * 4 + j;
            if (m < M && n < N) stf(C + size_t(m) * ldc + n, acc[i][j] + (bias ? bias[n] : 0.0f));
        }
}

template <typename TA, typename TB, typename TC>
void gemm_nt_launch(const TA* A, int lda, const TB* B, const float* bias, TC* C, int ldc, int M, int N, int K, cudaStream_t st) {
    if (M <= 0) return;
    if (K % 16) throw std::runtime_error("gemm_nt: K must be a multiple of 16");
    gemm_nt_kernel<<<dim3(unsigned((N + 63) / 64), unsigned((M + 63) / 64)), 256, 0, st>>>(A, lda, B, bias, C, ldc, M, N, K);
    launch_ck("gemm_nt");
}

}  // namespace

void rmsnorm(const bf16* x, bf16* y, int rows, int D, const float* w, int nmod, const int32_t* modality, cudaStream_t st) {
    if (rows <= 0) return;
    rmsnorm_kernel<<<unsigned(rows), 256, 0, st>>>(x, y, D, w, nmod, modality);
    launch_ck("rmsnorm");
}
void rmsnorm(const bf16* x, float* y, int rows, int D, const float* w, int nmod, const int32_t* modality, cudaStream_t st) {
    if (rows <= 0) return;
    rmsnorm_kernel<<<unsigned(rows), 256, 0, st>>>(x, y, D, w, nmod, modality);
    launch_ck("rmsnorm");
}

void mhc_coef(const bf16* s, const MhcW& w, const int32_t* modality, int N, float* coef, cudaStream_t st) {
    if (N <= 0) return;
    const float scale = float(1.0 / std::sqrt(double(kStreamDim)));   // 1 / sqrt(4 * 3072), a python double rounded to fp32 as torch does
    mhc_coef_kernel<<<unsigned(N), 256, 0, st>>>(s, w, modality, scale, coef);
    launch_ck("mhc_coef");
}
void mhc_pre(const bf16* s, const float* coef, int N, bf16* u, cudaStream_t st) {
    if (N <= 0) return;
    mhc_pre_kernel<<<dim3(kHidden / 256, unsigned(N)), 256, 0, st>>>(s, coef, u);
    launch_ck("mhc_pre");
}
void mhc_connect(bf16* s, const bf16* y, const float* coef, int N, cudaStream_t st) {
    if (N <= 0) return;
    mhc_connect_kernel<<<dim3(kHidden / 256, unsigned(N)), 256, 0, st>>>(s, y, coef);
    launch_ck("mhc_connect");
}

void time_embed(const float* t, int N, float* out, cudaStream_t st) {
    if (N <= 0) return;
    time_embed_kernel<<<unsigned(N), kTimeDim, 0, st>>>(t, out);
    launch_ck("time_embed");
}
void embed_finish(const float* acc, const float* bias, const float* time, int rows, bf16* y, cudaStream_t st) {
    if (rows <= 0) return;
    embed_finish_kernel<<<unsigned(rows), 256, 0, st>>>(acc, bias, time, y);
    launch_ck("embed_finish");
}

void gemm_nt(const float* A, int lda, const float* B, const float* bias, float* C, int ldc, int M, int N, int K, cudaStream_t st) {
    gemm_nt_launch(A, lda, B, bias, C, ldc, M, N, K, st);
}
void gemm_nt(const bf16* A, int lda, const bf16* B, const float* bias, bf16* C, int ldc, int M, int N, int K, cudaStream_t st) {
    gemm_nt_launch(A, lda, B, bias, C, ldc, M, N, K, st);
}

}  // namespace magi2::k
