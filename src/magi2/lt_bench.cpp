// src/magi2/lt_bench.cpp - see lt_bench.hpp.
#include "lt_bench.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace magi2 {
namespace {

#define LT(x)                                                                                                                       \
    do {                                                                                                                            \
        cublasStatus_t st_ = (x);                                                                                                   \
        if (st_ != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cuBLASLt ") + #x + " failed: status " + std::to_string(int(st_))); \
    } while (0)

struct Lt {
    cublasLtHandle_t h = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    void* ws = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ~Lt() {
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        if (ws) cudaFree(ws);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
        if (h) cublasLtDestroy(h);
    }
};

}  // namespace

LtResult lt_bench_int8(int M, int N, int K, const int8_t* A, const int8_t* W, int32_t* out, int iters, int max_algos) {
    Lt l;
    LT(cublasLtCreate(&l.h));
    LT(cublasLtMatmulDescCreate(&l.op, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    LT(cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    LT(cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    // column-major view of the row-major operands: W [N][K] is K x N (used transposed), A [M][K] is K x M, out [M][N] is N x M
    LT(cublasLtMatrixLayoutCreate(&l.la, CUDA_R_8I, uint64_t(K), uint64_t(N), int64_t(K)));
    LT(cublasLtMatrixLayoutCreate(&l.lb, CUDA_R_8I, uint64_t(K), uint64_t(M), int64_t(K)));
    LT(cublasLtMatrixLayoutCreate(&l.lc, CUDA_R_32I, uint64_t(N), uint64_t(M), int64_t(N)));
    const size_t ws_bytes = size_t(64) << 20;
    if (cudaMalloc(&l.ws, ws_bytes) != cudaSuccess) throw std::runtime_error("cuBLASLt: workspace allocation failed");
    LT(cublasLtMatmulPreferenceCreate(&l.pref));
    LT(cublasLtMatmulPreferenceSetAttribute(l.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof ws_bytes));
    cublasLtMatmulHeuristicResult_t res[64];
    int n = 0;
    LT(cublasLtMatmulAlgoGetHeuristic(l.h, l.op, l.la, l.lb, l.lc, l.lc, l.pref, std::min(64, std::max(1, max_algos)), res, &n));
    if (n == 0) throw std::runtime_error("cuBLASLt: no algorithm for this int8 shape");
    cudaEventCreate(&l.e0);
    cudaEventCreate(&l.e1);
    LtResult r;
    r.algos = n;
    r.best_ms = 1e30;
    const int32_t alpha = 1, beta = 0;
    for (int i = 0; i < n; ++i) {
        auto run = [&]() {
            return cublasLtMatmul(l.h, l.op, &alpha, W, l.la, A, l.lb, &beta, out, l.lc, out, l.lc, &res[i].algo, l.ws, ws_bytes, nullptr);
        };
        if (run() != CUBLAS_STATUS_SUCCESS) continue;
        run();
        cudaEventRecord(l.e0, nullptr);
        for (int it = 0; it < iters; ++it) run();
        cudaEventRecord(l.e1, nullptr);
        cudaEventSynchronize(l.e1);
        float t = 0;
        cudaEventElapsedTime(&t, l.e0, l.e1);
        const double ms = t / iters;
        if (i == 0 || r.first_ms == 0) r.first_ms = ms;
        if (ms < r.best_ms) { r.best_ms = ms; r.best = i; }
    }
    if (cudaGetLastError() != cudaSuccess || r.best < 0) throw std::runtime_error("cuBLASLt: every algorithm failed at run time");
    {   // what the winner is made of (tile / stages ids are cublasLtMatmulTile_t / cublasLtMatmulStages_t enum values)
        const cublasLtMatmulAlgo_t& al = res[r.best].algo;
        uint32_t tile = 0, stages = 0, swz = 0, custom = 0, red = 0;
        int32_t splitk = 0;
        size_t w = 0;
        cublasLtMatmulAlgoConfigGetAttribute(&al, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof tile, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&al, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof stages, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&al, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof splitk, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&al, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof swz, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&al, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom, sizeof custom, &w);
        cublasLtMatmulAlgoConfigGetAttribute(&al, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof red, &w);
        std::snprintf(r.desc, sizeof r.desc, "tile_id=%u stages_id=%u splitk=%d swizzle=%u custom=%u reduction=%u workspace=%zu", tile, stages, int(splitk), swz, custom, red,
                      res[r.best].workspaceSize);
    }
    return r;
}

}  // namespace magi2
