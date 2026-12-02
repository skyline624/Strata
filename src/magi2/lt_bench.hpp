// src/magi2/lt_bench.hpp - the cuBLASLt int8 (IMMA) baseline used by bench-gemm (lt_bench.cpp, host compiler: nvcc 13 chokes on the vector of
// cublasLtMatmulHeuristicResult_t).
#pragma once

#include <cstdint>

namespace magi2 {

struct LtResult {
    double best_ms = 0, first_ms = 0;   // best of the algorithms the heuristic returned / the heuristic's first choice
    int algos = 0, best = -1;
    char desc[160] = {};   // the winner's tile / stages / split-K ids
};

// out[m][n] (int32, row-major [M, N]) = sum_k A[m][k] * W[n][k]  (A int8 [M, K], W int8 [N, K], both row-major); times each algorithm over `iters` calls
// on the default stream.  Throws std::runtime_error.
LtResult lt_bench_int8(int M, int N, int K, const int8_t* A, const int8_t* W, int32_t* out, int iters, int max_algos);

}  // namespace magi2
