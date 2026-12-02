// src/magi2/ops_cli.hpp - the J2 subcommands (ops_test.cu): test-ops, test-mlp, test-moe, bench-gemm, bench-moe, and the J3 test-attn, bench-attn.
#pragma once

#include <string>
#include <vector>

namespace magi2 {

bool is_ops_command(const std::string& c);
int run_ops_command(const std::vector<std::string>& args);   // args[0] = the command; throws std::runtime_error on bad usage or CUDA errors

}  // namespace magi2
