// src/magi2/main.cpp - strata-magi2, milestone J1: look at the MAGI-2 checkpoint and move one layer to a GPU.
//
//   strata-magi2 inspect  <index.json | shard...>
//   strata-magi2 checksum <index.json | shard...> --layer N|global [--gpu K] [--host-only] [--pinned MiB] [--max-free-fraction F]
//
// `checksum` prints one CRC-32 (zlib polynomial) per tensor of the layer, taken from the mapped file and, unless --host-only,
// from the bytes read back from the GPU after the upload.  tools/magi2_ref/check_checksums.py computes the same CRC-32 with
// Python's zlib, from the files alone.  J2 adds test-ops, test-mlp, test-moe, bench-gemm, bench-moe, J3 adds test-attn, bench-attn (ops_test.cu, attention.cu), J4 test-forward, J5 test-sampler and test-ring (host only: sampler.cpp, stream.cpp), test-step, bench-step (ops_test.cu), J6 generate (ops_test.cu).  Exit status: 0 all good, 1 a checksum differs, 2 usage or I/O error.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu.hpp"
#include "ops_cli.hpp"
#include "sampler.hpp"
#include "stream.hpp"
#include "weights.hpp"

using namespace magi2;

namespace {

uint32_t crc32_update(uint32_t crc, const uint8_t* p, size_t n) {
    static const auto table = [] {
        std::vector<uint32_t> t(256);
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

std::string shape_str(const std::vector<int64_t>& s) {
    std::string o = "[";
    for (size_t i = 0; i < s.size(); ++i) o += (i ? "," : "") + std::to_string(s[i]);
    return o + "]";
}

double gib(uint64_t b) { return double(b) / double(1ull << 30); }
const char* layer_name(int l, char* buf, size_t n) {
    if (l == kNoLayer) std::snprintf(buf, n, "global");
    else std::snprintf(buf, n, "%d", l);
    return buf;
}

int cmd_inspect(const std::vector<std::string>& args) {
    Model m(args);
    uint64_t total = 0;
    struct Agg { uint64_t n = 0, bytes = 0; std::set<std::string> dtypes; };
    std::map<std::string, Agg> by_dtype, by_kind;
    std::map<std::string, uint64_t> quant;
    for (auto& t : m.tensors) {
        total += t.info.nbytes;
        auto& d = by_dtype[dtype_name(t.info.dtype)];
        d.n++; d.bytes += t.info.nbytes;
        auto& k = by_kind[t.kind];
        k.n++; k.bytes += t.info.nbytes; k.dtypes.insert(dtype_name(t.info.dtype));
        if (t.has_quant)
            quant["format=" + t.quant.format + " convrot=" + (t.quant.convrot ? "true" : "false") + " groupsize=" +
                  std::to_string(t.quant.groupsize)]++;
    }
    std::printf("files: %zu\n", m.shards.size());
    for (auto& s : m.shards) std::printf("  %s  %llu bytes, header %llu bytes, %zu tensors\n", s.path.c_str(),
                                         (unsigned long long)s.file_size, (unsigned long long)s.header_len, s.tensors.size());
    std::printf("tensors: %zu\n", m.tensors.size());
    std::printf("tensor bytes: %llu (%.2f GiB)", (unsigned long long)total, gib(total));
    if (m.index_total_size >= 0) std::printf("   index total_size: %lld", (long long)m.index_total_size);
    std::printf("\n");
    for (auto& n : m.notes) std::printf("note: %s\n", n.c_str());
    std::printf("dtypes:\n");
    for (auto& [k, v] : by_dtype) std::printf("  %-8s %6llu tensors %16llu bytes\n", k.c_str(), (unsigned long long)v.n, (unsigned long long)v.bytes);
    std::printf("metadata:\n");
    for (auto& [k, v] : m.metadata) std::printf("  %s = %s\n", k.c_str(), v.c_str());
    std::printf("quantization (decoded comfy_quant, per quantized weight):\n");
    for (auto& [k, v] : quant) std::printf("  %-60s %llu\n", k.c_str(), (unsigned long long)v);
    std::printf("layers: %zu (%s)\n", m.layers.size() - (m.layers.count(kNoLayer) ? 1 : 0), m.layers.count(kNoLayer) ? "plus global" : "no global group");
    std::printf("  layer  tensors            bytes\n");
    for (auto& [l, v] : m.layers) {
        char b[16];
        std::printf("  %5s %8zu %16llu\n", layer_name(l, b, sizeof b), v.size(), (unsigned long long)m.layer_bytes(l));
    }
    std::printf("kinds (layer prefix and modality/expert numbers removed):\n");
    for (auto& [k, v] : by_kind) {
        std::string dt;
        for (auto& d : v.dtypes) dt += (dt.empty() ? "" : ",") + d;
        std::printf("  %-52s %-8s %5llu %16llu\n", k.c_str(), dt.c_str(), (unsigned long long)v.n, (unsigned long long)v.bytes);
    }
    return 0;
}

int cmd_checksum(std::vector<std::string> args) {
    int layer = -2, gpu_id = 0;
    bool host_only = false;
    size_t pinned_mib = 0;
    double max_frac = 0.5;
    std::vector<std::string> files;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto val = [&]() -> const std::string& {
            if (i + 1 >= args.size()) throw std::runtime_error(a + " needs a value");
            return args[++i];
        };
        if (a == "--layer") {
            const std::string& v = val();
            if (v == "global") layer = kNoLayer;
            else if (v.empty() || v.size() > 6 || v.find_first_not_of("0123456789") != std::string::npos) throw std::runtime_error("--layer wants a number or 'global'");
            else layer = std::atoi(v.c_str());
        }
        else if (a == "--gpu") gpu_id = std::atoi(val().c_str());
        else if (a == "--pinned") pinned_mib = size_t(std::atoi(val().c_str()));
        else if (a == "--max-free-fraction") max_frac = std::atof(val().c_str());
        else if (a == "--host-only") host_only = true;
        else if (a.rfind("--", 0) == 0) throw std::runtime_error("unknown option " + a);
        else files.push_back(a);
    }
    if (layer == -2) throw std::runtime_error("--layer is required");
    Model m(files);
    auto it = m.layers.find(layer);
    if (it == m.layers.end()) throw std::runtime_error("no such layer");
    const std::vector<int>& ids = it->second;
    char lb[16];
    std::printf("layer %s: %zu tensors, %llu bytes\n", layer_name(layer, lb, sizeof lb), ids.size(), (unsigned long long)m.layer_bytes(layer));

    std::vector<uint32_t> host(ids.size());
    for (size_t k = 0; k < ids.size(); ++k) {
        const Tensor& t = m.tensors[size_t(ids[k])];
        host[k] = crc32_update(0, t.data, size_t(t.info.nbytes));
    }

    std::vector<uint32_t> dev(ids.size(), 0);
    bool gpu_done = false;
    if (!host_only) {
        const size_t need = GpuLayer::padded_bytes(m, layer);
        if (gpu::device_count() <= gpu_id || gpu_id < 0) {
            std::printf("GPU: skipped, no device %d (%d visible)\n", gpu_id, gpu::device_count());
        } else {
            gpu::MemInfo mi = gpu::mem_info(gpu_id);
            std::printf("GPU %d: %.0f MiB free of %.0f MiB, layer needs %.0f MiB (limit %.0f%% of free)\n", gpu_id,
                        double(mi.free) / (1 << 20), double(mi.total) / (1 << 20), double(need) / (1 << 20), max_frac * 100);
            if (double(need) > double(mi.free) * max_frac) {
                std::printf("GPU: skipped, the layer is more than %.0f%% of the free memory\n", max_frac * 100);
            } else {
                auto g = GpuLayer::upload(m, layer, gpu_id, pinned_mib << 20);
                std::vector<uint8_t> buf(size_t(64) << 20);
                for (size_t k = 0; k < ids.size(); ++k) {
                    const uint64_t nb = m.tensors[size_t(ids[k])].info.nbytes;
                    uint32_t c = 0;
                    for (uint64_t off = 0; off < nb;) {
                        size_t n = size_t(std::min<uint64_t>(buf.size(), nb - off));
                        g->download(int(k), size_t(off), buf.data(), n);
                        c = crc32_update(c, buf.data(), n);
                        off += n;
                    }
                    dev[k] = c;
                }
                gpu_done = true;
                std::printf("GPU: uploaded %.1f MiB%s and read it back\n", double(g->bytes) / (1 << 20), pinned_mib ? " through pinned staging" : "");
            }
        }
    }

    int bad = 0;
    for (size_t k = 0; k < ids.size(); ++k) {
        const Tensor& t = m.tensors[size_t(ids[k])];
        std::printf("T %s %s %s %llu host=%08x", t.info.name.c_str(), dtype_name(t.info.dtype), shape_str(t.info.shape).c_str(),
                    (unsigned long long)t.info.nbytes, host[k]);
        if (gpu_done) {
            bool ok = host[k] == dev[k];
            bad += !ok;
            std::printf(" gpu=%08x %s", dev[k], ok ? "OK" : "MISMATCH");
        }
        std::printf("\n");
    }
    if (gpu_done) std::printf("host vs GPU: %s (%zu tensors, %d mismatches)\n", bad ? "MISMATCH" : "all match", ids.size(), bad);
    else std::printf("host vs GPU: not compared\n");
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> a(argv + 1, argv + argc);
    try {
        if (!a.empty() && a[0] == "inspect" && a.size() >= 2) return cmd_inspect({a.begin() + 1, a.end()});
        if (!a.empty() && a[0] == "checksum" && a.size() >= 2) return cmd_checksum({a.begin() + 1, a.end()});
        if (!a.empty() && a[0] == "test-ring") return run_ring_test({a.begin() + 1, a.end()});   // host only: no CUDA call
        if (!a.empty() && a[0] == "test-sampler") return run_sampler_test({a.begin() + 1, a.end()});   // host only: no CUDA call
        if (!a.empty() && is_ops_command(a[0])) return run_ops_command(a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-magi2: %s\n", e.what());
        return 2;
    }
    std::fprintf(stderr,
                 "usage: strata-magi2 inspect <index.json | shard...>\n"
                 "       strata-magi2 checksum <index.json | shard...> --layer N|global [--gpu K] [--host-only] [--pinned MiB]\n"
                 "                                                     [--max-free-fraction F]\n");
    return 2;
}
