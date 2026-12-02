// src/magi2/ops_test.cu - strata-magi2 J2 subcommands: parity tests against the PyTorch goldens (tools/magi2_ref) and micro-benchmarks.
//
//   strata-magi2 test-ops   <goldens/ops.safetensors>                       [--gpu K] [--budget-mib M]
//   strata-magi2 test-mlp   <index.json> <goldens dir> --layer 0|1|38|39     [--policy port|sandai|both] [--gpu K] [--budget-mib M]
//   strata-magi2 test-moe   <index.json> <goldens dir> --layer 2..37         [--policy ...] [--heads-per-pass P | --full-bank 1] [--gpu K] [--budget-mib M]
//   strata-magi2 bench-gemm [--rows M] [--iters I] [--gpu K] [--budget-mib M]
//   strata-magi2 bench-moe  [--tokens N] [--iters I] [--gpu K] [--budget-mib M]
//   strata-magi2 test-attn  <index.json> <goldens dir> [--case tiny|long|both] [--layers 0,2,39] [--policy port|sandai|both] [--bn 32|64]
//                           [--gpu K | --gpus 0,1] [--budget-mib M]
//   strata-magi2 bench-attn [--tokens N] [--iters I] [--bn 32|64] [--flash-only 1] [--check 1] [--gpu K] [--budget-mib M]   (N = 60000 needs --budget-mib 1700)
//   strata-magi2 test-forward <index.json> <goldens dir> [--layers a..b] [--gpu K | --gpus 0,1] [--budget-mib M]   (J4: default 0..39, budget 4096)
//
// Every command allocates through magi2::k::Dev, which refuses to go past --budget-mib (default 900): the GPUs are shared.
// test-mlp / test-moe read, next to the J0 goldens, `j2_<policy>.safetensors` (tools/magi2_ref/make_goldens_j2.py): the input of the MLP
// branch (`layerN_mlp_h`, after pre_norm) and some intermediate taps.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels.cuh"
#include "lt_bench.hpp"
#include "ops_cli.hpp"
#include "weights.hpp"

namespace magi2 {
namespace {

using k::bf16;
using k::Dev;
using k::Flavor;

// ======================================================================================================================================
// goldens
// ======================================================================================================================================
struct Gold {
    Model m;
    explicit Gold(const std::string& path) : m(std::vector<std::string>{path}) {}
    bool has(const std::string& n) const { return m.find(n) >= 0; }
    const Tensor& t(const std::string& n) const {
        int i = m.find(n);
        if (i < 0) throw std::runtime_error("golden tensor missing: " + n);
        return m.tensors[size_t(i)];
    }
    static size_t numel(const Tensor& x) {
        size_t n = 1;
        for (int64_t d : x.info.shape) n *= size_t(d);
        return n;
    }
    std::vector<int64_t> shape(const std::string& n) const { return t(n).info.shape; }
    std::vector<float> f32(const std::string& n) const {
        const Tensor& x = t(n);
        const size_t cnt = numel(x);
        std::vector<float> o(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            switch (x.info.dtype) {
                case DType::F32: { float v; std::memcpy(&v, x.data + 4 * i, 4); o[i] = v; break; }
                case DType::BF16: { uint16_t b; std::memcpy(&b, x.data + 2 * i, 2); uint32_t u = uint32_t(b) << 16; float v; std::memcpy(&v, &u, 4); o[i] = v; break; }
                case DType::I8: o[i] = float(int8_t(x.data[i])); break;
                case DType::I32: { int32_t v; std::memcpy(&v, x.data + 4 * i, 4); o[i] = float(v); break; }
                case DType::I64: { int64_t v; std::memcpy(&v, x.data + 8 * i, 8); o[i] = float(v); break; }
                default: throw std::runtime_error(n + ": unsupported golden dtype " + dtype_name(x.info.dtype));
            }
        }
        return o;
    }
    std::vector<int64_t> i64(const std::string& n) const {
        const Tensor& x = t(n);
        std::vector<int64_t> o(numel(x));
        for (size_t i = 0; i < o.size(); ++i) {
            if (x.info.dtype == DType::I64) std::memcpy(&o[i], x.data + 8 * i, 8);
            else if (x.info.dtype == DType::I32) { int32_t v; std::memcpy(&v, x.data + 4 * i, 4); o[i] = v; }
            else throw std::runtime_error(n + ": not an integer tensor");
        }
        return o;
    }
    std::vector<int8_t> i8(const std::string& n) const {
        const Tensor& x = t(n);
        if (x.info.dtype != DType::I8) throw std::runtime_error(n + ": not int8");
        return std::vector<int8_t>(reinterpret_cast<const int8_t*>(x.data), reinterpret_cast<const int8_t*>(x.data) + numel(x));
    }
};

// ======================================================================================================================================
// helpers
// ======================================================================================================================================
uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
float bf2f(uint16_t b) { uint32_t u = uint32_t(b) << 16; float v; std::memcpy(&v, &u, 4); return v; }

std::vector<uint16_t> to_bf16_bits(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = f2bf(v[i]);
    return o;
}
Dev<bf16> dev_bf16(const std::vector<float>& v) {
    Dev<bf16> d(v.size());
    d.up(to_bf16_bits(v).data(), v.size());
    return d;
}
template <typename T> Dev<T> dev_from(const std::vector<T>& v) {
    Dev<T> d(v.size());
    d.up(v.data(), v.size());
    return d;
}
std::vector<float> host_bf16(const Dev<bf16>& d, size_t n) {
    std::vector<uint16_t> b(n);
    d.down(b.data(), n);
    std::vector<float> o(n);
    for (size_t i = 0; i < n; ++i) o[i] = bf2f(b[i]);
    return o;
}
std::vector<float> host_f32(const Dev<float>& d, size_t n) {
    std::vector<float> o(n);
    d.down(o.data(), n);
    return o;
}

struct Err { double max_abs = 0, rel_l2 = 0, ref_max = 0; };
Err cmp(const std::vector<float>& a, const std::vector<float>& r) {
    if (a.size() != r.size()) throw std::runtime_error("compare: sizes " + std::to_string(a.size()) + " vs " + std::to_string(r.size()));
    double d2 = 0, r2 = 0;
    Err e;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(r[i]);
        d2 += d * d;
        r2 += double(r[i]) * double(r[i]);
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        e.ref_max = std::max(e.ref_max, std::fabs(double(r[i])));
    }
    e.rel_l2 = r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
    return e;
}
void show(const std::string& name, const Err& e) {
    std::printf("  %-44s max_abs=%-10.4g rel_l2=%-10.3e (max|ref|=%.4g)\n", name.c_str(), e.max_abs, e.rel_l2, e.ref_max);
}
template <typename T> size_t count_diff(const std::vector<T>& a, const std::vector<T>& b, double* max_diff = nullptr) {
    size_t n = 0;
    double md = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) { ++n; md = std::max(md, std::fabs(double(a[i]) - double(b[i]))); }
    if (max_diff) *max_diff = md;
    return n;
}

struct Opts {
    std::vector<std::string> pos;
    std::map<std::string, std::string> kv;
    std::string get(const std::string& k, const std::string& d) const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
    int geti(const std::string& k, int d) const { auto it = kv.find(k); return it == kv.end() ? d : std::atoi(it->second.c_str()); }
};
Opts parse(const std::vector<std::string>& a) {
    Opts o;
    for (size_t i = 1; i < a.size(); ++i) {
        if (a[i].rfind("--", 0) == 0) {
            if (i + 1 >= a.size()) throw std::runtime_error(a[i] + " needs a value");
            const std::string key = a[i];
            o.kv[key] = a[++i];
        } else o.pos.push_back(a[i]);
    }
    return o;
}

void setup_device(const Opts& o, int gpu = -1) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) throw std::runtime_error("no CUDA device");
    const int dev = gpu >= 0 ? gpu : o.geti("--gpu", 0);
    if (dev < 0 || dev >= n) throw std::runtime_error("no such --gpu");
    k::ck(cudaSetDevice(dev), "cudaSetDevice");
    k::budget_limit() = size_t(o.geti("--budget-mib", 900)) << 20;
    size_t fr = 0, tot = 0;
    k::ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, dev);
    std::printf("GPU %d (%s): %.0f MiB free of %.0f MiB, budget %.0f MiB\n", dev, p.name, double(fr) / (1 << 20), double(tot) / (1 << 20),
                double(k::budget_limit()) / (1 << 20));
    if (k::budget_limit() > fr) throw std::runtime_error("budget larger than the free memory");
}

// a device linear: W int8 [N, K], scale fp32 [N]
struct DLin {
    Dev<int8_t> w;
    Dev<float> s;
    int N = 0, K = 0;
};
DLin load_lin(const Model& m, const std::string& prefix) {
    int iw = m.find(prefix + ".weight"), is = m.find(prefix + ".weight_scale");
    if (iw < 0 || is < 0) throw std::runtime_error("missing tensor " + prefix + ".weight / .weight_scale");
    const Tensor& w = m.tensors[size_t(iw)];
    const Tensor& s = m.tensors[size_t(is)];
    if (w.info.dtype != DType::I8 || w.info.shape.size() != 2 || s.info.dtype != DType::F32 || size_t(s.info.nbytes) != size_t(w.info.shape[0]) * 4)
        throw std::runtime_error(prefix + ": not an int8 [N,K] weight with a [N,1] fp32 scale");
    DLin l;
    l.N = int(w.info.shape[0]);
    l.K = int(w.info.shape[1]);
    l.w.alloc(size_t(l.N) * l.K);
    l.w.up(w.data, size_t(l.N) * l.K);
    l.s.alloc(size_t(l.N));
    l.s.up(s.data, size_t(l.N));
    return l;
}
Dev<float> load_f32(const Model& m, const std::string& name) {
    int i = m.find(name);
    if (i < 0) throw std::runtime_error("missing tensor " + name);
    const Tensor& t = m.tensors[size_t(i)];
    if (t.info.dtype != DType::F32) throw std::runtime_error(name + ": not fp32");
    Dev<float> d(size_t(t.info.nbytes) / 4);
    d.up(t.data, size_t(t.info.nbytes) / 4);
    return d;
}

struct Seg { int mod, row0, n; };
std::vector<Seg> segments(const std::vector<int64_t>& modality) {
    std::vector<Seg> s;
    for (size_t i = 0; i < modality.size(); ++i) {
        if (!s.empty() && s.back().mod == modality[i]) s.back().n++;
        else s.push_back({int(modality[i]), int(i), 1});
    }
    return s;
}

// y = linear(x) with the port's arithmetic: rotate + quantize in bf16 per row, int8 GEMM, bf16 output
struct DenseScratch {
    Dev<int8_t> aq;
    Dev<float> as;
    void need(size_t rows, size_t K) {
        if (aq.size() < rows * K) aq.alloc(rows * K);
        if (as.size() < rows) as.alloc(rows);
    }
};
void dense_raw(DenseScratch& sc, const int8_t* w, const float* s, int N, int K, const bf16* x, int rows, bf16* y) {
    sc.need(size_t(rows), size_t(K));
    k::rot_quant(x, sc.aq, sc.as, nullptr, rows, K, Flavor::Port, 1, nullptr);
    k::DenseGemm g;
    g.A = sc.aq; g.sx = sc.as; g.planes = 1; g.W = w; g.sw = s; g.M = rows; g.N = N; g.K = K; g.out = y; g.out_f32 = false;
    k::gemm_s8(g, nullptr);
}
void dense(DenseScratch& sc, const DLin& l, const bf16* x, int rows, bf16* y) { dense_raw(sc, l.w, l.s, l.N, l.K, x, rows, y); }
// one linear per modality (3) or a single one; x [rows, K] -> y [rows, N]
void dense_seg(DenseScratch& sc, const std::vector<const DLin*>& lins, const std::vector<Seg>& segs, const bf16* x, bf16* y) {
    for (const Seg& s : segs) {
        const DLin& l = *lins[lins.size() == 1 ? 0 : size_t(s.mod)];
        dense(sc, l, x + size_t(s.row0) * l.K, s.n, y + size_t(s.row0) * l.N);
    }
}

// bf16r(y / sb) with the IEEE division (the reference's x / scale.to(bf16)) against bf16r(y * (1 / sb)) (the fast quantizer): y and sb bf16 values, every
// mantissa pair, a spread of exponent pairs (the result only depends on the exponent difference), both signs.
__global__ void div_equiv_kernel(unsigned long long* bad) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;   // [sign 1][d 5][es 3][my 7][ms 7]
    if (idx >= (1u << 23)) return;
    const unsigned ms = idx & 127, my = (idx >> 7) & 127, ies = (idx >> 14) & 7, d = (idx >> 17) & 31, neg = idx >> 22;
    const int kEs[8] = {2, 20, 70, 100, 127, 140, 200, 250};
    const int es = kEs[ies], ey = es + int(d) - 14;   // y / sb spans 2^-14 .. 2^17
    if (ey < 1 || ey > 254) return;
    const float sb = __uint_as_float(uint32_t(es) << 23 | ms << 16), y = __uint_as_float(neg << 31 | uint32_t(ey) << 23 | my << 16);
    const float a = __bfloat162float(__float2bfloat16_rn(y / sb)), b = __bfloat162float(__float2bfloat16_rn(y * __frcp_rn(sb)));
    if (a != b) atomicAdd(bad, 1ull);
}

void fill_random_i8(Dev<int8_t>& d, uint32_t seed);   // below, with the benchmarks

// ======================================================================================================================================
// test-ops
// ======================================================================================================================================
int cmd_test_ops(const Opts& o) {
    if (o.pos.size() != 1) throw std::runtime_error("usage: test-ops <ops.safetensors>");
    Gold g(o.pos[0]);
    setup_device(o);
    int bad = 0;

    std::printf("[hadamard] rot_quant (Port flavor) on the rows of the identity = H itself, vs hadamard.H{g}\n");
    for (int n : {4, 16, 64, 256}) {
        std::vector<float> id(size_t(n) * n, 0.f);
        for (int i = 0; i < n; ++i) id[size_t(i) * n + i] = 1.f;
        Dev<bf16> x = dev_bf16(id), xr(id.size());
        Dev<int8_t> q(id.size());
        Dev<float> s(size_t(n) + 0);
        k::rot_quant(x.get(), q, s, xr, n, n, Flavor::Port, 1, nullptr);
        k::ck(cudaDeviceSynchronize(), "sync");
        Err e = cmp(host_bf16(xr, id.size()), g.f32("hadamard.H" + std::to_string(n)));
        show("H" + std::to_string(n) + " (group " + std::to_string(k::group_size_for(n)) + ")", e);
        if (e.max_abs > 0) ++bad;
    }

    std::printf("[rot_quant fast path] bit-exact against the reference kernel on random rows (every flavor, K = 256 .. 11776, odd row counts)\n");
    {
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.f, 1.f);
        struct Case { int K, rows; };
        const Case cases[] = {{256, 1031}, {512, 777}, {1280, 1027}, {3072, 1013}, {4096, 301}, {8192, 257}, {11776, 131}};
        size_t bad_total = 0;
        for (const Case& c : cases) {
            std::vector<float> xf(size_t(c.rows) * c.K);
            for (auto& v : xf) { v = nd(rng); if (rng() % 97 == 0) v *= 30.f; }
            Dev<float> x32 = dev_from(xf);
            Dev<bf16> x16 = dev_bf16(xf);
            const char* names[4] = {"bf16 in, Port", "fp32 in, Port", "fp32 in, Fp32 1 plane", "fp32 in, Fp32 2 planes"};
            std::string line;
            for (int mode = 0; mode < 4; ++mode) {
                const int planes = mode == 3 ? 2 : 1;
                const Flavor fl = mode <= 1 ? Flavor::Port : Flavor::Fp32;
                const size_t nq = size_t(c.rows) * c.K * planes, nx = size_t(c.rows) * c.K;
                Dev<int8_t> qa(nq), qb(nq);
                Dev<float> sa(size_t(c.rows)), sb(size_t(c.rows));
                Dev<bf16> xa(nx), xb(nx);
                if (mode == 0) { k::rot_quant(x16.get(), qa, sa, xa, c.rows, c.K, fl, planes, nullptr); k::rot_quant_ref(x16.get(), qb, sb, xb, c.rows, c.K, fl, planes, nullptr); }
                else { k::rot_quant(x32.get(), qa, sa, xa, c.rows, c.K, fl, planes, nullptr); k::rot_quant_ref(x32.get(), qb, sb, xb, c.rows, c.K, fl, planes, nullptr); }
                k::ck(cudaDeviceSynchronize(), "sync");
                std::vector<int8_t> ha(nq), hb(nq);
                std::vector<float> fa(size_t(c.rows)), fb(size_t(c.rows));
                std::vector<uint16_t> ba(nx), bb(nx);
                qa.down(ha.data(), nq); qb.down(hb.data(), nq);
                sa.down(fa.data(), fa.size()); sb.down(fb.data(), fb.size());
                xa.down(ba.data(), nx); xb.down(bb.data(), nx);
                const size_t d = count_diff(ha, hb) + count_diff(fa, fb) + count_diff(ba, bb);
                bad_total += d;
                line += std::string(d ? " DIFF(" : " ok(") + names[mode] + ")";
            }
            std::printf("  K=%-5d rows=%-5d%s\n", c.K, c.rows, line.c_str());
        }
        std::printf("  %zu differing values%s\n", bad_total, bad_total ? "  <-- must be 0" : "  exact");
        bad += bad_total != 0;
    }

    std::printf("[dense gemm] every tile configuration of the new kernel against the first-version kernel, bit for bit (bf16 and fp32 output, one and two planes)\n");
    {
        struct Case { int M, N, K, planes; };
        const Case cases[] = {{777, 3072, 3072, 1}, {1000, 512, 192, 1}, {301, 1280, 256, 2}, {129, 256, 1280, 2}, {2051, 768, 8192, 1}, {64, 384, 320, 1}};
        size_t bad_total = 0;
        for (const Case& c : cases) {
            Dev<int8_t> A(size_t(c.M) * c.K * c.planes), W(size_t(c.N) * c.K);
            Dev<float> sx(size_t(c.M)), sw(size_t(c.N));
            std::mt19937 rng(uint32_t(c.M * 7 + c.N));
            std::vector<float> sxh(size_t(c.M)), swh(size_t(c.N));
            for (auto& v : sxh) v = 1e-3f * float(1 + rng() % 64);
            for (auto& v : swh) v = 1e-3f * float(1 + rng() % 64);
            fill_random_i8(A, uint32_t(c.M)); fill_random_i8(W, uint32_t(c.N));
            sx.up(sxh.data(), sxh.size()); sw.up(swh.data(), swh.size());
            Dev<bf16> ob(size_t(c.M) * c.N);
            Dev<float> of(size_t(c.M) * c.N);
            auto run = [&](const char* cfg, std::vector<uint16_t>& hb, std::vector<float>& hf) {
                if (cfg) setenv("MAGI2_DENSE", cfg, 1); else unsetenv("MAGI2_DENSE");
                k::DenseGemm d;
                d.A = A; d.sx = sx; d.planes = c.planes; d.W = W; d.sw = sw; d.M = c.M; d.N = c.N; d.K = c.K;
                d.out = ob; d.out_f32 = false;
                k::gemm_s8(d, nullptr);
                d.out = of; d.out_f32 = true;
                k::gemm_s8(d, nullptr);
                k::ck(cudaDeviceSynchronize(), "sync");
                hb.resize(size_t(c.M) * c.N); hf.resize(size_t(c.M) * c.N);
                ob.down(hb.data(), hb.size()); of.down(hf.data(), hf.size());
            };
            std::vector<uint16_t> rb, tb;
            std::vector<float> rf, tf;
            run("-1", rb, rf);   // the first-version kernel
            std::string line;
            for (const char* cfg : {static_cast<const char*>(nullptr), "0", "1", "2", "3"}) {
                run(cfg, tb, tf);
                const size_t d = count_diff(rb, tb) + count_diff(rf, tf);
                bad_total += d;
                line += std::string(d ? " DIFF(" : " ok(") + (cfg ? cfg : "default") + ")";
            }
            unsetenv("MAGI2_DENSE");
            std::printf("  M=%-5d N=%-5d K=%-5d planes=%d:%s\n", c.M, c.N, c.K, c.planes, line.c_str());
        }
        std::printf("  %zu differing values%s\n", bad_total, bad_total ? "  <-- must be 0" : "  exact");
        bad += bad_total != 0;
    }

    std::printf("[quantizer division] bf16r(y / sb) == bf16r(y * (1 / sb)) for every bf16 mantissa pair\n");
    {
        Dev<unsigned long long> bad_d(1);
        bad_d.zero();
        div_equiv_kernel<<<(1u << 23) / 256, 256>>>(bad_d.get());
        k::ck(cudaDeviceSynchronize(), "div_equiv");
        unsigned long long nb = 0;
        bad_d.down(&nb, 1);
        std::printf("  %llu of %u cases differ%s\n", nb, 1u << 23, nb ? "  <-- must be 0" : "  exact");
        bad += nb != 0;
    }

    std::printf("[convrot_dense] layer 2 attention.linear_proj [3072,3072], x [5,3072] bf16\n");
    {
        const int M = 5, K = 3072, N = 3072;
        Dev<bf16> x = dev_bf16(g.f32("convrot_dense.x_bf16")), xr(size_t(M) * K);
        Dev<int8_t> W = dev_from(g.i8("convrot_dense.q")), aq(size_t(M) * K);
        Dev<float> sw = dev_from(g.f32("convrot_dense.scale")), sx(M);
        k::rot_quant(x.get(), aq, sx, xr, M, K, Flavor::Port, 1, nullptr);
        k::ck(cudaDeviceSynchronize(), "sync");
        std::vector<uint16_t> rb(size_t(M) * K), rr = to_bf16_bits(g.f32("convrot_dense.x_rot_bf16"));
        xr.down(rb.data(), rb.size());
        std::printf("  x_rot bf16: %zu of %zu elements differ from the reference\n", count_diff(rb, rr), rb.size());
        std::vector<int8_t> qh(size_t(M) * K);
        aq.down(qh.data(), qh.size());
        double md = 0;
        size_t nd = count_diff(qh, g.i8("convrot_dense.x_q"), &md);
        std::printf("  x_q int8:   %zu of %zu differ (max |diff| %.0f)\n", nd, qh.size(), md);
        show("x_scale", cmp(host_f32(sx, M), g.f32("convrot_dense.x_scale")));

        // the GEMM alone, exact: the golden's own x_q against the golden's weights, unit scales -> the int32 accumulators
        Dev<int8_t> aq_g = dev_from(g.i8("convrot_dense.x_q"));
        Dev<float> ones_m = dev_from(std::vector<float>(M, 1.f)), ones_n = dev_from(std::vector<float>(N, 1.f)), acc(size_t(M) * N);
        k::DenseGemm d;
        d.A = aq_g; d.sx = ones_m; d.W = W; d.sw = ones_n; d.M = M; d.N = N; d.K = K; d.out = acc; d.out_f32 = true;
        k::gemm_s8(d, nullptr);
        k::ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> accf = host_f32(acc, size_t(M) * N), ref = g.f32("convrot_dense.acc_int32");
        double mdiff = 0;
        size_t nacc = count_diff(accf, ref, &mdiff);
        std::printf("  int32 accumulators: %zu of %zu differ (max |diff| %.0f)%s\n", nacc, accf.size(), mdiff, nacc ? "  <-- must be 0" : "  exact");
        bad += nacc != 0;

        // golden quantization + scales through my GEMM, then my whole path
        Dev<float> sx_g = dev_from(g.f32("convrot_dense.x_scale")), y32(size_t(M) * N);
        d.sx = sx_g; d.sw = sw; d.out = y32;
        k::gemm_s8(d, nullptr);
        Dev<bf16> yb(size_t(M) * N);
        d.A = aq; d.sx = sx; d.out = yb; d.out_f32 = false;
        k::gemm_s8(d, nullptr);
        k::ck(cudaDeviceSynchronize(), "sync");
        show("gemm(golden x_q) fp32 vs y_w8a8", cmp(host_f32(y32, size_t(M) * N), g.f32("convrot_dense.y_w8a8")));
        std::vector<float> yh = host_bf16(yb, size_t(M) * N);
        show("full path (bf16 out) vs y_w8a8 [port]", cmp(yh, g.f32("convrot_dense.y_w8a8")));
        show("full path vs y_bf16 [sandai-like]", cmp(yh, g.f32("convrot_dense.y_bf16")));
        show("full path vs y_exact", cmp(yh, g.f32("convrot_dense.y_exact")));
    }

    for (const char* nm : {"expert_gate", "expert_down"}) {
        const std::string p = nm;
        const std::vector<int64_t> ws = g.shape(p + ".q"), xs = g.shape(p + ".x");
        const int N = int(ws[0]), K = int(ws[1]), M = int(xs[0]);
        std::printf("[%s] real expert 785: W [%d,%d], x [%d,%d] fp32\n", nm, N, K, M, K);
        Dev<float> x = dev_from(g.f32(p + ".x")), sw = dev_from(g.f32(p + ".scale")), out(size_t(M) * N), sx(size_t(M) * 2);
        Dev<int8_t> W = dev_from(g.i8(p + ".q")), aq(size_t(M) * K * 2);
        for (int planes : {1, 2}) {
            k::rot_quant(x.get(), aq, sx, nullptr, M, K, Flavor::Fp32, planes, nullptr);
            k::DenseGemm d;
            d.A = aq; d.sx = sx; d.planes = planes; d.W = W; d.sw = sw; d.M = M; d.N = N; d.K = K; d.out = out; d.out_f32 = true;
            k::gemm_s8(d, nullptr);
            k::ck(cudaDeviceSynchronize(), "sync");
            std::vector<float> y = host_f32(out, size_t(M) * N);
            const std::string tag = planes == 1 ? "W8A8 (fp32 rot, 1 plane)" : "W8A8x2 (2 planes)";
            show(tag + " vs y_w8a8", cmp(y, g.f32(p + ".y_w8a8")));
            show(tag + " vs y_w8a16 [port]", cmp(y, g.f32(p + ".y_w8a16")));
            show(tag + " vs y_exact", cmp(y, g.f32(p + ".y_exact")));
        }
    }

    std::printf("[swiglu7] fp32 kernel vs swiglu7.y\n");
    {
        const std::vector<int64_t> xs = g.shape("swiglu7.x");
        Dev<float> x = dev_from(g.f32("swiglu7.x")), y(size_t(xs[0]) * xs[1] / 2);
        k::swiglu7(x.get(), y.get(), int(xs[0]), int(xs[1] / 2), int(xs[1]), 0, int(xs[1] / 2), nullptr);
        k::ck(cudaDeviceSynchronize(), "sync");
        Err e = cmp(host_f32(y, size_t(xs[0]) * xs[1] / 2), g.f32("swiglu7.y"));
        show("swiglu7", e);
        if (e.rel_l2 > 1e-5) ++bad;
    }
    std::printf("%s\n", bad ? "test-ops: SOMETHING DIFFERS (see above)" : "test-ops: exact checks passed");
    return bad ? 1 : 0;
}

// ======================================================================================================================================
// test-mlp: the dense MLP of layer L (0, 1, 38, 39): per-modality up_gate_proj -> swiglu7 -> down_proj
// ======================================================================================================================================
std::vector<std::string> policies(const Opts& o) {
    const std::string p = o.get("--policy", "both");
    if (p == "both") return {"port", "sandai"};
    if (p == "port" || p == "sandai") return {p};
    throw std::runtime_error("--policy: port, sandai or both");
}

// --gpus a,b: run the same test on each device in one process (one thread per device), then require bit-identical outputs. f(device or -1, captured outputs or nullptr)
using Cap = std::vector<std::vector<float>>;
template <class F> int on_gpus(const Opts& o, F f) {
    const std::string list = o.get("--gpus", "");
    if (list.empty()) return f(-1, nullptr);
    std::vector<int> devs;
    for (size_t p = 0; p < list.size();) { devs.push_back(std::atoi(list.c_str() + p)); p = list.find(',', p) == std::string::npos ? list.size() : list.find(',', p) + 1; }
    std::vector<Cap> caps(devs.size());
    std::vector<int> rcs(devs.size(), 1);
    std::vector<std::thread> th;
    for (size_t i = 0; i < devs.size(); ++i)
        th.emplace_back([&, i] {
            try { rcs[i] = f(devs[i], &caps[i]); } catch (const std::exception& e) { std::printf("gpu %d: error: %s\n", devs[i], e.what()); }
        });
    for (auto& t : th) t.join();
    int rc = 0;
    for (size_t i = 0; i < devs.size(); ++i) {
        std::printf("gpu %d: parity %s\n", devs[i], rcs[i] ? "FAILED" : "ok");
        rc |= rcs[i];
        bool same = !caps[i].empty() && caps[i].size() == caps[0].size();
        for (size_t j = 0; same && j < caps[i].size(); ++j)
            same = caps[i][j].size() == caps[0][j].size() && !std::memcmp(caps[i][j].data(), caps[0][j].data(), caps[i][j].size() * sizeof(float));
        if (i && !same) { std::printf("gpu %d vs gpu %d: outputs DIFFER\n", devs[i], devs[0]); rc = 1; }
        else if (i) std::printf("gpu %d vs gpu %d: outputs bit-identical (%zu tensors)\n", devs[i], devs[0], caps[i].size());
    }
    return rc;
}

int test_mlp_on(const Opts& o, int gpu, Cap* cap) {
    if (o.pos.size() != 2) throw std::runtime_error("usage: test-mlp <index.json> <goldens dir> --layer N");
    const int L = o.geti("--layer", 0);
    const std::string dir = o.pos[1];
    Model m({o.pos[0]});
    Gold inputs(dir + "/inputs.safetensors");
    const std::vector<Seg> segs = segments(inputs.i64("modality"));
    setup_device(o, gpu);
    const std::string pre = "block.layers." + std::to_string(L) + ".mlp.";
    std::vector<DLin> up, down;
    for (int mo = 0; mo < 3; ++mo) {
        up.push_back(load_lin(m, pre + "up_gate_proj." + std::to_string(mo)));
        down.push_back(load_lin(m, pre + "down_proj." + std::to_string(mo)));
    }
    const std::vector<const DLin*> upp = {&up[0], &up[1], &up[2]}, dnp = {&down[0], &down[1], &down[2]};
    std::printf("layer %d: up_gate_proj [%d,%d], down_proj [%d,%d] x3 modalities, %zu token segments; device now %.0f MiB\n", L, up[0].N, up[0].K, down[0].N,
                down[0].K, segs.size(), double(k::budget_used()) / (1 << 20));
    int rc = 0;
    for (const std::string& pol : policies(o)) {
        Gold j2(dir + "/j2_" + pol + ".safetensors"), fwd(dir + "/forward_" + pol + ".safetensors");
        const std::string key = "layer" + std::to_string(L);
        const std::vector<int64_t> hs = j2.shape(key + "_mlp_h");
        const int N = int(hs[0]);
        Dev<bf16> h = dev_bf16(j2.f32(key + "_mlp_h")), u(size_t(N) * up[0].N), act(size_t(N) * up[0].N / 2), y(size_t(N) * down[0].N);
        DenseScratch sc;
        dense_seg(sc, upp, segs, h, u);
        k::swiglu7(u.get(), act.get(), N, up[0].N / 2, up[0].N, 0, up[0].N / 2, nullptr);
        dense_seg(sc, dnp, segs, act, y);
        k::ck(cudaDeviceSynchronize(), "sync");
        std::printf("[policy %s] golden: forward_%s.safetensors, j2_%s.safetensors\n", pol.c_str(), pol.c_str(), pol.c_str());
        if (j2.has(key + "_mlp_up")) show("up_gate_proj out vs tap", cmp(host_bf16(u, size_t(N) * up[0].N), j2.f32(key + "_mlp_up")));
        if (j2.has(key + "_mlp_act")) show("swiglu7 out vs tap", cmp(host_bf16(act, size_t(N) * up[0].N / 2), j2.f32(key + "_mlp_act")));
        if (cap) cap->push_back(host_bf16(y, size_t(N) * down[0].N));
        Err e = cmp(host_bf16(y, size_t(N) * down[0].N), fwd.f32(key + "_mlp_out"));
        show(key + "_mlp_out", e);
        if (e.rel_l2 > 2e-2) rc = 1;
    }
    std::printf("test-mlp: %s (tolerance 2e-2 rel L2)\n", rc ? "OVER TOLERANCE" : "within tolerance");
    return rc;
}
int cmd_test_mlp(const Opts& o) { return on_gpus(o, [&](int g, Cap* c) { return test_mlp_on(o, g, c); }); }

// ======================================================================================================================================
// test-moe
// ======================================================================================================================================
// experts of heads [h_lo, h_hi) used by `idx` ([N][H][6] int32 on the host), copied to compact slabs; tables of E entries for moe_routed
struct Residency {
    std::vector<int> gids;
    Dev<int8_t> gate, up, down;
    Dev<float> gate_s, up_s, down_s;
    Dev<const int8_t*> tg, tu, td;
    Dev<const float*> tgs, tus, tds;
    k::MoeBank bank;
};
void make_resident(const Model& m, const std::string& pre, int H, int h_lo, int h_hi, const std::vector<std::vector<int32_t>>& idx_sets, bool full, Residency& r) {
    std::set<int> used;
    if (full)   // every expert of the heads (the whole 256-expert bank: ~1 MiB per expert, 3 GiB for 12 heads)
        for (int i = h_lo * k::kPerHead; i < h_hi * k::kPerHead; ++i) used.insert(i);
    for (const auto& v : idx_sets)
        for (size_t i = 0; i < v.size(); ++i) {
            const int h = int((i / k::kTopK) % size_t(H));
            if (h >= h_lo && h < h_hi) used.insert(h * k::kPerHead + v[i]);
        }
    r.gids.assign(used.begin(), used.end());
    const size_t n = r.gids.size(), wgu = size_t(k::kExpertHid) * k::kExpertIn;
    auto find = [&](const char* nm) -> const Tensor& {
        int i = m.find(pre + nm);
        if (i < 0) throw std::runtime_error(std::string("missing ") + pre + nm);
        return m.tensors[size_t(i)];
    };
    const Tensor &tg = find("gate_proj.weight"), &tu = find("up_proj.weight"), &td = find("down_proj.weight");
    const Tensor &sg = find("gate_proj.weight_scale"), &su = find("up_proj.weight_scale"), &sd = find("down_proj.weight_scale");
    r.gate.alloc(n * wgu); r.up.alloc(n * wgu); r.down.alloc(n * wgu);
    r.gate_s.alloc(n * k::kExpertHid); r.up_s.alloc(n * k::kExpertHid); r.down_s.alloc(n * k::kExpertIn);
    std::vector<const int8_t*> pg(size_t(H) * k::kPerHead, nullptr), pu = pg, pd = pg;
    std::vector<const float*> sgp(pg.size(), nullptr), sup = sgp, sdp = sgp;
    for (size_t j = 0; j < n; ++j) {
        const size_t gid = size_t(r.gids[j]);
        r.gate.up(tg.data + gid * wgu, wgu, j * wgu);
        r.up.up(tu.data + gid * wgu, wgu, j * wgu);
        r.down.up(td.data + gid * wgu, wgu, j * wgu);
        r.gate_s.up(sg.data + gid * k::kExpertHid * 4, k::kExpertHid, j * k::kExpertHid);
        r.up_s.up(su.data + gid * k::kExpertHid * 4, k::kExpertHid, j * k::kExpertHid);
        r.down_s.up(sd.data + gid * k::kExpertIn * 4, k::kExpertIn, j * k::kExpertIn);
        pg[gid] = r.gate.get() + j * wgu; pu[gid] = r.up.get() + j * wgu; pd[gid] = r.down.get() + j * wgu;
        sgp[gid] = r.gate_s.get() + j * k::kExpertHid; sup[gid] = r.up_s.get() + j * k::kExpertHid; sdp[gid] = r.down_s.get() + j * k::kExpertIn;
    }
    r.tg = dev_from(pg); r.tu = dev_from(pu); r.td = dev_from(pd);
    r.tgs = dev_from(sgp); r.tus = dev_from(sup); r.tds = dev_from(sdp);
    r.bank = {r.tg.get(), r.tgs.get(), r.tu.get(), r.tus.get(), r.td.get(), r.tds.get()};
}

int test_moe_on(const Opts& o, int gpu, Cap* cap) {
    if (o.pos.size() != 2) throw std::runtime_error("usage: test-moe <index.json> <goldens dir> --layer N");
    const bool full = o.geti("--full-bank", 0) != 0;   // upload all 256 experts of every head (needs --budget-mib ~5000) instead of the routed ones
    constexpr int H = 12, D = 3072;
    const int L = o.geti("--layer", 2), hpp = full ? H : std::max(1, o.geti("--heads-per-pass", 2));
    const std::string dir = o.pos[1], key = "layer" + std::to_string(L);
    Model m({o.pos[0]});
    Gold inputs(dir + "/inputs.safetensors");
    const std::vector<Seg> segs = segments(inputs.i64("modality"));
    setup_device(o, gpu);
    const std::string pre = "block.layers." + std::to_string(L) + ".mlp.";
    DLin split = load_lin(m, pre + "split_linear"), merge = load_lin(m, pre + "merge_linear");
    DLin sfc1 = load_lin(m, pre + "shared_expert_fc1"), sfc2 = load_lin(m, pre + "shared_expert_fc2");
    std::vector<DLin> mfc1, mfc2;
    for (int mo = 0; mo < 3; ++mo) {
        mfc1.push_back(load_lin(m, pre + "modality_specific_shared_expert_fc1." + std::to_string(mo)));
        mfc2.push_back(load_lin(m, pre + "modality_specific_shared_expert_fc2." + std::to_string(mo)));
    }
    Dev<float> rgate = load_f32(m, pre + "moe_mlp.router.weight"), rbias = load_f32(m, pre + "moe_mlp.router.bias");
    std::printf("layer %d: non-expert weights on the device, %.0f MiB; experts follow in groups of %d heads\n", L, double(k::budget_used()) / (1 << 20), hpp);
    int rc = 0;
    for (const std::string& pol : policies(o)) {
        Gold j2(dir + "/j2_" + pol + ".safetensors"), fwd(dir + "/forward_" + pol + ".safetensors");
        std::printf("[policy %s]\n", pol.c_str());
        const int N = int(j2.shape(key + "_mlp_h")[0]);
        DenseScratch sc;
        Dev<bf16> h = dev_bf16(j2.f32(key + "_mlp_h"));

        // 1. split_linear
        Dev<bf16> moe_in_mine(size_t(N) * D);
        dense_seg(sc, {&split}, segs, h, moe_in_mine);
        Dev<bf16> moe_in = dev_bf16(fwd.f32(key + "_moe_in"));   // golden, imposed from here on
        k::ck(cudaDeviceSynchronize(), "sync");
        show("split_linear out vs moe_in", cmp(host_bf16(moe_in_mine, size_t(N) * D), fwd.f32(key + "_moe_in")));

        // 2. router, on the golden input and on mine
        const size_t NR = size_t(N) * H * k::kTopK;
        Dev<int32_t> idx_g(NR), idx_m(NR);
        Dev<float> pr_g(NR), pr_m(NR), scores(size_t(N) * H * 256);
        k::route(moe_in.get(), rgate, rbias, N, H, 4.9f, idx_g, pr_g, scores, nullptr);
        k::route(moe_in_mine.get(), rgate, rbias, N, H, 4.9f, idx_m, pr_m, nullptr, nullptr);
        k::ck(cudaDeviceSynchronize(), "sync");
        std::vector<int32_t> ig(NR), im(NR), gold_idx(NR);
        std::vector<float> pg(NR), pm(NR), gold_p(NR);
        idx_g.down(ig.data(), NR); idx_m.down(im.data(), NR); pr_g.down(pg.data(), NR); pr_m.down(pm.data(), NR);
        {   // golden [H, N, 6] -> [N, H, 6]
            const std::vector<int64_t> gi = fwd.i64(key + "_router_idx");
            const std::vector<float> gp = fwd.f32(key + "_router_probs");
            for (int hh = 0; hh < H; ++hh)
                for (int t = 0; t < N; ++t)
                    for (int kk = 0; kk < k::kTopK; ++kk) {
                        gold_idx[(size_t(t) * H + hh) * k::kTopK + kk] = int32_t(gi[(size_t(hh) * N + t) * k::kTopK + kk]);
                        gold_p[(size_t(t) * H + hh) * k::kTopK + kk] = gp[(size_t(hh) * N + t) * k::kTopK + kk];
                    }
            const std::vector<float> gs = fwd.f32(key + "_router_scores");   // [H, N, 256]
            std::vector<float> ms = host_f32(scores, size_t(N) * H * 256), gsr(ms.size());
            for (int hh = 0; hh < H; ++hh)
                for (int t = 0; t < N; ++t)
                    std::memcpy(&gsr[(size_t(t) * H + hh) * 256], &gs[(size_t(hh) * N + t) * 256], 256 * sizeof(float));
            show("router scores (golden moe_in)", cmp(ms, gsr));
        }
        auto agree = [&](const char* what, const std::vector<int32_t>& a, const std::vector<float>& pa) {
            size_t same_seq = 0, same_set = 0, total = size_t(N) * H;
            double pmax = 0;
            for (size_t r = 0; r < total; ++r) {
                std::set<int> sa(a.begin() + r * 6, a.begin() + r * 6 + 6), sb(gold_idx.begin() + r * 6, gold_idx.begin() + r * 6 + 6);
                bool seq = std::equal(a.begin() + r * 6, a.begin() + r * 6 + 6, gold_idx.begin() + r * 6);
                same_seq += seq;
                same_set += sa == sb;
                if (seq) for (int kk = 0; kk < 6; ++kk) pmax = std::max(pmax, std::fabs(double(pa[r * 6 + kk]) - double(gold_p[r * 6 + kk])));
            }
            std::printf("  routing %-26s identical (token,head) selections: %.2f%% in order, %.2f%% as a set (%zu of %zu); max|dprob| %.3g where identical\n", what,
                        100.0 * double(same_seq) / double(total), 100.0 * double(same_set) / double(total), same_seq, total, pmax);
        };
        agree("(golden moe_in)", ig, pg);
        agree("(my split_linear output)", im, pm);

        // 3. routed experts, head group by head group (only the experts the routing uses are uploaded), 2 modes x 2 routings
        struct Run { const char* name; int mode; bool golden_routing; };
        const Run runs[4] = {{"W8A8   , golden routing", 0, true}, {"W8A8x2 , golden routing", 1, true}, {"W8A8   , my routing", 0, false}, {"W8A8x2 , my routing", 1, false}};
        Dev<int32_t> idx_gold_dev = dev_from(gold_idx);
        Dev<float> pr_gold_dev = dev_from(gold_p);
        k::MoeWork work[2];
        work[0].alloc(N, H, 0);
        work[1].alloc(N, H, 1);
        Dev<bf16> routed[4];
        for (auto& r : routed) { r.alloc(size_t(N) * D); r.zero(); }
        for (int h0 = 0; h0 < H; h0 += hpp) {
            const int h1 = std::min(H, h0 + hpp);
            Residency res;
            make_resident(m, pre + "moe_mlp.", H, h0, h1, {gold_idx, im}, full, res);
            for (int r = 0; r < 4; ++r)
                k::moe_routed(moe_in.get(), runs[r].golden_routing ? idx_gold_dev.get() : idx_m.get(), runs[r].golden_routing ? pr_gold_dev.get() : pr_m.get(), N, H, res.bank,
                              work[runs[r].mode], h0, h1, routed[r], nullptr);
            k::ck(cudaDeviceSynchronize(), "sync");
            std::printf("  heads %d..%d: %zu experts resident (%.0f MiB device in use)\n", h0, h1 - 1, res.gids.size(), double(k::budget_used()) / (1 << 20));
        }
        const std::vector<float> gold_routed = fwd.f32(key + "_routed_out"), gold_out = fwd.f32(key + "_mlp_out");
        for (int r = 0; r < 4; ++r) show(std::string("routed_out ") + runs[r].name, cmp(host_bf16(routed[r], size_t(N) * D), gold_routed));

        // 4. merge_linear + shared experts + sum, for each run
        Dev<bf16> x1(size_t(N) * sfc1.N), x2(size_t(N) * sfc1.N), a1(size_t(N) * sfc1.N / 2), a2(size_t(N) * sfc1.N / 2), y1(size_t(N) * D), y2(size_t(N) * D),
            ysum(size_t(N) * D), moe_out(size_t(N) * D), mlp(size_t(N) * D);
        dense_seg(sc, {&sfc1}, segs, h, x1);
        dense_seg(sc, {&mfc1[0], &mfc1[1], &mfc1[2]}, segs, h, x2);
        k::swiglu7(x1.get(), a1.get(), N, sfc1.N / 2, sfc1.N, 0, sfc1.N / 2, nullptr);
        k::swiglu7(x2.get(), a2.get(), N, sfc1.N / 2, sfc1.N, 0, sfc1.N / 2, nullptr);
        dense_seg(sc, {&sfc2}, segs, a1, y1);
        dense_seg(sc, {&mfc2[0], &mfc2[1], &mfc2[2]}, segs, a2, y2);
        k::add_bf16(y1, y2, ysum, size_t(N) * D, nullptr);
        for (int r = 0; r < 4; ++r) {
            dense_seg(sc, {&merge}, segs, routed[r], moe_out);
            k::add_bf16(moe_out, ysum, mlp, size_t(N) * D, nullptr);
            k::ck(cudaDeviceSynchronize(), "sync");
            if (cap) cap->push_back(host_bf16(mlp, size_t(N) * D));
            Err e = cmp(host_bf16(mlp, size_t(N) * D), gold_out);
            show(std::string(key) + "_mlp_out " + runs[r].name, e);
            if (runs[r].golden_routing && runs[r].mode == 1 && e.rel_l2 > 2e-2) rc = 1;
        }
    }
    std::printf("test-moe: %s (gate: W8A8x2 with the golden routing within 2e-2 rel L2 of the golden MoE output)\n", rc ? "OVER TOLERANCE" : "within tolerance");
    return rc;
}
int cmd_test_moe(const Opts& o) { return on_gpus(o, [&](int g, Cap* c) { return test_moe_on(o, g, c); }); }

// ======================================================================================================================================
// benchmarks
// ======================================================================================================================================
struct Timer {
    cudaEvent_t a, b;
    Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
    ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { cudaEventRecord(a, nullptr); }
    float stop_ms() { cudaEventRecord(b, nullptr); cudaEventSynchronize(b); float t = 0; cudaEventElapsedTime(&t, a, b); return t; }
};

void fill_random_i8(Dev<int8_t>& d, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int8_t> v(std::min<size_t>(d.size(), size_t(1) << 24));
    for (auto& x : v) x = int8_t(int(rng() % 255) - 127);
    for (size_t at = 0; at < d.size(); at += v.size()) d.up(v.data(), std::min(v.size(), d.size() - at), at);
}

// pure tensor-core loop: 8 warps per block, each warp 32 independent mma m16n8k32 (s8) per iteration on registers, no memory traffic.  Under the card's
// power cap this is the sustained ceiling an int8 GEMM can approach (the clock settles where the cap is met).
__global__ void __launch_bounds__(256, 1) mma_peak_kernel(int iters, int* sink) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int acc[4][8][4];
    uint32_t a[4][4], b[8][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j)
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;
    for (int i = 0; i < 4; ++i)
        for (int e = 0; e < 4; ++e) a[i][e] = 0x01020304u * (threadIdx.x + 1 + i + e);
    for (int j = 0; j < 8; ++j)
        for (int e = 0; e < 2; ++e) b[j][e] = 0x04030201u * (threadIdx.x + 3 + j + e);
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+r"(acc[i][j][0]), "+r"(acc[i][j][1]), "+r"(acc[i][j][2]), "+r"(acc[i][j][3])
                             : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]));
    }
    int x = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j)
            for (int e = 0; e < 4; ++e) x ^= acc[i][j][e];
    if (x == 0x7fffabcd) *sink = x;   // keeps the loop alive
#endif
}

int cmd_bench_mma(const Opts& o) {
    setup_device(o);
    const double seconds = o.geti("--seconds", 4);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    Dev<int> sink(1);
    const int iters = 20000, blocks = sms * 4;
    Timer tm;
    mma_peak_kernel<<<blocks, 256>>>(iters, sink.get());   // warm-up
    k::ck(cudaDeviceSynchronize(), "mma_peak");
    double total_ms = 0, ops = 0;
    int n = 0;
    std::printf("bench-mma: %d SMs, pure mma.sync m16n8k32 s8 loop for ~%.0f s (sample clocks/power with nvidia-smi in parallel)\n", sms, seconds);
    while (total_ms < seconds * 1000.0) {
        tm.start();
        mma_peak_kernel<<<blocks, 256>>>(iters, sink.get());
        const double ms = tm.stop_ms();
        total_ms += ms;
        ops = 2.0 * 16 * 8 * 32 * 32 * 8 * double(blocks) * iters;
        if (++n % 4 == 0) std::printf("  %.0f ms: %.1f TOPS\n", total_ms, ops / (ms * 1e-3) / 1e12);
    }
    return 0;
}

int cmd_bench_gemm(const Opts& o) {
    const int M = o.geti("--rows", 8192), iters = o.geti("--iters", 20);
    const std::string only = o.get("--only", "");
    const bool run_ours = o.geti("--ours", 1) != 0, run_lt = o.geti("--lt", 1) != 0, run_quant = o.geti("--quant", 1) != 0;
    const int lt_algos = o.geti("--lt-algos", 12);
    setup_device(o);
    constexpr double kPeakTops = 284.0, kN = 60000.0;
    struct Shape { const char* name; int K, N; };
    const Shape shapes[] = {{"qkv 3072->9216", 3072, 9216},      {"up_gate 3072->16384 (2x8192)", 3072, 16384}, {"down 8192->3072", 8192, 3072},
                            {"proj/split/merge 3072->3072", 3072, 3072}, {"shared fc1 3072->2560", 3072, 2560},  {"shared fc2 1280->3072", 1280, 3072}};
    std::printf("bench-gemm: M=%d rows per call (the real N is ~60000: time scales with M, extrapolated column is M*60000/%d), %d iterations, peak reference %.0f int8 TOPS\n", M, M, iters,
                kPeakTops);
    std::printf("  %-30s %9s %9s %10s %9s | %12s %12s\n", "shape", "gemm ms", "TOPS", "%peak", "quant ms", "gemm@60k ms", "quant@60k ms");
    Timer tm;
    for (const Shape& s : shapes) {
        if (!only.empty() && std::string(s.name).find(only) == std::string::npos) continue;
        Dev<int8_t> A(size_t(M) * s.K), W(size_t(s.N) * s.K);
        Dev<float> sx(M), sw(s.N);
        fill_random_i8(A, 1); fill_random_i8(W, 2);
        sx.up(std::vector<float>(M, 1e-3f).data(), M);
        sw.up(std::vector<float>(s.N, 1e-3f).data(), s.N);
        const double ops = 2.0 * M * s.N * double(s.K);
        Dev<int32_t> o32;   // int32 / float output buffer shared by "ours, fp32 out" and cuBLASLt
        if (run_ours || run_lt) o32.alloc(size_t(M) * s.N);
        if (run_ours) {
            Dev<bf16> out(size_t(M) * s.N);
            k::DenseGemm d;
            d.A = A; d.sx = sx; d.W = W; d.sw = sw; d.M = M; d.N = s.N; d.K = s.K; d.out = out;
            for (int i = 0; i < 3; ++i) k::gemm_s8(d, nullptr);
            tm.start();
            for (int i = 0; i < iters; ++i) k::gemm_s8(d, nullptr);
            const double ms = tm.stop_ms() / iters, tops = ops / (ms * 1e-3) / 1e12;
            double qms = 0;
            if (run_quant) {   // the activation side: bf16 [M, K] -> rotated, quantized
                Dev<bf16> xb(size_t(M) * s.K);
                xb.zero();
                for (int i = 0; i < 3; ++i) k::rot_quant(xb.get(), A, sx, nullptr, M, s.K, Flavor::Port, 1, nullptr);
                tm.start();
                for (int i = 0; i < iters; ++i) k::rot_quant(xb.get(), A, sx, nullptr, M, s.K, Flavor::Port, 1, nullptr);
                qms = tm.stop_ms() / iters;
            }
            std::printf("  %-30s %9.3f %9.1f %9.1f%% %9.3f | %12.1f %12.1f\n", s.name, ms, tops, 100.0 * tops / kPeakTops, qms, ms * kN / M, qms * kN / M);
            d.out = o32.get(); d.out_f32 = true;   // same kernel, 4-byte output (what an int32-out library GEMM writes)
            for (int i = 0; i < 2; ++i) k::gemm_s8(d, nullptr);
            tm.start();
            for (int i = 0; i < iters; ++i) k::gemm_s8(d, nullptr);
            const double ms32 = tm.stop_ms() / iters;
            std::printf("  %-30s %9.3f %9.1f %9.1f%%   (same kernel, fp32 output)\n", "", ms32, ops / (ms32 * 1e-3) / 1e12, 100.0 * ops / (ms32 * 1e-3) / 1e12 / kPeakTops);
        }
#ifdef MAGI2_CUBLASLT
        if (run_lt) {
            try {
                const LtResult r = lt_bench_int8(M, s.N, s.K, A, W, o32.get(), iters, lt_algos);
                std::printf("  %-30s %9.3f %9.1f %9.1f%%   cuBLASLt int8 -> int32: best of %d algos (#%d); heuristic's first choice %.3f ms = %.1f TOPS\n", "", r.best_ms,
                            ops / (r.best_ms * 1e-3) / 1e12, 100.0 * ops / (r.best_ms * 1e-3) / 1e12 / kPeakTops, r.algos, r.best, r.first_ms, ops / (r.first_ms * 1e-3) / 1e12);
                std::printf("  %-30s   winner: %s\n", "", r.desc);
            } catch (const std::exception& e) { std::printf("  %-30s cuBLASLt: %s\n", "", e.what()); }
        }
#else
        (void) run_lt; (void) lt_algos;
#endif
    }
    return 0;
}

// memory probe for bench-quant: the traffic of the quantizer (16 bf16 in per lane as two 16-byte loads, 16 int8 out per lane) with no arithmetic
__global__ void copy_probe_kernel(const uint4* __restrict__ x, uint4* __restrict__ q, size_t lanes) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= lanes) return;
    const uint4 a = x[2 * i], b = x[2 * i + 1];
    q[i] = make_uint4(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w);
}
// the same traffic with half-warp-contiguous accesses: lane l loads 16-byte chunks l and l + 16 of its group
__global__ void copy_probe2_kernel(const uint4* __restrict__ x, uint4* __restrict__ q, size_t lanes) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= lanes) return;
    const size_t h = i >> 4, l = i & 15;
    const uint4 a = x[32 * h + l], b = x[32 * h + 16 + l];
    q[i] = make_uint4(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w);
}

int cmd_bench_quant(const Opts& o) {
    const int iters = o.geti("--iters", 20);
    setup_device(o);
    struct Case { const char* name; int K, rows; };
    const Case cases[] = {{"MoE quant_h: 360k rows x K=1280", 1280, 360000}, {"down input: 60k rows x K=8192", 8192, 60000}, {"qkv input: 60k rows x K=3072", 3072, 60000},
                          {"MoE quant_x: 720k rows x K=256", 256, 720000}};
    std::printf("bench-quant: rotation + per-row int8 quantization (Port flavor, bf16 in, int8 + fp32 scale out), %d iterations; reference = first-version kernel\n", iters);
    Timer tm;
    for (const Case& c : cases) {
        const size_t n = size_t(c.rows) * c.K;
        Dev<bf16> x(n);
        Dev<int8_t> q(n);
        Dev<float> s(size_t(c.rows));
        x.zero();
        const double bytes = double(n) * 3 + double(c.rows) * 4;
        for (int i = 0; i < 2; ++i) k::rot_quant(x.get(), q, s, nullptr, c.rows, c.K, Flavor::Port, 1, nullptr);
        tm.start();
        for (int i = 0; i < iters; ++i) k::rot_quant(x.get(), q, s, nullptr, c.rows, c.K, Flavor::Port, 1, nullptr);
        const double ms = tm.stop_ms() / iters;
        for (int i = 0; i < 2; ++i) k::rot_quant_ref(x.get(), q, s, nullptr, c.rows, c.K, Flavor::Port, 1, nullptr);
        tm.start();
        for (int i = 0; i < iters; ++i) k::rot_quant_ref(x.get(), q, s, nullptr, c.rows, c.K, Flavor::Port, 1, nullptr);
        const double ref = tm.stop_ms() / iters;
        const size_t lanes = n / 16;
        for (int i = 0; i < 2; ++i) copy_probe_kernel<<<(unsigned)((lanes + 255) / 256), 256>>>(reinterpret_cast<const uint4*>(x.get()), reinterpret_cast<uint4*>(q.get()), lanes);
        tm.start();
        for (int i = 0; i < iters; ++i) copy_probe_kernel<<<(unsigned)((lanes + 255) / 256), 256>>>(reinterpret_cast<const uint4*>(x.get()), reinterpret_cast<uint4*>(q.get()), lanes);
        const double probe = tm.stop_ms() / iters;
        for (int i = 0; i < 2; ++i) copy_probe2_kernel<<<(unsigned)((lanes + 255) / 256), 256>>>(reinterpret_cast<const uint4*>(x.get()), reinterpret_cast<uint4*>(q.get()), lanes);
        tm.start();
        for (int i = 0; i < iters; ++i) copy_probe2_kernel<<<(unsigned)((lanes + 255) / 256), 256>>>(reinterpret_cast<const uint4*>(x.get()), reinterpret_cast<uint4*>(q.get()), lanes);
        const double probe2 = tm.stop_ms() / iters;
        if (c.K == 1280) {   // calibration: a plain device-to-device copy of the input (read + write of the same size)
            Dev<bf16> x2(n);
            for (int i = 0; i < 2; ++i) cudaMemcpyAsync(x2.get(), x.get(), n * 2, cudaMemcpyDeviceToDevice, nullptr);
            tm.start();
            for (int i = 0; i < iters; ++i) cudaMemcpyAsync(x2.get(), x.get(), n * 2, cudaMemcpyDeviceToDevice, nullptr);
            const double cp = tm.stop_ms() / iters;
            std::printf("  calibration: cudaMemcpy device-to-device of %.0f MB: %.3f ms = %.1f GB/s read + written\n", double(n) * 2 / 1e6, cp, double(n) * 4 / (cp * 1e-3) / 1e9);
        }
        std::printf("  %-34s %7.3f ms (%6.1f GB/s, %4.0f%% of 936)   reference %7.3f ms   probe(32B/lane) %6.3f ms = %5.1f GB/s, probe(half-warp contiguous) %6.3f ms = %5.1f GB/s\n", c.name, ms, bytes / (ms * 1e-3) / 1e9,
                    100.0 * bytes / (ms * 1e-3) / 1e9 / 936.0, ref, probe, bytes / (probe * 1e-3) / 1e9, probe2, bytes / (probe2 * 1e-3) / 1e9);
    }
    return 0;
}

// ---- independent reference of the grouped path for a few tokens: naive per-row kernels (no tiles, no grouping, no tensor cores), the same arithmetic
__device__ float ref_swiglu7(float gate, float lin) {
    gate = fminf(gate, 7.0f);
    lin = fminf(fmaxf(lin, -7.0f), 7.0f);
    return gate * (1.0f / (1.0f + expf(-1.702f * gate))) * (lin + 1.0f);
}
__device__ float ref_bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// one block per (selected token, k); row = s * 6 + k, e = expert of that row
__global__ void ref_gu_kernel(const int8_t* __restrict__ xq, const float* __restrict__ xs, const int32_t* __restrict__ row_expert, k::MoeBank bank, bf16* __restrict__ hb) {
    const int row = blockIdx.x, s = row / k::kTopK, e = row_expert[row];
    const int8_t *wg = bank.gate[e], *wu = bank.up[e];
    const float *sg = bank.gate_s[e], *su = bank.up_s[e];
    for (int f = threadIdx.x; f < k::kExpertHid; f += blockDim.x) {
        int ag = 0, au = 0;
        for (int c = 0; c < k::kExpertIn; ++c) {
            ag += int(xq[size_t(s) * k::kExpertIn + c]) * int(wg[size_t(f) * k::kExpertIn + c]);
            au += int(xq[size_t(s) * k::kExpertIn + c]) * int(wu[size_t(f) * k::kExpertIn + c]);
        }
        const float sxv = xs[s];
        const float gt = ref_bf16r(((float) ag * sxv) * sg[f]), up = ref_bf16r(((float) au * sxv) * su[f]);
        hb[size_t(row) * k::kExpertHid + f] = __float2bfloat16_rn(ref_swiglu7(gt, up));
    }
}
__global__ void ref_down_kernel(const int8_t* __restrict__ hq, const float* __restrict__ hs, const int32_t* __restrict__ row_expert, k::MoeBank bank, float* __restrict__ yd) {
    const int row = blockIdx.x, e = row_expert[row];
    const int8_t* wd = bank.down[e];
    const float* sd = bank.down_s[e];
    for (int c = threadIdx.x; c < k::kExpertIn; c += blockDim.x) {
        int a = 0;
        for (int f = 0; f < k::kExpertHid; ++f) a += int(hq[size_t(row) * k::kExpertHid + f]) * int(wd[size_t(c) * k::kExpertHid + f]);
        yd[size_t(row) * k::kExpertIn + c] = ((float) a * hs[row]) * sd[c];
    }
}
__global__ void ref_combine_kernel(const float* __restrict__ yd, const float* __restrict__ probs_sel, bf16* __restrict__ out) {
    const int s = blockIdx.x, c = threadIdx.x;
    float acc = 0.0f;
    for (int kk = 0; kk < k::kTopK; ++kk) acc += probs_sel[s * k::kTopK + kk] * yd[(size_t(s) * k::kTopK + kk) * k::kExpertIn + c];
    out[size_t(s) * k::kExpertIn + c] = __float2bfloat16_rn(acc);
}

int cmd_bench_moe(const Opts& o) {
    const int nc = o.geti("--tokens", 8192), iters = o.geti("--iters", 5);
    const double zipf = std::atof(o.get("--zipf", "0").c_str());   // 0 = uniform routing; s > 0: expert popularity ~ 1 / (rank + 1)^s
    const bool check = o.geti("--check", zipf > 0 ? 1 : 0) != 0;
    const int only_mode = o.geti("--mode", -1);
    setup_device(o);
    constexpr double kPeakTops = 284.0;
    constexpr int H = 1, E = 256;
    const size_t wgu = size_t(k::kExpertHid) * k::kExpertIn;
    Dev<int8_t> gate(E * wgu), up(E * wgu), down(E * wgu);
    Dev<float> gs(size_t(E) * k::kExpertHid), us(size_t(E) * k::kExpertHid), ds(size_t(E) * k::kExpertIn);
    fill_random_i8(gate, 3); fill_random_i8(up, 4); fill_random_i8(down, 5);
    gs.up(std::vector<float>(gs.size(), 1e-3f).data(), gs.size());
    us.up(std::vector<float>(us.size(), 1e-3f).data(), us.size());
    ds.up(std::vector<float>(ds.size(), 1e-3f).data(), ds.size());
    std::vector<const int8_t*> pg(E), pu(E), pd(E);
    std::vector<const float*> sg(E), su(E), sd(E);
    for (int e = 0; e < E; ++e) {
        pg[size_t(e)] = gate.get() + size_t(e) * wgu; pu[size_t(e)] = up.get() + size_t(e) * wgu; pd[size_t(e)] = down.get() + size_t(e) * wgu;
        sg[size_t(e)] = gs.get() + size_t(e) * k::kExpertHid; su[size_t(e)] = us.get() + size_t(e) * k::kExpertHid; sd[size_t(e)] = ds.get() + size_t(e) * k::kExpertIn;
    }
    Dev<const int8_t*> tg = dev_from(pg), tu = dev_from(pu), td = dev_from(pd);
    Dev<const float*> tgs = dev_from(sg), tus = dev_from(su), tds = dev_from(sd);
    k::MoeBank bank{tg.get(), tgs.get(), tu.get(), tus.get(), td.get(), tds.get()};
    std::mt19937 rng(7);
    std::vector<int32_t> idx(size_t(nc) * k::kTopK);
    if (zipf <= 0) {
        for (int t = 0; t < nc; ++t) {
            std::set<int> s;
            while (s.size() < size_t(k::kTopK)) s.insert(int(rng() % E));
            int kk = 0;
            for (int e : s) idx[size_t(t) * k::kTopK + size_t(kk++)] = e;
        }
    } else {   // 6 distinct experts per token drawn one by one from a Zipf-like popularity over a random permutation of the experts
        std::vector<int> perm(E);
        for (int e = 0; e < E; ++e) perm[size_t(e)] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<double> wgt(E);
        for (int r = 0; r < E; ++r) wgt[size_t(r)] = 1.0 / std::pow(double(r + 1), zipf);
        std::discrete_distribution<int> dist(wgt.begin(), wgt.end());
        for (int t = 0; t < nc; ++t) {
            int chosen[k::kTopK], n = 0;
            while (n < k::kTopK) {
                const int e = perm[size_t(dist(rng))];
                bool dup = false;
                for (int i = 0; i < n; ++i) dup |= chosen[i] == e;
                if (!dup) chosen[n++] = e;
            }
            for (int kk = 0; kk < k::kTopK; ++kk) idx[size_t(t) * k::kTopK + size_t(kk)] = chosen[kk];
        }
    }
    std::vector<int> cnt(E, 0);
    for (int32_t e : idx) ++cnt[size_t(e)];
    {
        std::vector<int> sorted = cnt;
        std::sort(sorted.begin(), sorted.end(), std::greater<int>());
        int zero = 0, tiles = 0, over10k = 0;
        for (int c : cnt) { zero += c == 0; tiles += (c + 127) / 128; over10k += c > 10000; }
        std::printf("routing: %s; rows per expert: max %d, median %d, min %d; %d experts with 0 rows, %d with > 10000 rows; %d row tiles (of 128); top counts:", zipf > 0 ? ("Zipf s=" + std::to_string(zipf).substr(0, 4)).c_str() : "uniform",
                    sorted[0], sorted[E / 2], sorted[E - 1], zero, over10k, tiles);
        for (int i = 0; i < 5; ++i) std::printf(" %d", sorted[size_t(i)]);
        std::printf("\n");
    }
    std::vector<float> xv(size_t(nc) * 256);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : xv) v = nd(rng);
    std::vector<float> prv(idx.size());
    for (size_t i = 0; i < prv.size(); ++i) prv[i] = (zipf > 0 || check) ? 0.5f + float(rng() % 1000) / 1000.0f : 0.8f;
    Dev<int32_t> idx_d = dev_from(idx);
    Dev<float> pr = dev_from(prv);
    Dev<bf16> xh = dev_bf16(xv), out(size_t(nc) * 256);
    const double R = double(nc) * k::kTopK;
    std::printf("bench-moe: ONE head (256 experts, top-6 per token), %d tokens = %.0f expert rows per call (avg %.0f rows per expert; the real N=60000 gives ~1400)\n", nc, R, R / E);
    std::printf("  executed int8 TOPS count both planes in W8A8x2; peak reference %.0f TOPS\n", kPeakTops);
    for (int mode : {0, 1}) {
        if (only_mode >= 0 && mode != only_mode) continue;
        k::MoeWork w;
        w.alloc(nc, H, mode);
        k::MoeTimes acc, t;
        for (int i = 0; i < iters + 2; ++i) {
            k::moe_routed(xh.get(), idx_d.get(), pr.get(), nc, H, bank, w, 0, H, out, nullptr, &t);
            if (i >= 2) { acc.quant_x += t.quant_x; acc.group += t.group; acc.gate_up += t.gate_up; acc.quant_h += t.quant_h; acc.down += t.down; acc.combine += t.combine; }
        }
        const double f = 1.0 / iters, P = mode == 1 ? 2.0 : 1.0;
        const double total = (acc.quant_x + acc.group + acc.gate_up + acc.quant_h + acc.down + acc.combine) * f;
        const double gu_ops = R * 2.0 * 2.0 * k::kExpertHid * k::kExpertIn * P, dn_ops = R * 2.0 * k::kExpertIn * k::kExpertHid * P;
        std::printf("[%s] per call: quant_x %.3f ms, grouping %.3f, gate_up %.3f ms (%.1f TOPS, %.1f%% peak), quant_h %.3f, down %.3f ms (%.1f TOPS, %.1f%% peak), combine %.3f; total %.3f ms\n",
                    mode == 1 ? "W8A8x2" : "W8A8", acc.quant_x * f, acc.group * f, acc.gate_up * f, gu_ops / (acc.gate_up * f * 1e-3) / 1e12,
                    100 * gu_ops / (acc.gate_up * f * 1e-3) / 1e12 / kPeakTops, acc.quant_h * f, acc.down * f, dn_ops / (acc.down * f * 1e-3) / 1e12,
                    100 * dn_ops / (acc.down * f * 1e-3) / 1e12 / kPeakTops, acc.combine * f, total);
        const double per_head_60k = total * 60000.0 / nc;
        std::printf("    EXTRAPOLATED (linear in tokens, 12 heads, 36 layers; real tile fill is better than here): one head at N=60000 %.1f ms, one MoE layer %.2f s, 36 layers %.1f s per forward\n",
                    per_head_60k, per_head_60k * 12 / 1e3, per_head_60k * 12 * 36 / 1e3);
        std::printf("    scratch used by this call size: %.0f MiB; device in use %.0f MiB\n", double(w.bytes()) / (1 << 20), double(k::budget_used()) / (1 << 20));

        if (check && mode == 0) {
            // bookkeeping check: a few hundred tokens (random ones plus the tokens of the least used experts) through the naive reference, compared bit for bit
            // with what the grouped, tiled path wrote for them
            std::set<int> pick;
            std::mt19937 r2(11);
            while (pick.size() < size_t(std::min(nc, 240))) pick.insert(int(r2() % size_t(nc)));
            std::vector<std::pair<int, int>> used;
            for (int e = 0; e < E; ++e) if (cnt[size_t(e)] > 0) used.push_back({cnt[size_t(e)], e});
            std::sort(used.begin(), used.end());
            for (size_t u = 0; u < std::min<size_t>(8, used.size()); ++u)   // the 8 least used experts: all their tokens (up to 6 each)
                for (int t = 0, got = 0; t < nc && got < 6; ++t)
                    for (int kk = 0; kk < k::kTopK; ++kk)
                        if (idx[size_t(t) * k::kTopK + size_t(kk)] == used[u].second) { pick.insert(t); ++got; break; }
            const std::vector<int> sel(pick.begin(), pick.end());
            const int S = int(sel.size());
            std::vector<float> xs_h(size_t(S) * 256), pr_sel(size_t(S) * k::kTopK);
            std::vector<int32_t> row_e(size_t(S) * k::kTopK);
            for (int si = 0; si < S; ++si) {
                std::copy(xv.begin() + size_t(sel[size_t(si)]) * 256, xv.begin() + size_t(sel[size_t(si)] + 1) * 256, xs_h.begin() + size_t(si) * 256);
                for (int kk = 0; kk < k::kTopK; ++kk) {
                    row_e[size_t(si) * k::kTopK + size_t(kk)] = idx[size_t(sel[size_t(si)]) * k::kTopK + size_t(kk)];
                    pr_sel[size_t(si) * k::kTopK + size_t(kk)] = prv[size_t(sel[size_t(si)]) * k::kTopK + size_t(kk)];
                }
            }
            Dev<bf16> xsel = dev_bf16(xs_h), osel(size_t(S) * 256);
            Dev<int8_t> qsel(size_t(S) * 256), hq(size_t(S) * k::kTopK * k::kExpertHid);
            Dev<float> ssel{size_t(S)}, hs(size_t(S) * k::kTopK), yd(size_t(S) * k::kTopK * k::kExpertIn);
            Dev<bf16> hb(size_t(S) * k::kTopK * k::kExpertHid);
            Dev<int32_t> re = dev_from(row_e);
            Dev<float> prs = dev_from(pr_sel);
            k::rot_quant_ref(xsel.get(), qsel, ssel, nullptr, S, 256, Flavor::Port, 1, nullptr);
            // the reference GU reads the token's quantized row: row s*6+k uses token s
            ref_gu_kernel<<<S * k::kTopK, 256>>>(qsel, ssel, re, bank, hb);
            k::rot_quant_ref(hb.get(), hq, hs, nullptr, S * k::kTopK, k::kExpertHid, Flavor::Port, 1, nullptr);
            ref_down_kernel<<<S * k::kTopK, 256>>>(hq, hs, re, bank, yd);
            ref_combine_kernel<<<S, 256>>>(yd, prs, osel);
            k::ck(cudaDeviceSynchronize(), "reference");
            std::vector<uint16_t> ref_out(size_t(S) * 256), got_out(size_t(nc) * 256);
            osel.down(ref_out.data(), ref_out.size());
            out.down(got_out.data(), got_out.size());
            size_t bad = 0;
            for (int si = 0; si < S; ++si)
                for (int c = 0; c < 256; ++c) bad += ref_out[size_t(si) * 256 + size_t(c)] != got_out[size_t(sel[size_t(si)]) * 256 + size_t(c)];
            std::printf("    [check] %d tokens (%d rows) through the naive reference: %zu of %zu output values differ%s\n", S, S * k::kTopK, bad, size_t(S) * 256,
                        bad ? "  <-- must be 0" : "  (bit-identical)");
            if (bad) return 1;
        }
    }
    return 0;
}

// ======================================================================================================================================
// J3: test-attn (parity with the tools/magi2_ref/make_goldens_j3.py goldens) and bench-attn
// ======================================================================================================================================
struct AttnLayerW {
    Dev<float> qn, kn, sinks;
    int nmod = 1;
    std::vector<DLin> qkv, proj;
};
AttnLayerW load_attn(const Model& m, int L) {
    const std::string pre = "block.layers." + std::to_string(L) + ".attention.";
    AttnLayerW w;
    w.qn = load_f32(m, pre + "q_norm.weight");
    w.kn = load_f32(m, pre + "k_norm.weight");
    w.sinks = load_f32(m, pre + "sinks");
    if (w.sinks.size() != 24 || w.qn.size() % 128 || w.kn.size() != w.qn.size()) throw std::runtime_error("attention norm / sink tensors have an unexpected size");
    w.nmod = int(w.qn.size() / 128);
    const bool mm = m.find(pre + "linear_qkv.0.weight") >= 0;
    for (int mo = 0; mo < (mm ? 3 : 1); ++mo) {
        const std::string s = mm ? "." + std::to_string(mo) : "";
        w.qkv.push_back(load_lin(m, pre + "linear_qkv" + s));
        w.proj.push_back(load_lin(m, pre + "linear_proj" + s));
    }
    return w;
}

std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> v;
    for (size_t p = 0; p < s.size();) {
        v.push_back(std::atoi(s.c_str() + p));
        const size_t c = s.find(',', p);
        p = c == std::string::npos ? s.size() : c + 1;
    }
    return v;
}

// Tolerances (rel L2) and why: q/k are fp32 math rounded once to bf16 like the reference (a flipped rounding changes one element by 2^-8
// relative, the L2 stays < 1e-4): 2e-3.  The flash output differs from the reference by the bf16 rounding of P (relative 2^-9 per weight,
// random, it averages out over the keys) and by rounding flips of the output: expected scale a few 1e-3, 1e-2 leaves a factor ~3 and
// still catches any real mistake (a wrong sink, mask, scale or fragment gives O(0.1 .. 1)).  linear_qkv / linear_proj are the J2 W8A8
// kernels against goldens that are W8A8 (port) or bf16 (sandai): the same 2e-2 as test-mlp.
constexpr double kTolRope = 1e-5, kTolPrep = 2e-3, kTolFlash = 1e-2, kTolGemm = 2e-2;

int attn_layer(const Model& m, const Gold& gd, int L, const std::string& label, int bn, Cap* cap) {
    constexpr int ld = 9216, W = 3072, H = 24;
    const std::string key = "layer" + std::to_string(L) + "_attn_";
    if (!gd.has(key + "qkv")) { std::printf("%s layer %d: not in the goldens, skipped\n", label.c_str(), L); return 0; }
    const int N = int(gd.shape(key + "h")[0]);
    AttnLayerW w = load_attn(m, L);
    const std::vector<int64_t> modv = gd.i64("modality");
    const std::vector<Seg> segs = segments(modv);
    Dev<int32_t> dmod = dev_from(std::vector<int32_t>(modv.begin(), modv.end()));
    std::vector<const DLin*> qkvp, projp;
    for (auto& l : w.qkv) qkvp.push_back(&l);
    for (auto& l : w.proj) projp.push_back(&l);
    int rc = 0;
    const std::string tag = label + " layer " + std::to_string(L);
    auto chk = [&](const char* what, const Err& e, double tol) {
        show(tag + " " + what, e);
        if (e.rel_l2 > tol) { std::printf("      ^ OVER TOLERANCE %.1e\n", tol); rc = 1; }
    };
    std::printf("%s: N=%d tokens, %zu modality segments, norm slices %d, key tile %d\n", tag.c_str(), N, segs.size(), w.nmod, bn);

    // 1. the RoPE table from the coordinates
    Dev<float> coords = dev_from(gd.f32("coords")), bands = load_f32(m, "pre_adapter.rope.bands"), rope(size_t(N) * 96);
    k::rope_table(coords, bands, N, rope, nullptr);
    Dev<float> rope_g = dev_from(gd.f32("rope"));
    k::ck(cudaDeviceSynchronize(), "rope_table");
    chk("rope table", cmp(host_f32(rope, size_t(N) * 96), gd.f32("rope")), kTolRope);

    // 2. linear_qkv (J2 GEMM) from the golden pre_norm output
    DenseScratch sc;
    {
        Dev<bf16> h = dev_bf16(gd.f32(key + "h")), qkv(size_t(N) * ld);
        dense_seg(sc, qkvp, segs, h, qkv);
        k::ck(cudaDeviceSynchronize(), "linear_qkv");
        chk("linear_qkv (J2 GEMM)", cmp(host_bf16(qkv, size_t(N) * ld), gd.f32(key + "qkv")), kTolGemm);
    }

    // 3. prologue on the golden qkv with the golden table
    const std::vector<float> qkv_g = gd.f32(key + "qkv"), qp = gd.f32(key + "q_post"), kp = gd.f32(key + "k_post");
    {
        Dev<bf16> buf = dev_bf16(qkv_g);
        k::attn_prep(buf, ld, N, H, w.qn, w.kn, w.nmod, dmod, rope_g, nullptr);
        k::ck(cudaDeviceSynchronize(), "attn_prep");
        const std::vector<float> got = host_bf16(buf, size_t(N) * ld);
        std::vector<float> q(size_t(N) * W), kk(size_t(N) * W);
        for (int n = 0; n < N; ++n) {
            std::copy(got.begin() + size_t(n) * ld, got.begin() + size_t(n) * ld + W, q.begin() + size_t(n) * W);
            std::copy(got.begin() + size_t(n) * ld + W, got.begin() + size_t(n) * ld + 2 * W, kk.begin() + size_t(n) * W);
        }
        chk("q after RMSNorm + RoPE", cmp(q, qp), kTolPrep);
        chk("k after RMSNorm + RoPE", cmp(kk, kp), kTolPrep);
    }

    // 4. flash attention on the golden q_post / k_post / v
    std::vector<float> fin = qkv_g;
    for (int n = 0; n < N; ++n) {
        std::copy(qp.begin() + size_t(n) * W, qp.begin() + size_t(n + 1) * W, fin.begin() + size_t(n) * ld);
        std::copy(kp.begin() + size_t(n) * W, kp.begin() + size_t(n + 1) * W, fin.begin() + size_t(n) * ld + W);
    }
    Dev<bf16> fb = dev_bf16(fin), gate = dev_bf16(gd.f32(key + "g")), core(size_t(N) * W), alt(size_t(N) * W);
    k::FlashArgs fa;
    fa.q = fb; fa.k = fb.get() + W; fa.v = fb.get() + 2 * W; fa.ldq = fa.ldk = fa.ldv = ld;
    fa.sinks = w.sinks; fa.out = core; fa.ldo = W; fa.N = N; fa.heads = H;
    k::flash_attn(fa, bn, nullptr);
    k::ck(cudaDeviceSynchronize(), "flash_attn");
    const std::vector<float> core_g = gd.f32(key + "core");
    const std::vector<float> core_h = host_bf16(core, size_t(N) * W);
    chk("flash core (before gate)", cmp(core_h, core_g), kTolFlash);
    {   // is the golden sensitive to the sink?  the same kernel without it must be far away
        fa.sinks = nullptr; fa.out = alt;
        k::flash_attn(fa, bn, nullptr);
        k::ck(cudaDeviceSynchronize(), "flash_attn (no sink)");
        const Err e = cmp(host_bf16(alt, size_t(N) * W), core_g);
        std::printf("      (sanity: without the sink the same kernel is %.2e away from the golden: that is how much the check sees the sink)\n", e.rel_l2);
        fa.sinks = w.sinks;
    }
    fa.gate = gate; fa.ldg = H; fa.out = alt;
    k::flash_attn(fa, bn, nullptr);
    k::ck(cudaDeviceSynchronize(), "flash_attn (gate)");
    chk("flash gated", cmp(host_bf16(alt, size_t(N) * W), gd.f32(key + "gated")), kTolFlash);

    // 5. linear_proj (J2 GEMM) from the golden gated output
    {
        Dev<bf16> gg = dev_bf16(gd.f32(key + "gated")), po(size_t(N) * W);
        dense_seg(sc, projp, segs, gg, po);
        k::ck(cudaDeviceSynchronize(), "linear_proj");
        chk("linear_proj (J2 GEMM)", cmp(host_bf16(po, size_t(N) * W), gd.f32(key + "out")), kTolGemm);
    }

    // 6. the whole branch from the golden qkv: prologue (own table) -> flash + gate -> proj
    {
        Dev<bf16> cb = dev_bf16(qkv_g), cg(size_t(N) * W), co(size_t(N) * W);
        k::attn_prep(cb, ld, N, H, w.qn, w.kn, w.nmod, dmod, rope, nullptr);
        k::FlashArgs c = fa;
        c.q = cb; c.k = cb.get() + W; c.v = cb.get() + 2 * W; c.out = cg;
        k::flash_attn(c, bn, nullptr);
        dense_seg(sc, projp, segs, cg, co);
        k::ck(cudaDeviceSynchronize(), "chain");
        const std::vector<float> gated_h = host_bf16(cg, size_t(N) * W), out_h = host_bf16(co, size_t(N) * W);
        chk("chain: gated", cmp(gated_h, gd.f32(key + "gated")), kTolFlash);
        chk("chain: attention branch output", cmp(out_h, gd.f32(key + "out")), kTolGemm);
        if (cap) { cap->push_back(core_h); cap->push_back(gated_h); cap->push_back(out_h); }
    }
    return rc;
}

int test_attn_on(const Opts& o, int gpu, Cap* cap) {
    if (o.pos.size() != 2) throw std::runtime_error("usage: test-attn <index.json> <goldens dir> [--case tiny|long|both] [--layers 0,2,39] [--policy port|sandai|both] [--bn 32|64]");
    const std::string dir = o.pos[1], which = o.get("--case", "both");
    const int bn = o.geti("--bn", 64);
    if (which != "tiny" && which != "long" && which != "both") throw std::runtime_error("--case: tiny, long or both");
    if (bn != 32 && bn != 64) throw std::runtime_error("--bn: 32 or 64");
    Model m({o.pos[0]});
    setup_device(o, gpu);
    int rc = 0;
    for (const bool is_long : {false, true}) {
        if (which == (is_long ? "tiny" : "long")) continue;
        const std::vector<int> layers = parse_ints(o.get("--layers", is_long ? "0,2" : "0,2,39"));
        for (const std::string& pol : policies(o)) {
            const std::string file = dir + "/j3_" + (is_long ? "long_" : "") + pol + ".safetensors";
            Gold gd(file);
            std::printf("[%s, policy %s] golden %s\n", is_long ? "long" : "tiny", pol.c_str(), file.c_str());
            for (int L : layers) rc |= attn_layer(m, gd, L, std::string(is_long ? "long/" : "tiny/") + pol, bn, cap);
        }
    }
    std::printf("test-attn: %s (tolerances: rope %.0e, q/k %.0e, flash %.0e, GEMMs %.0e rel L2)\n", rc ? "OVER TOLERANCE" : "within tolerance", kTolRope, kTolPrep,
                kTolFlash, kTolGemm);
    return rc;
}
int cmd_test_attn(const Opts& o) { return on_gpus(o, [&](int g, Cap* c) { return test_attn_on(o, g, c); }); }

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
__global__ void fill_gauss_kernel(bf16* p, size_t n, uint32_t seed) {   // ~N(0, 1): sum of four uniforms
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t a = hash32(uint32_t(i) + seed * 0x9E3779B9u), b = hash32(a ^ 0x68E31DA4u);
    const float s = float(a & 0xffff) + float(a >> 16) + float(b & 0xffff) + float(b >> 16);
    p[i] = __float2bfloat16_rn((s * (1.0f / 65536.0f) - 2.0f) * 1.7320508f);
}
__global__ void fill_unit_kernel(float* p, size_t n, uint32_t seed) {   // U(-1, 1)
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p[i] = float(hash32(uint32_t(i) + seed * 0x9E3779B9u) >> 8) * (2.0f / 16777216.0f) - 1.0f;
}
// fp32 reference for a few query rows: one block per (row, head), thread d owns output channel d; keys by chunks of 128 with an online softmax
__global__ void naive_attn_kernel(const bf16* q, const bf16* k, const bf16* v, int ld, int N, const float* sinks, const int* rows, int heads, float* out) {
    __shared__ float qs[128], lg[128];
    const int row = rows[blockIdx.x], h = blockIdx.y, d = threadIdx.x;
    qs[d] = __bfloat162float(q[size_t(row) * ld + h * 128 + d]);
    float m = sinks[h], l = 1.0f, acc = 0.0f;
    for (int j0 = 0; j0 < N; j0 += 128) {
        float dot = -INFINITY;
        if (j0 + d < N) {
            dot = 0.0f;
            const bf16* kr = k + size_t(j0 + d) * ld + h * 128;
            for (int c = 0; c < 128; ++c) dot += qs[c] * __bfloat162float(kr[c]);
            dot *= 0.08838834764831845f;
        }
        lg[d] = dot;
        __syncthreads();
        float cm = -INFINITY;
        for (int i = 0; i < 128; ++i) cm = fmaxf(cm, lg[i]);
        const float mn = fmaxf(m, cm), alpha = expf(m - mn);
        acc *= alpha;
        l *= alpha;
        for (int i = 0; i < 128 && j0 + i < N; ++i) {
            const float p = expf(lg[i] - mn);
            l += p;
            acc += p * __bfloat162float(v[size_t(j0 + i) * ld + h * 128 + d]);
        }
        m = mn;
        __syncthreads();
    }
    out[(size_t(blockIdx.x) * heads + h) * 128 + d] = acc / l;
}

int cmd_bench_attn(const Opts& o) {
    const int N = o.geti("--tokens", 60000), iters = o.geti("--iters", 3), bn = o.geti("--bn", 64);
    const bool flash_only = o.geti("--flash-only", 0) != 0, check = o.geti("--check", 1) != 0;
    if (N < 1 || iters < 1 || (bn != 32 && bn != 64)) throw std::runtime_error("bench-attn: --tokens >= 1, --iters >= 1, --bn 32|64");
    setup_device(o);
    constexpr int ld = 9216, H = 24, W = 3072;
    // 3090 dense fp16/bf16 tensor peak at boost. NVIDIA lists 71 with fp32 accumulation, but this kernel (f32 accumulators) measured
    // 92 TFLOPS at ~1675 MHz, so fp32 accumulation is not half rate here: 142 is the ceiling to compare against.
    constexpr double kPeakTflops = 142.0;
    Dev<bf16> qkv(size_t(N) * ld), out(size_t(N) * W), gate(size_t(N) * H);
    Dev<float> sinks(H), rope(size_t(N) * 96), qn(128), kn(128);
    fill_gauss_kernel<<<unsigned((size_t(N) * ld + 255) / 256), 256>>>(qkv, size_t(N) * ld, 1);
    fill_gauss_kernel<<<unsigned((size_t(N) * H + 255) / 256), 256>>>(gate, size_t(N) * H, 2);
    fill_unit_kernel<<<unsigned((size_t(N) * 96 + 255) / 256), 256>>>(rope, size_t(N) * 96, 3);
    fill_unit_kernel<<<1, 128>>>(qn, 128, 4);
    fill_unit_kernel<<<1, 128>>>(kn, 128, 5);
    fill_unit_kernel<<<1, 32>>>(sinks, H, 6);
    k::ck(cudaDeviceSynchronize(), "fill");
    k::FlashArgs fa;
    fa.q = qkv; fa.k = qkv.get() + W; fa.v = qkv.get() + 2 * W; fa.ldq = fa.ldk = fa.ldv = ld;
    fa.sinks = sinks; fa.gate = gate; fa.ldg = H; fa.out = out; fa.ldo = W; fa.N = N; fa.heads = H;
    const double flops = 4.0 * double(N) * double(N) * 128.0 * H;
    Timer tm;
    std::printf("bench-attn: N=%d tokens, %d heads x 128, key tile %d, %.2f TFLOP per call (4 N^2 D heads), device now %.0f MiB\n", N, H, bn, flops * 1e-12,
                double(k::budget_used()) / (1 << 20));
    k::flash_attn(fa, bn, nullptr);   // warm-up (clocks, caches)
    k::ck(cudaDeviceSynchronize(), "flash warm-up");
    tm.start();
    for (int i = 0; i < iters; ++i) k::flash_attn(fa, bn, nullptr);
    const double fms = tm.stop_ms() / iters;
    std::printf("  flash kernel (sink + gate fused)   %9.2f ms   %6.1f TFLOPS   %5.1f%% of the %.0f TFLOPS nominal\n", fms, flops / (fms * 1e-3) * 1e-12,
                100.0 * flops / (fms * 1e-3) * 1e-12 / kPeakTflops, kPeakTflops);
    if (!flash_only) {
        k::attn_prep(qkv, ld, N, H, qn, kn, 1, nullptr, rope, nullptr);
        k::ck(cudaDeviceSynchronize(), "prep warm-up");
        tm.start();
        for (int i = 0; i < iters; ++i) k::attn_prep(qkv, ld, N, H, qn, kn, 1, nullptr, rope, nullptr);
        const double pms = tm.stop_ms() / iters;
        std::printf("  prologue (q/k RMSNorm + RoPE)      %9.2f ms\n", pms);
        std::printf("  attention per layer                %9.2f ms   (x40 layers = %.1f s per forward)\n", fms + pms, 40e-3 * (fms + pms));
    }
    if (check) {
        const int nr = std::min(N, 32);
        std::vector<int> rows(static_cast<size_t>(nr), 0);
        for (int i = 0; i < nr; ++i) rows[size_t(i)] = i == 0 ? 0 : i == 1 ? N - 1 : int((uint64_t(i) * 2654435761ull + 7) % uint64_t(N));
        Dev<int> drows = dev_from(rows);
        Dev<float> ref(size_t(nr) * H * 128);
        fa.gate = nullptr;   // the reference has no gate
        k::flash_attn(fa, bn, nullptr);
        naive_attn_kernel<<<dim3(unsigned(nr), H), 128>>>(fa.q, fa.k, fa.v, ld, N, sinks, drows, H, ref);
        k::ck(cudaDeviceSynchronize(), "naive reference");
        const std::vector<float> o_all = host_bf16(out, size_t(N) * W), r = host_f32(ref, ref.size());
        std::vector<float> got(r.size());
        for (int i = 0; i < nr; ++i)
            for (int c = 0; c < W; ++c) got[size_t(i) * W + size_t(c)] = o_all[size_t(rows[size_t(i)]) * W + size_t(c)];
        const Err e = cmp(got, r);
        show("flash vs fp32 reference, " + std::to_string(nr) + " rows x 24 heads", e);
        std::printf("bench-attn check: %s (tolerance %.0e rel L2)\n", e.rel_l2 > kTolFlash ? "OVER TOLERANCE" : "within tolerance", kTolFlash);
        return e.rel_l2 > kTolFlash ? 1 : 0;
    }
    return 0;
}

// ======================================================================================================================================
// J4: test-forward - the 40 layers, one at a time on the device (upload, compute, free), against the J0 goldens
// ======================================================================================================================================
// One layer (or the global group: adapters, rope bands) resident on the device through GpuLayer, tensors looked up by checkpoint name.  GpuLayer
// allocates outside Dev, so its bytes are charged to the budget by hand.  After the upload the layer's file pages are dropped from the page cache.
struct LinV { const int8_t* w; const float* s; int N, K; };
struct LayerView {
    const Model& m;
    std::unique_ptr<GpuLayer> g;
    std::map<std::string, const uint8_t*> p;
    size_t charged = 0;
    LayerView(const Model& m_, int layer, int device) : m(m_) {
        const size_t need = GpuLayer::padded_bytes(m, layer);
        if (k::budget_used() + need > k::budget_limit())
            throw std::runtime_error("device budget exceeded: layer " + std::to_string(layer) + " needs " + std::to_string((k::budget_used() + need) >> 20) +
                                     " MiB in all, limit " + std::to_string(k::budget_limit() >> 20) + " MiB (--budget-mib)");
        g = GpuLayer::upload(m, layer, device, 0);
        charged = need;
        k::budget_used() += charged;
        for (size_t i = 0; i < g->ids.size(); ++i) p[m.tensors[size_t(g->ids[i])].info.name] = g->base + g->offset[i];
        m.drop_cache(layer);
    }
    ~LayerView() { k::budget_used() -= charged; }
    LayerView(const LayerView&) = delete;
    LayerView& operator=(const LayerView&) = delete;
    bool has(const std::string& n) const { return p.count(n) != 0; }
    template <class T> const T* ptr(const std::string& n) const {
        auto it = p.find(n);
        if (it == p.end()) throw std::runtime_error("missing tensor " + n);
        return reinterpret_cast<const T*>(it->second);
    }
    const TensorInfo& info(const std::string& n) const { return m.tensors[size_t(m.find(n))].info; }
    int numel(const std::string& n) const {
        int64_t c = 1;
        for (int64_t d : info(n).shape) c *= d;
        return int(c);
    }
    LinV lin(const std::string& prefix) const {
        const TensorInfo& w = info(prefix + ".weight");
        if (w.dtype != DType::I8 || w.shape.size() != 2) throw std::runtime_error(prefix + ": not an int8 [N,K] weight");
        return {ptr<int8_t>(prefix + ".weight"), ptr<float>(prefix + ".weight_scale"), int(w.shape[0]), int(w.shape[1])};
    }
    // `name` (one linear) or `name.0 .. name.2` (one per modality)
    std::vector<LinV> lins(const std::string& name, bool per_modality) const {
        std::vector<LinV> v;
        for (int mo = 0; mo < (per_modality ? 3 : 1); ++mo) v.push_back(lin(per_modality ? name + "." + std::to_string(mo) : name));
        return v;
    }
};

void dense_segv(DenseScratch& sc, const std::vector<LinV>& lins, const std::vector<Seg>& segs, const bf16* x, bf16* y) {
    for (const Seg& s : segs) {
        const LinV& l = lins[lins.size() == 1 ? 0 : size_t(s.mod)];
        dense_raw(sc, l.w, l.s, l.N, l.K, x + size_t(s.row0) * l.K, s.n, y + size_t(s.row0) * l.N);
    }
}

// Every intermediate of a layer has its own buffer, sized for N tokens (shortcut: ~400 KB per token, fine for the tiny case; at N = 60000 share them and
// chunk the MoE, J5).
struct Fwd {
    int N = 0;
    std::vector<Seg> segs;
    Dev<int32_t> dmod, idx;
    Dev<float> rope, coef, probs, time, tnorm;
    Dev<bf16> u, h, g, qkv, gated, attn_o, up, act, mlp_o, moe_in, routed, moe_o, x1, x2, a1, a2, y1, y2, ysum;
    DenseScratch sc;
    k::MoeWork moe;
    void alloc(const std::vector<int64_t>& modality) {
        N = int(modality.size());
        segs = segments(modality);
        const size_t n = size_t(N);
        dmod = dev_from(std::vector<int32_t>(modality.begin(), modality.end()));
        rope.alloc(n * 96); coef.alloc(n * 24); probs.alloc(n * 12 * 6); idx.alloc(n * 12 * 6); time.alloc(n * 64);
        for (Dev<bf16>* b : {&u, &h, &attn_o, &gated, &mlp_o, &moe_in, &routed, &moe_o, &y1, &y2, &ysum}) b->alloc(n * 3072);
        g.alloc(n * 24); qkv.alloc(n * 9216); up.alloc(n * 16384); act.alloc(n * 8192);
        for (Dev<bf16>* b : {&x1, &x2}) b->alloc(n * 2560);
        for (Dev<bf16>* b : {&a1, &a2}) b->alloc(n * 1280);
        moe.alloc(N, 12, 1);   // mode 1 = W8A8x2, the arithmetic standing in for the reference's W8A16 experts
    }
};

constexpr int kChunk = 2048;   // rows of the adapters' fp32 intermediate: [rows, 12288] fp32 (100 MiB), the whole [N, 12288] would be 2.9 GiB at N = 60000
const char* const kModName[3] = {"video", "audio", "text"};

// embedders (fp32, per modality) + bias, the temporal embedding over the first 64 channels, rounded to bf16 (the reference's x.to(bf16)); x [N, 12288]
void run_pre_adapter(const LayerView& gl, Fwd& f, const float* tokens, int tok_ld, const float* tnorm, bf16* x) {
    k::time_embed(tnorm, f.N, f.time, nullptr);
    Dev<float> acc(size_t(std::min(f.N, kChunk)) * 12288);
    for (const Seg& s : f.segs)
        for (int r0 = 0; r0 < s.n; r0 += kChunk) {
            const int rows = std::min(kChunk, s.n - r0), row = s.row0 + r0;
            const std::string nm = std::string("pre_adapter.") + kModName[s.mod] + "_embedder.";
            k::gemm_nt(tokens + size_t(row) * tok_ld, tok_ld, gl.ptr<float>(nm + "weight"), nullptr, acc, 12288, rows, 12288, int(gl.info(nm + "weight").shape[1]), nullptr);
            k::embed_finish(acc, gl.ptr<float>(nm + "bias"), f.time.get() + size_t(row) * 64, rows, x + size_t(row) * 12288, nullptr);
        }
}

// final norm (fp32, 12288) then the fp32 linear on the 4 streams: vel [N, 64], video rows -> 48 columns, audio -> 64, text rows 0
void run_post_adapter(const LayerView& gl, Fwd& f, const bf16* x, float* vel) {
    k::ck(cudaMemset(vel, 0, size_t(f.N) * 64 * sizeof(float)), "memset velocity");
    Dev<float> hn(size_t(std::min(f.N, kChunk)) * 12288);
    for (const Seg& s : f.segs) {
        if (s.mod == 2) continue;
        const std::string wl = std::string("post_adapter.final_linear_") + kModName[s.mod] + ".weight";
        for (int r0 = 0; r0 < s.n; r0 += kChunk) {
            const int rows = std::min(kChunk, s.n - r0), row = s.row0 + r0;
            k::rmsnorm(x + size_t(row) * 12288, hn, rows, 12288, gl.ptr<float>(std::string("post_adapter.final_norm_") + kModName[s.mod] + ".weight"), 1, nullptr, nullptr);
            k::gemm_nt(hn.get(), 12288, gl.ptr<float>(wl), nullptr, vel + size_t(row) * 64, 64, rows, int(gl.info(wl).shape[0]), 12288, nullptr);
        }
    }
}

std::vector<float> host_raw(const void* d, size_t n, bool is_bf16) {
    std::vector<float> o(n);
    if (!is_bf16) { k::ck(cudaMemcpy(o.data(), d, n * 4, cudaMemcpyDeviceToHost), "D2H"); return o; }
    std::vector<uint16_t> b(n);
    k::ck(cudaMemcpy(b.data(), d, n * 2, cudaMemcpyDeviceToHost), "D2H");
    for (size_t i = 0; i < n; ++i) o[i] = bf2f(b[i]);
    return o;
}
using TapFn = std::function<void(const char*, const void*, size_t, bool)>;   // name, device pointer, element count, is bf16

// One layer on the stream x [N, 12288] (in place): mHC -> attention -> mHC -> dense MLP or MoE -> mHC.  The J2 / J3 kernels, wired the way
// tools/magi2_ref/model.py layer_forward does.  `tap` (optional) sees the mHC coefficients and the intermediate streams.
void run_layer(const LayerView& lv, int L, Fwd& f, bf16* x, const TapFn& tap) {
    const int N = f.N;
    const std::string P = "block.layers." + std::to_string(L) + ".";
    const bool mm = lv.has(P + "attention.linear_qkv.0.weight"), moe = lv.has(P + "mlp.moe_mlp.router.weight");
    auto F = [&](const std::string& n) { return lv.ptr<float>(P + n); };
    auto nmod = [&](const std::string& n, int D) { return lv.numel(P + n) / D; };
    auto mhc = [&](const char* br) {   // coefficients of the branch and its input u [N, 3072]
        k::MhcW w;
        const std::string b = br;
        w.norm = F("mhc_norm.weight"); w.nmod = nmod("mhc_norm.weight", 12288); w.phi = F("mhc_phi_fused_" + b);
        w.a_pre = F("mhc_alpha_pre_" + b); w.a_post = F("mhc_alpha_post_" + b); w.a_res = F("mhc_alpha_res_" + b);
        w.b_pre = F("mhc_bias_pre_" + b); w.b_post = F("mhc_bias_post_" + b); w.b_res = F("mhc_bias_res_" + b);
        k::mhc_coef(x, w, f.dmod, N, f.coef, nullptr);
        k::mhc_pre(x, f.coef, N, f.u, nullptr);
    };

    // ---- attention branch (J3 kernels; linear_g is the small bf16 GEMM)
    mhc("attn");
    if (tap) { tap("mhc_attn", f.coef, size_t(N) * 24, false); tap("attn_in", f.u, size_t(N) * 3072, true); }
    k::rmsnorm(f.u, f.h, N, 3072, F("attention.pre_norm.weight"), nmod("attention.pre_norm.weight", 3072), f.dmod, nullptr);
    for (const Seg& s : f.segs) {
        const std::string gw = P + "attention.linear_g." + (mm ? std::to_string(s.mod) + "." : "") + "weight";
        k::gemm_nt(f.h.get() + size_t(s.row0) * 3072, 3072, lv.ptr<bf16>(gw), nullptr, f.g.get() + size_t(s.row0) * 24, 24, s.n, 24, 3072, nullptr);
    }
    dense_segv(f.sc, lv.lins(P + "attention.linear_qkv", mm), f.segs, f.h, f.qkv);
    k::attn_prep(f.qkv, 9216, N, 24, F("attention.q_norm.weight"), F("attention.k_norm.weight"), nmod("attention.q_norm.weight", 128), f.dmod, f.rope, nullptr);
    k::FlashArgs fa;
    fa.q = f.qkv; fa.k = f.qkv.get() + 3072; fa.v = f.qkv.get() + 6144; fa.ldq = fa.ldk = fa.ldv = 9216;
    fa.sinks = F("attention.sinks"); fa.gate = f.g; fa.ldg = 24; fa.out = f.gated; fa.ldo = 3072; fa.N = N; fa.heads = 24;
    k::flash_attn(fa, 64, nullptr);
    dense_segv(f.sc, lv.lins(P + "attention.linear_proj", mm), f.segs, f.gated, f.attn_o);
    k::mhc_connect(x, f.attn_o, f.coef, N, nullptr);
    if (tap) tap("s2", x, size_t(N) * 12288, true);

    // ---- MLP branch (J2 kernels): dense (layers 0, 1, 38, 39) or MoE, as test-mlp / test-moe
    mhc("mlp");
    if (tap) { tap("mhc_mlp", f.coef, size_t(N) * 24, false); tap("mlp_in", f.u, size_t(N) * 3072, true); }
    k::rmsnorm(f.u, f.h, N, 3072, F("mlp.pre_norm.weight"), nmod("mlp.pre_norm.weight", 3072), f.dmod, nullptr);
    if (!moe) {
        dense_segv(f.sc, lv.lins(P + "mlp.up_gate_proj", true), f.segs, f.h, f.up);
        k::swiglu7(f.up.get(), f.act.get(), N, 8192, 16384, 0, 8192, nullptr);
        dense_segv(f.sc, lv.lins(P + "mlp.down_proj", true), f.segs, f.act, f.mlp_o);
    } else {
        constexpr int H = 12, E = H * k::kPerHead;
        dense_segv(f.sc, lv.lins(P + "mlp.split_linear", false), f.segs, f.h, f.moe_in);
        k::route(f.moe_in, F("mlp.moe_mlp.router.weight"), F("mlp.moe_mlp.router.bias"), N, H, 4.9f, f.idx, f.probs, nullptr, nullptr);
        const std::string R = P + "mlp.moe_mlp.";   // the whole bank is resident: pointer tables into the layer's allocation
        const int8_t *gw = lv.ptr<int8_t>(R + "gate_proj.weight"), *uw = lv.ptr<int8_t>(R + "up_proj.weight"), *dw = lv.ptr<int8_t>(R + "down_proj.weight");
        const float *gs = lv.ptr<float>(R + "gate_proj.weight_scale"), *us = lv.ptr<float>(R + "up_proj.weight_scale"), *ds = lv.ptr<float>(R + "down_proj.weight_scale");
        std::vector<const int8_t*> pg(E), pu(E), pd(E);
        std::vector<const float*> sg(E), su(E), sd(E);
        for (size_t e = 0; e < size_t(E); ++e) {
            pg[e] = gw + e * k::kExpertHid * k::kExpertIn; pu[e] = uw + e * k::kExpertHid * k::kExpertIn; pd[e] = dw + e * k::kExpertIn * k::kExpertHid;
            sg[e] = gs + e * k::kExpertHid; su[e] = us + e * k::kExpertHid; sd[e] = ds + e * k::kExpertIn;
        }
        Dev<const int8_t*> tg = dev_from(pg), tu = dev_from(pu), td = dev_from(pd);
        Dev<const float*> tgs = dev_from(sg), tus = dev_from(su), tds = dev_from(sd);
        const k::MoeBank bank = {tg.get(), tgs.get(), tu.get(), tus.get(), td.get(), tds.get()};
        k::moe_routed(f.moe_in, f.idx, f.probs, N, H, bank, f.moe, 0, H, f.routed, nullptr);
        dense_segv(f.sc, lv.lins(P + "mlp.merge_linear", false), f.segs, f.routed, f.moe_o);
        dense_segv(f.sc, lv.lins(P + "mlp.shared_expert_fc1", false), f.segs, f.h, f.x1);
        dense_segv(f.sc, lv.lins(P + "mlp.modality_specific_shared_expert_fc1", true), f.segs, f.h, f.x2);
        k::swiglu7(f.x1.get(), f.a1.get(), N, 1280, 2560, 0, 1280, nullptr);
        k::swiglu7(f.x2.get(), f.a2.get(), N, 1280, 2560, 0, 1280, nullptr);
        dense_segv(f.sc, lv.lins(P + "mlp.shared_expert_fc2", false), f.segs, f.a1, f.y1);
        dense_segv(f.sc, lv.lins(P + "mlp.modality_specific_shared_expert_fc2", true), f.segs, f.a2, f.y2);
        k::add_bf16(f.y1, f.y2, f.ysum, size_t(N) * 3072, nullptr);
        k::add_bf16(f.moe_o, f.ysum, f.mlp_o, size_t(N) * 3072, nullptr);
        k::ck(cudaDeviceSynchronize(), "moe layer");   // the pointer tables above die with this scope
    }
    k::mhc_connect(x, f.mlp_o, f.coef, N, nullptr);
}

// Tolerances (rel L2) and why.
//  - one layer on the golden input (a): every J2 / J3 piece is within ~1e-3 of the `port` goldens (dense MLP 0 .. 3e-5, MoE branch 2.7e-3 with the golden routing,
//    the W8A8x2 experts standing in for W8A16, flash a few 1e-3 on its branch); a routing flip (one (token, head) in 588 on some layers) adds ~1e-2 on the MoE branch
//    only, diluted in the 4-stream output.  But the layer amplifies its own branch errors: the noise model below already moves layer 0 by 1.1e-2 on one
//    layer (chain_noise[0]), and the GPU measured 1.14e-2 there with exact mHC taps.  2e-2 (the J2 gate), still far under the 2e-1 of a wrong mHC / norm / weight.
//  - the chain (b) against the `port` chain: bf16 noise is amplified by the 40 layers (J0: 0.1 on the stream with two correct implementations), so the bound comes
//    from the noise itself: j4_port.safetensors `chain_tol` / `vel_tol` = 2 x the worst divergence of 3 chains perturbed by a 3e-3 relative noise on every branch
//    output (make_goldens_j4.py).  A C++ chain that stays under it behaves like a perturbed copy of the reference, a wrong layer shows up at once.
//  - input adapter: fp32 GEMM in another summation order, then bf16: a handful of 1-ulp flips -> 1e-3.  Output adapter: fp32 on a bf16 input: 1e-4.
//  - time embedding: the angle is t * 1000 * freq ~ 731 * freq, so a 1-ulp difference of exp() between torch and CUDA (6e-8 on freq) moves the angle by ~4e-5 (measured
//    on a numpy transcription: 2.8e-5 max abs); 1e-4 rel L2.
constexpr double kTolLayer = 2e-2, kTolPre = 1e-3, kTolPost = 1e-4, kTolTime = 1e-4;

bool parse_range(const std::string& s, int& a, int& b) {
    const size_t p = s.find("..");
    a = std::atoi(s.c_str());
    b = p == std::string::npos ? a : std::atoi(s.c_str() + p + 2);
    return a >= 0 && a <= b && b <= 39;
}

int test_forward_on(const Opts& o0, int gpu, Cap* cap) {
    if (o0.pos.size() != 2) throw std::runtime_error("usage: test-forward <index.json> <goldens dir> [--layers a..b]");
    Opts o = o0;
    if (!o.kv.count("--budget-mib")) o.kv["--budget-mib"] = "4096";   // one MoE layer is ~3.1 GiB
    int la = 0, lb = 39;
    if (!parse_range(o.get("--layers", "0..39"), la, lb)) throw std::runtime_error("--layers: a..b with 0 <= a <= b <= 39");
    const std::string dir = o.pos[1];
    const int dev = gpu >= 0 ? gpu : o.geti("--gpu", 0);
    const std::string tag = gpu >= 0 ? "[gpu " + std::to_string(gpu) + "] " : "";
    Model m({o.pos[0]});
    Gold inputs(dir + "/inputs.safetensors"), fwd(dir + "/forward_port.safetensors"), j4(dir + "/j4_port.safetensors");
    if (!j4.has("chain_tol")) throw std::runtime_error("j4_port.safetensors has no chain_tol: run make_goldens_j4.py without --skip-noise");
    setup_device(o, gpu);
    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    const auto t_start = Clock::now();
    double t_weights = 0;
    uint64_t bytes_read = 0;
    int rc = 0;
    auto gate = [&](const std::string& what, const Err& e, double tol) {
        std::printf("%s", tag.c_str());
        show(what, e);
        if (e.rel_l2 > tol) { std::printf("%s      ^ OVER TOLERANCE %.1e\n", tag.c_str(), tol); rc = 1; }
    };

    Fwd f;
    f.alloc(inputs.i64("modality"));
    const int N = f.N, tok_ld = int(inputs.shape("tokens")[1]);
    std::printf("%sforward on %d tokens (%zu modality segments), layers %d..%d, port goldens\n", tag.c_str(), N, f.segs.size(), la, lb);
    const std::vector<float> chain_tol = j4.f32("chain_tol");

    // ---- adapters in, and the RoPE table
    Dev<bf16> x_chain(size_t(N) * 12288), x_imp(size_t(N) * 12288);
    {
        const auto t0 = Clock::now();
        LayerView gl(m, kNoLayer, dev);
        t_weights += secs(t0, Clock::now());
        bytes_read += m.layer_bytes(kNoLayer);
        Dev<float> tokens = dev_from(inputs.f32("tokens")), coords = dev_from(inputs.f32("coords"));
        const float tn = float(inputs.i64("t_int")[0]) / 1000.0f;   // the sampler's t / 1000 in fp32; 0 for text
        std::vector<float> th(static_cast<size_t>(N));
        std::vector<int64_t> mod = inputs.i64("modality");
        for (size_t i = 0; i < th.size(); ++i) th[i] = mod[i] < 2 ? tn : 0.0f;
        f.tnorm = dev_from(th);
        run_pre_adapter(gl, f, tokens, tok_ld, f.tnorm, x_chain);
        k::rope_table(coords, gl.ptr<float>("pre_adapter.rope.bands"), N, f.rope, nullptr);
        k::ck(cudaDeviceSynchronize(), "adapters");
        gate("time embedding vs inputs.time_emb", cmp(host_f32(f.time, size_t(N) * 64), inputs.f32("time_emb")), kTolTime);
        gate("rope table vs forward.rope", cmp(host_f32(f.rope, size_t(N) * 96), fwd.f32("rope")), 1e-5);
        gate("pre-adapter output vs forward.x_in", cmp(host_bf16(x_chain, size_t(N) * 12288), fwd.f32("x_in")), kTolPre);
        if (la > 0) x_chain.up(to_bf16_bits(fwd.f32("layer" + std::to_string(la - 1) + "_out")).data(), size_t(N) * 12288);   // a partial run starts from the golden stream

        // ---- the layers: (a) on the golden input of the layer, (b) chained on my own output
        Dev<float> vel(size_t(N) * 64);
        const std::vector<float> vel_gold = fwd.f32("velocity");
        for (int L = la; L <= lb; ++L) {
            const auto tw = Clock::now();
            LayerView lv(m, L, dev);
            t_weights += secs(tw, Clock::now());
            bytes_read += m.layer_bytes(L);
            const std::string key = "layer" + std::to_string(L);
            x_imp.up(to_bf16_bits(fwd.f32(L == 0 ? "x_in" : "layer" + std::to_string(L - 1) + "_out")).data(), size_t(N) * 12288);
            const TapFn tap = [&](const char* nm, const void* d, size_t n, bool is_bf16) {
                if (!j4.has(key + "_" + nm)) return;
                std::printf("%s      tap %-9s", tag.c_str(), nm);
                show("", cmp(host_raw(d, n, is_bf16), j4.f32(key + "_" + nm)));
            };
            run_layer(lv, L, f, x_imp, tap);
            const std::vector<float> gold = fwd.f32(key + "_out");
            gate(key + " (a) golden input", cmp(host_bf16(x_imp, size_t(N) * 12288), gold), kTolLayer);
            run_layer(lv, L, f, x_chain, nullptr);
            const std::vector<float> chain = host_bf16(x_chain, size_t(N) * 12288);
            gate(key + " (b) chained", cmp(chain, gold), chain_tol[size_t(L)]);
            if (cap) cap->push_back(chain);
        }

        // ---- adapter out
        if (lb == 39) {
            x_imp.up(to_bf16_bits(fwd.f32("layer39_out")).data(), size_t(N) * 12288);
            run_post_adapter(gl, f, x_imp, vel);
            gate("post-adapter on golden layer39_out vs velocity", cmp(host_f32(vel, size_t(N) * 64), vel_gold), kTolPost);
            run_post_adapter(gl, f, x_chain, vel);
            const std::vector<float> v = host_f32(vel, size_t(N) * 64);
            gate("velocity of the chain (b) vs forward.velocity", cmp(v, vel_gold), double(j4.f32("vel_tol")[0]));
            if (cap) cap->push_back(v);
        }
    }
    const double total = secs(t_start, Clock::now());
    std::printf("%stest-forward: %s; total %.1f s, weights (read + upload) %.1f s = %.2f GB at %.2f GB/s, the rest %.1f s (not a benchmark: tiny sequence, "
                "each layer computed twice, comparisons included)\n",
                tag.c_str(), rc ? "OVER TOLERANCE" : "within tolerance", total, t_weights, double(bytes_read) * 1e-9, double(bytes_read) * 1e-9 / std::max(t_weights, 1e-9),
                total - t_weights);
    return rc;
}
int cmd_test_forward(const Opts& o) { return on_gpus(o, [&](int g, Cap* c) { return test_forward_on(o, g, c); }); }

}  // namespace

bool is_ops_command(const std::string& c) {
    return c == "test-ops" || c == "test-mlp" || c == "test-moe" || c == "bench-gemm" || c == "bench-moe" || c == "bench-mma" || c == "bench-quant" || c == "test-attn" || c == "bench-attn" || c == "test-forward";
}

int run_ops_command(const std::vector<std::string>& args) {
    const Opts o = parse(args);
    const std::string& c = args[0];
    if (c == "test-ops") return cmd_test_ops(o);
    if (c == "test-mlp") return cmd_test_mlp(o);
    if (c == "test-moe") return cmd_test_moe(o);
    if (c == "bench-gemm") return cmd_bench_gemm(o);
    if (c == "bench-moe") return cmd_bench_moe(o);
    if (c == "bench-mma") return cmd_bench_mma(o);
    if (c == "bench-quant") return cmd_bench_quant(o);
    if (c == "test-attn") return cmd_test_attn(o);
    if (c == "bench-attn") return cmd_bench_attn(o);
    if (c == "test-forward") return cmd_test_forward(o);
    throw std::runtime_error("unknown command " + c);
}

}  // namespace magi2
