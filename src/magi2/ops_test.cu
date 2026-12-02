// src/magi2/ops_test.cu - strata-magi2 J2 subcommands: parity tests against the PyTorch goldens (tools/magi2_ref) and micro-benchmarks.
//
//   strata-magi2 test-ops   <goldens/ops.safetensors>                       [--gpu K] [--budget-mib M]
//   strata-magi2 test-mlp   <index.json> <goldens dir> --layer 0|1|38|39     [--policy port|sandai|both] [--gpu K] [--budget-mib M]
//   strata-magi2 test-moe   <index.json> <goldens dir> --layer 2..37         [--policy ...] [--heads-per-pass P | --full-bank 1] [--gpu K] [--budget-mib M]
//   strata-magi2 bench-gemm [--rows M] [--iters I] [--gpu K] [--budget-mib M]
//   strata-magi2 bench-moe  [--tokens N] [--iters I] [--gpu K] [--budget-mib M]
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
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels.cuh"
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

void setup_device(const Opts& o) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) throw std::runtime_error("no CUDA device");
    const int dev = o.geti("--gpu", 0);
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
void dense(DenseScratch& sc, const DLin& l, const bf16* x, int rows, bf16* y) {
    sc.need(size_t(rows), size_t(l.K));
    k::rot_quant(x, sc.aq, sc.as, nullptr, rows, l.K, Flavor::Port, 1, nullptr);
    k::DenseGemm g;
    g.A = sc.aq; g.sx = sc.as; g.planes = 1; g.W = l.w; g.sw = l.s; g.M = rows; g.N = l.N; g.K = l.K; g.out = y; g.out_f32 = false;
    k::gemm_s8(g, nullptr);
}
// one linear per modality (3) or a single one; x [rows, K] -> y [rows, N]
void dense_seg(DenseScratch& sc, const std::vector<const DLin*>& lins, const std::vector<Seg>& segs, const bf16* x, bf16* y) {
    for (const Seg& s : segs) {
        const DLin& l = *lins[lins.size() == 1 ? 0 : size_t(s.mod)];
        dense(sc, l, x + size_t(s.row0) * l.K, s.n, y + size_t(s.row0) * l.N);
    }
}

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

int cmd_test_mlp(const Opts& o) {
    if (o.pos.size() != 2) throw std::runtime_error("usage: test-mlp <index.json> <goldens dir> --layer N");
    const int L = o.geti("--layer", 0);
    const std::string dir = o.pos[1];
    Model m({o.pos[0]});
    Gold inputs(dir + "/inputs.safetensors");
    const std::vector<Seg> segs = segments(inputs.i64("modality"));
    setup_device(o);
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
        Err e = cmp(host_bf16(y, size_t(N) * down[0].N), fwd.f32(key + "_mlp_out"));
        show(key + "_mlp_out", e);
        if (e.rel_l2 > 2e-2) rc = 1;
    }
    std::printf("test-mlp: %s (tolerance 2e-2 rel L2)\n", rc ? "OVER TOLERANCE" : "within tolerance");
    return rc;
}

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

int cmd_test_moe(const Opts& o) {
    if (o.pos.size() != 2) throw std::runtime_error("usage: test-moe <index.json> <goldens dir> --layer N");
    const bool full = o.geti("--full-bank", 0) != 0;   // upload all 256 experts of every head (needs --budget-mib ~5000) instead of the routed ones
    constexpr int H = 12, D = 3072;
    const int L = o.geti("--layer", 2), hpp = full ? H : std::max(1, o.geti("--heads-per-pass", 2));
    const std::string dir = o.pos[1], key = "layer" + std::to_string(L);
    Model m({o.pos[0]});
    Gold inputs(dir + "/inputs.safetensors");
    const std::vector<Seg> segs = segments(inputs.i64("modality"));
    setup_device(o);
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
            Err e = cmp(host_bf16(mlp, size_t(N) * D), gold_out);
            show(std::string(key) + "_mlp_out " + runs[r].name, e);
            if (runs[r].golden_routing && runs[r].mode == 1 && e.rel_l2 > 2e-2) rc = 1;
        }
    }
    std::printf("test-moe: %s (gate: W8A8x2 with the golden routing within 2e-2 rel L2 of the golden MoE output)\n", rc ? "OVER TOLERANCE" : "within tolerance");
    return rc;
}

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

int cmd_bench_gemm(const Opts& o) {
    const int M = o.geti("--rows", 8192), iters = o.geti("--iters", 20);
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
        Dev<int8_t> A(size_t(M) * s.K), W(size_t(s.N) * s.K);
        Dev<float> sx(M), sw(s.N);
        Dev<bf16> out(size_t(M) * s.N);
        fill_random_i8(A, 1); fill_random_i8(W, 2);
        sx.up(std::vector<float>(M, 1e-3f).data(), M);
        sw.up(std::vector<float>(s.N, 1e-3f).data(), s.N);
        k::DenseGemm d;
        d.A = A; d.sx = sx; d.W = W; d.sw = sw; d.M = M; d.N = s.N; d.K = s.K; d.out = out;
        for (int i = 0; i < 3; ++i) k::gemm_s8(d, nullptr);
        tm.start();
        for (int i = 0; i < iters; ++i) k::gemm_s8(d, nullptr);
        const double ms = tm.stop_ms() / iters, tops = 2.0 * M * s.N * double(s.K) / (ms * 1e-3) / 1e12;
        // the activation side: bf16 [M, K] -> rotated, quantized
        Dev<bf16> xb(size_t(M) * s.K);
        xb.zero();
        for (int i = 0; i < 3; ++i) k::rot_quant(xb.get(), A, sx, nullptr, M, s.K, Flavor::Port, 1, nullptr);
        tm.start();
        for (int i = 0; i < iters; ++i) k::rot_quant(xb.get(), A, sx, nullptr, M, s.K, Flavor::Port, 1, nullptr);
        const double qms = tm.stop_ms() / iters;
        std::printf("  %-30s %9.3f %9.1f %9.1f%% %9.3f | %12.1f %12.1f\n", s.name, ms, tops, 100.0 * tops / kPeakTops, qms, ms * kN / M, qms * kN / M);
    }
    return 0;
}

int cmd_bench_moe(const Opts& o) {
    const int nc = o.geti("--tokens", 8192), iters = o.geti("--iters", 5);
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
    for (int t = 0; t < nc; ++t) {
        std::set<int> s;
        while (s.size() < size_t(k::kTopK)) s.insert(int(rng() % E));
        int kk = 0;
        for (int e : s) idx[size_t(t) * k::kTopK + size_t(kk++)] = e;
    }
    std::vector<float> xv(size_t(nc) * 256);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : xv) v = nd(rng);
    Dev<int32_t> idx_d = dev_from(idx);
    Dev<float> pr = dev_from(std::vector<float>(idx.size(), 0.8f));
    Dev<bf16> xh = dev_bf16(xv), out(size_t(nc) * 256);
    const double R = double(nc) * k::kTopK;
    std::printf("bench-moe: ONE head (256 experts, random distinct top-6 per token, uniform), %d tokens = %.0f expert rows per call (avg %.0f rows per expert; the real N=60000 gives ~1400)\n",
                nc, R, R / E);
    std::printf("  executed int8 TOPS count both planes in W8A8x2; peak reference %.0f TOPS\n", kPeakTops);
    for (int mode : {0, 1}) {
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
    }
    return 0;
}

}  // namespace

bool is_ops_command(const std::string& c) {
    return c == "test-ops" || c == "test-mlp" || c == "test-moe" || c == "bench-gemm" || c == "bench-moe";
}

int run_ops_command(const std::vector<std::string>& args) {
    const Opts o = parse(args);
    const std::string& c = args[0];
    if (c == "test-ops") return cmd_test_ops(o);
    if (c == "test-mlp") return cmd_test_mlp(o);
    if (c == "test-moe") return cmd_test_moe(o);
    if (c == "bench-gemm") return cmd_bench_gemm(o);
    if (c == "bench-moe") return cmd_bench_moe(o);
    throw std::runtime_error("unknown command " + c);
}

}  // namespace magi2
