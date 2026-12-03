// src/magi2/ops_test.cu - strata-magi2 J2 subcommands: parity tests against the PyTorch goldens (tools/magi2_ref) and micro-benchmarks.
//
//   strata-magi2 test-ops   <goldens/ops.safetensors>                       [--gpu K] [--budget-mib M]
//   strata-magi2 test-mlp   <index.json> <goldens dir> --layer 0|1|38|39     [--policy port|sandai|both] [--gpu K] [--budget-mib M]
//   strata-magi2 test-moe   <index.json> <goldens dir> --layer 2..37         [--policy ...] [--heads-per-pass P | --full-bank 1] [--gpu K] [--budget-mib M]
//   strata-magi2 bench-gemm [--rows M] [--iters I] [--gpu K] [--budget-mib M]
//   strata-magi2 bench-moe  [--tokens N] [--iters I] [--gpu K] [--budget-mib M]
//   strata-magi2 test-attn  <index.json> <goldens dir> [--case tiny|long|both] [--layers 0,2,39] [--policy port|sandai|both] [--bn 32|64] [--attn bf16|int8]   (both kernels without --attn)
//                           [--gpu K | --gpus 0,1] [--budget-mib M]
//   strata-magi2 bench-attn [--tokens N] [--iters I] [--bn 32|64] [--attn bf16|int8] [--flash-only 1] [--check 1] [--gpu K] [--budget-mib M]   (N = 60000 needs --budget-mib 1700, 2300 with int8; both kernels without --attn)
//   strata-magi2 test-forward <index.json> <goldens dir> [--layers a..b] [--attn bf16|int8] [--gpu K | --gpus 0,1] [--budget-mib M]   (J4: default 0..39, budget 4096, attention bf16)
//   strata-magi2 test-step  <index.json> <goldens dir> [--layers a..b] [--gpus 0,1] [--block B] [--ring R] [--read-block-mib M] [--read-threads T] [--budget-mib M]
//                           [--host-only 1]   (the CFG + sampler glue alone, on the goldens' velocities: no GPU, no weights)
//                           [--steps S]   (the same step S times: the later ones read the experts from the VRAM / RAM tiers, see below)
//   --attn bf16|int8 (test-step, bench-step, generate; default bf16): the attention kernel of every layer; int8 = SageAttention-style Q K^T on the int8 tensor cores, ~375 MB of scratch per card at 60 k tokens
//   J5 tiers (test-step, bench-step, generate): the non-expert weights of the 40 layers (~5.6 GB) stay in VRAM on both cards; the routed experts (110 GB) are placed by heat, the same on both cards:
//                           [--vram-experts F]   share of what is free in VRAM (once the buffers are allocated, minus the reserve) given to resident experts (default 1)
//                           [--reserve-mib M]    VRAM kept free for the rest (default 600)
//                           [--ram-floor-gb G] [--ram-gb G]   pinned RAM cache of the experts that are not in VRAM: MemAvailable - floor (default 8 GiB), at most G GiB when --ram-gb is given
//                           [--expert-profile <file>] [--profile-readonly 1]   heat of every expert (u32 counts, 36 layers x 3072; read at the start, routing counts added and written back at the end)
//   strata-magi2 bench-step <index.json> [--tokens N] [--video T,H,W] [--audio A] [--uncond-text U] [--steps S] [--layers a..b] [--gpus 0,1] [--block B] [--ring R]
//                           [--read-block-mib M] [--read-threads T] [--timing 0|1] [--budget-mib M]   (J5: layers streamed from the disk, CFG on two cards; budget 20000)
//   strata-magi2 generate   <index.json> <embeddings.safetensors> --out <latents.safetensors> [--seed 42] [--steps 100] [--width 896] [--height 512] [--seconds 10]
//                           [--gpus 0,1] [--block B] [--ring R] [--read-block-mib M] [--read-threads T] [--timing 0|1] [--budget-mib M]
//                           [--prepare-only <inputs.safetensors>]   (J6: the whole preview clip, no refiner; the latents' noise and the coordinates alone, no CUDA call)
//                           embeddings: `cond` [Lc, 5120], `uncond` [Lu, 5120] (bf16 or fp32), optional `lens` [2] (tools/magi2_run/text_encoder.py).
//                           out: `video` [48, T, H, W] and `audio` [A, 64], fp32, the latents of the last step (what decode.py reads).
//
// Every command allocates through magi2::k::Dev, which refuses to go past --budget-mib (default 900): the GPUs are shared.
// test-mlp / test-moe read, next to the J0 goldens, `j2_<policy>.safetensors` (tools/magi2_ref/make_goldens_j2.py): the input of the MLP
// branch (`layerN_mlp_h`, after pre_norm) and some intermediate taps.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu.hpp"
#include "kernels.cuh"
#include "lt_bench.hpp"
#include "ops_cli.hpp"
#include "sampler.hpp"
#include "stream.hpp"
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
    double getd(const std::string& k, double d) const { auto it = kv.find(k); return it == kv.end() ? d : std::atof(it->second.c_str()); }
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
// The int8 kernel (--attn int8) quantizes Q (32-row groups) and K (64-row tiles) to 8 bits after smoothing K: per element the step is absmax / 127 (~0.03 sigma on
// gaussian data), a logit (q.k / sqrt(128)) is off by ~0.012 sigma_q sigma_k, random, so the softmax weights are off by that fraction and the output by about the same, a few 1e-2 at
// worst on peaky rows or channels with outliers; P is rounded to bf16 as before.  Expected 1e-2 .. 4e-2 rel L2, 6e-2 leaves a bit more and still catches a wrong sink correction,
// scale or fragment (those give O(0.1 .. 1)).  To be tightened once measured.
constexpr double kTolRope = 1e-5, kTolPrep = 2e-3, kTolFlash = 1e-2, kTolInt8 = 6e-2, kTolGemm = 2e-2;

// --attn bf16|int8 for the step commands and test-forward: the J3 attention of run_layer
bool attn_is_int8(const Opts& o, const char* dflt) {
    const std::string v = o.get("--attn", dflt);
    if (v != "bf16" && v != "int8") throw std::runtime_error("--attn: bf16 or int8");
    return v == "int8";
}
// test-attn / bench-attn: both kernels when --attn is absent (false = bf16, true = int8)
std::vector<bool> attn_modes(const Opts& o) {
    if (!o.kv.count("--attn")) return {false, true};
    return {attn_is_int8(o, "int8")};
}
// one attention call of either kind; sc: the scratch of the int8 one (flash_int8_scratch_bytes)
void flash_run(const k::FlashArgs& fa, bool int8, int bn, Dev<uint8_t>& sc) {
    if (!int8) { k::flash_attn(fa, bn, nullptr); return; }
    const size_t need = k::flash_int8_scratch_bytes(fa.N, fa.heads);
    if (sc.size() < need) sc.alloc(need);
    k::flash_attn_int8(fa, sc, sc.size(), nullptr);
}

int attn_layer(const Model& m, const Gold& gd, int L, const std::string& label, int bn, const std::vector<bool>& modes, Cap* cap) {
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
    const std::vector<float> core_g = gd.f32(key + "core");
    Dev<uint8_t> i8sc;
    std::vector<std::vector<float>> core_hs;   // per mode, for the capture of the chain below
    for (const bool i8 : modes) {
        const std::string kn = i8 ? "int8" : "bf16";
        const double tol = i8 ? kTolInt8 : kTolFlash;
        fa.sinks = w.sinks; fa.gate = nullptr; fa.out = core;
        flash_run(fa, i8, bn, i8sc);
        k::ck(cudaDeviceSynchronize(), "flash_attn");
        core_hs.push_back(host_bf16(core, size_t(N) * W));
        chk(("flash core (before gate), " + kn).c_str(), cmp(core_hs.back(), core_g), tol);
        {   // is the golden sensitive to the sink?  the same kernel without it must be far away
            fa.sinks = nullptr; fa.out = alt;
            flash_run(fa, i8, bn, i8sc);
            k::ck(cudaDeviceSynchronize(), "flash_attn (no sink)");
            const Err e = cmp(host_bf16(alt, size_t(N) * W), core_g);
            std::printf("      (sanity, %s: without the sink the same kernel is %.2e away from the golden: that is how much the check sees the sink)\n", kn.c_str(), e.rel_l2);
            fa.sinks = w.sinks;
        }
        fa.gate = gate; fa.ldg = H; fa.out = alt;
        flash_run(fa, i8, bn, i8sc);
        k::ck(cudaDeviceSynchronize(), "flash_attn (gate)");
        chk(("flash gated, " + kn).c_str(), cmp(host_bf16(alt, size_t(N) * W), gd.f32(key + "gated")), tol);
    }
    if (modes.size() == 2) {   // the quantization alone: the int8 core against the bf16 one on the same input (modes = {bf16, int8})
        chk("flash core, int8 vs the bf16 kernel", cmp(core_hs[1], core_hs[0]), kTolInt8);
    }

    // 5. linear_proj (J2 GEMM) from the golden gated output
    {
        Dev<bf16> gg = dev_bf16(gd.f32(key + "gated")), po(size_t(N) * W);
        dense_seg(sc, projp, segs, gg, po);
        k::ck(cudaDeviceSynchronize(), "linear_proj");
        chk("linear_proj (J2 GEMM)", cmp(host_bf16(po, size_t(N) * W), gd.f32(key + "out")), kTolGemm);
    }

    // 6. the whole branch from the golden qkv: prologue (own table) -> flash + gate -> proj
    for (size_t mi = 0; mi < modes.size(); ++mi) {
        const bool i8 = modes[mi];
        const std::string kn = i8 ? "int8" : "bf16";
        const double tol = i8 ? kTolInt8 : kTolFlash;
        Dev<bf16> cb = dev_bf16(qkv_g), cg(size_t(N) * W), co(size_t(N) * W);
        k::attn_prep(cb, ld, N, H, w.qn, w.kn, w.nmod, dmod, rope, nullptr);
        k::FlashArgs c = fa;
        c.sinks = w.sinks; c.gate = gate; c.ldg = H;
        c.q = cb; c.k = cb.get() + W; c.v = cb.get() + 2 * W; c.out = cg;
        flash_run(c, i8, bn, i8sc);
        dense_seg(sc, projp, segs, cg, co);
        k::ck(cudaDeviceSynchronize(), "chain");
        const std::vector<float> gated_h = host_bf16(cg, size_t(N) * W), out_h = host_bf16(co, size_t(N) * W);
        chk(("chain: gated, " + kn).c_str(), cmp(gated_h, gd.f32(key + "gated")), tol);
        chk(("chain: attention branch output, " + kn).c_str(), cmp(out_h, gd.f32(key + "out")), i8 ? kTolInt8 : kTolGemm);
        if (cap) { cap->push_back(core_hs[mi]); cap->push_back(gated_h); cap->push_back(out_h); }
    }
    return rc;
}

int test_attn_on(const Opts& o, int gpu, Cap* cap) {
    if (o.pos.size() != 2) throw std::runtime_error("usage: test-attn <index.json> <goldens dir> [--case tiny|long|both] [--layers 0,2,39] [--policy port|sandai|both] [--bn 32|64] [--attn bf16|int8]");
    const std::string dir = o.pos[1], which = o.get("--case", "both");
    const int bn = o.geti("--bn", 64);
    const std::vector<bool> modes = attn_modes(o);   // both kernels unless --attn picks one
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
            for (int L : layers) rc |= attn_layer(m, gd, L, std::string(is_long ? "long/" : "tiny/") + pol, bn, modes, cap);
        }
    }
    std::printf("test-attn: %s (tolerances: rope %.0e, q/k %.0e, flash bf16 %.0e, flash int8 %.0e, GEMMs %.0e rel L2)\n", rc ? "OVER TOLERANCE" : "within tolerance", kTolRope, kTolPrep,
                kTolFlash, kTolInt8, kTolGemm);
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
    if (N < 1 || iters < 1 || (bn != 32 && bn != 64)) throw std::runtime_error("bench-attn: --tokens >= 1, --iters >= 1, --bn 32|64 (the bf16 kernel; the int8 one has a fixed tile of 64)");
    const std::vector<bool> modes = attn_modes(o);   // both kernels unless --attn picks one
    setup_device(o);
    constexpr int ld = 9216, H = 24, W = 3072;
    // 3090 dense fp16/bf16 tensor peak at boost. NVIDIA lists 71 with fp32 accumulation, but this kernel (f32 accumulators) measured
    // 92 TFLOPS at ~1675 MHz, so fp32 accumulation is not half rate here: 142 is the ceiling to compare against.  The int8 kernel does half of its FLOPs (S) on the int8 cores
    // (284 TOPS) and half (P V) in bf16: 1 / (0.5 / 284 + 0.5 / 142) = 189 TFLOPS equivalent if everything else were free.
    constexpr double kPeakTflops = 142.0, kPeakInt8 = 189.0;
    Dev<bf16> qkv(size_t(N) * ld), out(size_t(N) * W), gate(size_t(N) * H);
    Dev<float> sinks(H), rope(size_t(N) * 96), qn(128), kn(128);
    Dev<uint8_t> i8sc;
    for (const bool i8 : modes) if (i8) i8sc.alloc(k::flash_int8_scratch_bytes(N, H));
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
    const double flops = 4.0 * double(N) * double(N) * 128.0 * H;   // the same count for both kernels
    Timer tm;
    std::printf("bench-attn: N=%d tokens, %d heads x 128, key tile %d (bf16), %.2f TFLOP per call (4 N^2 D heads), device now %.0f MiB\n", N, H, bn, flops * 1e-12,
                double(k::budget_used()) / (1 << 20));
    std::vector<double> fms_of;   // per mode, to price the layer below
    for (const bool i8 : modes) {
        flash_run(fa, i8, bn, i8sc);   // warm-up (clocks, caches)
        k::ck(cudaDeviceSynchronize(), "flash warm-up");
        tm.start();
        for (int i = 0; i < iters; ++i) flash_run(fa, i8, bn, i8sc);
        const double fms = tm.stop_ms() / iters, peak = i8 ? kPeakInt8 : kPeakTflops;
        fms_of.push_back(fms);
        std::printf("  flash kernel %s (sink + gate fused%s)   %9.2f ms   %6.1f TFLOPS   %5.1f%% of the %.0f TFLOPS nominal\n", i8 ? "int8" : "bf16",
                    i8 ? ", with K smoothing + quantization" : "", fms, flops / (fms * 1e-3) * 1e-12, 100.0 * flops / (fms * 1e-3) * 1e-12 / peak, peak);
        if (i8) {   // what the O(N D) passes cost on their own
            tm.start();
            for (int i = 0; i < iters; ++i) k::flash_attn_int8(fa, i8sc, i8sc.size(), nullptr, true);
            std::printf("    of which K mean + Q / K quantization                  %9.2f ms\n", tm.stop_ms() / iters);
        }
    }
    if (modes.size() == 2) std::printf("  int8 / bf16 flash time: %.3f (speed-up x%.2f)\n", fms_of[1] / fms_of[0], fms_of[0] / fms_of[1]);
    if (!flash_only) {
        k::attn_prep(qkv, ld, N, H, qn, kn, 1, nullptr, rope, nullptr);
        k::ck(cudaDeviceSynchronize(), "prep warm-up");
        tm.start();
        for (int i = 0; i < iters; ++i) k::attn_prep(qkv, ld, N, H, qn, kn, 1, nullptr, rope, nullptr);
        const double pms = tm.stop_ms() / iters;
        std::printf("  prologue (q/k RMSNorm + RoPE)      %9.2f ms\n", pms);
        for (size_t i = 0; i < modes.size(); ++i)
            std::printf("  attention per layer, %s            %9.2f ms   (x40 layers = %.1f s per forward)\n", modes[i] ? "int8" : "bf16", fms_of[i] + pms, 40e-3 * (fms_of[i] + pms));
    }
    int rc = 0;
    if (check) {
        const int nr = std::min(N, 32);
        std::vector<int> rows(static_cast<size_t>(nr), 0);
        for (int i = 0; i < nr; ++i) rows[size_t(i)] = i == 0 ? 0 : i == 1 ? N - 1 : int((uint64_t(i) * 2654435761ull + 7) % uint64_t(N));
        Dev<int> drows = dev_from(rows);
        Dev<float> ref(size_t(nr) * H * 128);
        fa.gate = nullptr;   // the reference has no gate
        naive_attn_kernel<<<dim3(unsigned(nr), H), 128>>>(fa.q, fa.k, fa.v, ld, N, sinks, drows, H, ref);
        k::ck(cudaDeviceSynchronize(), "naive reference");
        const std::vector<float> r = host_f32(ref, ref.size());
        for (const bool i8 : modes) {
            flash_run(fa, i8, bn, i8sc);
            k::ck(cudaDeviceSynchronize(), "flash for the check");
            const std::vector<float> o_all = host_bf16(out, size_t(N) * W);
            std::vector<float> got(r.size());
            for (int i = 0; i < nr; ++i)
                for (int c = 0; c < W; ++c) got[size_t(i) * W + size_t(c)] = o_all[size_t(rows[size_t(i)]) * W + size_t(c)];
            const Err e = cmp(got, r);
            const double tol = i8 ? kTolInt8 : kTolFlash;
            show(std::string("flash ") + (i8 ? "int8" : "bf16") + " vs fp32 reference, " + std::to_string(nr) + " rows x 24 heads", e);
            std::printf("bench-attn check (%s): %s (tolerance %.0e rel L2)\n", i8 ? "int8" : "bf16", e.rel_l2 > tol ? "OVER TOLERANCE" : "within tolerance", tol);
            if (e.rel_l2 > tol) rc = 1;
        }
    }
    return rc;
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
    // J5: the layer already sits in a device block laid out by GpuLayer::layout (routed false: without the routed experts, which the tiers place apart): nothing is uploaded, charged or dropped here
    LayerView(const Model& m_, int layer, const uint8_t* block, bool routed = true) : m(m_) {
        std::vector<size_t> off;
        GpuLayer::layout(m, layer, off, routed);
        const std::vector<int>& ids = m.layers.at(layer);
        for (size_t i = 0; i < ids.size(); ++i) if (off[i] != kNoOffset) p[m.tensors[size_t(ids[i])].info.name] = block + off[i];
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

// The pointer tables the grouped MoE wants (one entry per expert).  They only depend on where the layer's tensors sit in the device block, so a streaming slot keeps its
// tables from one MoE layer to the next; an update is a stream-ordered copy on the null stream, after the kernels that still read the old tables.
struct MoeTab {
    Dev<const int8_t*> g, u, d;
    Dev<const float*> gs, us, ds;
    const void* sig[6] = {};
};

// J5: the routed experts of the layer being computed arrive in groups of heads (one head at a time when some of them are streamed, all the heads at once when the layer is
// resident): `bank` makes the compute stream wait, on the device, for the group's experts and gives their pointer tables, `done` says the group's kernels are queued so its
// staging buffer can be refilled.  Implemented by the card's tiers (CardExperts); run_layer only sees this.
struct HeadFeed {
    virtual ~HeadFeed() = default;
    virtual int groups() = 0;
    virtual k::MoeBank bank(int g, int& h0, int& h1) = 0;
    virtual void done(int g) = 0;
    virtual uint32_t* counts() = 0;   // [3072] routing counters of the layer, or null when no profile is kept
};

// Where the compute stream's time goes (step commands): the time between two consecutive marks is charged to the class of the later one.
enum Cat { kCatMhc = 0, kCatAttnLin, kCatFlash, kCatMlp, kCatAdapter, kCatCount };
struct Prof {
    std::vector<cudaEvent_t> ev;
    std::vector<int> cat, layer;   // class and layer of the work that ends at event i; cat -1: not counted (the start of a layer, after the wait for its weights)
    size_t n = 0;
    bool on = false;
    void init(size_t cap) {
        on = true;
        ev.assign(cap, nullptr);
        cat.assign(cap, -1);
        layer.assign(cap, -1);
        for (auto& e : ev) k::ck(cudaEventCreate(&e), "cudaEventCreate");
    }
    void mark(int c, int l) {
        if (!on || n == ev.size()) return;   // shortcut: a step with more marks than the pool (16384, ~110 per layer at 15 blocks) is timed up to there; enlarge init() if it matters
        cat[n] = c;
        layer[n] = l;
        cudaEventRecord(ev[n++], nullptr);
    }
    ~Prof() { for (auto e : ev) if (e) cudaEventDestroy(e); }
};

// The buffers of a forward on N tokens.  What lives across the whole layer (the stream x, q/k/v, the attention output, the gate, the mHC coefficients) has N rows;
// the rest (norms, MLP, MoE) works on blocks of at most B rows, so the working set stays put when N grows: ~50 KB per row of N, ~580 KB per row of block
// (+ 12 KB per row of N for the MoE input and output when the MoE runs head by head).
// B = N (the default) is the J4 layout: one block.
struct Fwd {
    int N = 0, B = 0;
    std::vector<Seg> segs;
    std::vector<std::vector<Seg>> bsegs;   // segs clipped to each block, row0 relative to the block
    Dev<int32_t> dmod, idx;
    Dev<float> rope, coef, probs, time, tnorm, chunk;
    Dev<bf16> g, qkv, gated;               // N rows
    bool int8 = false;                     // --attn int8: the attention of run_layer is flash_attn_int8, with its scratch (N rows too: int8 Q and K, ~6.3 KB per row)
    Dev<uint8_t> asc;
    Dev<bf16> u, h, attn_o, up, act, mlp_o, moe_in, routed, moe_o, x1, x2, a1, a2, y1, y2, ysum;   // B rows
    DenseScratch sc;
    k::MoeWork moe;
    Dev<int32_t> mplan;                    // moe_full: the MoE plan (slot / src / tab) of every block of the layer, ~2.4 MB per block of 4096 rows
    MoeTab mt[2];
    Prof* prof = nullptr;
    int cur_layer = -1;
    void mark(int c) { if (prof) prof->mark(c, cur_layer); }
    // moe_full: the MoE runs head by head over the whole sequence (J5 tiers), so its input, routes and output have N rows instead of B
    void alloc(const std::vector<int64_t>& modality, int block = 0, bool moe_full = false) {
        N = int(modality.size());
        B = block > 0 ? std::min(block, N) : N;
        segs = segments(modality);
        for (int r0 = 0; r0 < N; r0 += B) {
            std::vector<Seg> v;
            for (const Seg& s : segs) {
                const int lo = std::max(s.row0, r0), hi = std::min(s.row0 + s.n, r0 + B);
                if (lo < hi) v.push_back({s.mod, lo - r0, hi - lo});
            }
            bsegs.push_back(std::move(v));
        }
        const size_t n = size_t(N), b = size_t(B);
        dmod = dev_from(std::vector<int32_t>(modality.begin(), modality.end()));
        rope.alloc(n * 96); coef.alloc(n * 24); time.alloc(n * 64);
        g.alloc(n * 24); qkv.alloc(n * 9216); gated.alloc(n * 3072);
        if (int8) asc.alloc(k::flash_int8_scratch_bytes(N, 24));
        const size_t mr = moe_full ? n : b;
        probs.alloc(mr * 12 * 6); idx.alloc(mr * 12 * 6);
        for (Dev<bf16>* d : {&u, &h, &attn_o, &mlp_o, &moe_o, &y1, &y2, &ysum}) d->alloc(b * 3072);
        for (Dev<bf16>* d : {&moe_in, &routed}) d->alloc(mr * 3072);
        up.alloc(b * 16384); act.alloc(b * 8192);
        for (Dev<bf16>* d : {&x1, &x2}) d->alloc(b * 2560);
        for (Dev<bf16>* d : {&a1, &a2}) d->alloc(b * 1280);
        sc.need(b, 8192);   // the widest input of a dense linear (down_proj of the dense layers)
        moe.alloc(B, 12, 1);   // mode 1 = W8A8x2, the arithmetic standing in for the reference's W8A16 experts
        if (moe_full) mplan.alloc(size_t((N + B - 1) / B) * moe.plan_ints());
    }
};

constexpr int kChunk = 2048;   // rows of the adapters' fp32 intermediate: [rows, 12288] fp32 (100 MiB), the whole [N, 12288] would be 2.9 GiB at N = 60000
const char* const kModName[3] = {"video", "audio", "text"};

// where the input tokens of each modality live: the address of its row `row0` (first row of the modality in the sequence) and the row stride
// shortcut: one contiguous run of tokens per modality (no reference images), when the I2V image tokens come (J6) one source per segment
struct TokSrc { const float* p[3] = {}; int ld[3] = {}, row0[3] = {}; };

// embedders (fp32, per modality) + bias, the temporal embedding over the first 64 channels, rounded to bf16 (the reference's x.to(bf16)); x [N, 12288]
void run_pre_adapter(const LayerView& gl, Fwd& f, const TokSrc& tk, const float* tnorm, bf16* x) {
    k::time_embed(tnorm, f.N, f.time, nullptr);
    if (f.chunk.size() < size_t(std::min(f.N, kChunk)) * 12288) f.chunk.alloc(size_t(std::min(f.N, kChunk)) * 12288);
    for (const Seg& s : f.segs)
        for (int r0 = 0; r0 < s.n; r0 += kChunk) {
            const int rows = std::min(kChunk, s.n - r0), row = s.row0 + r0;
            const std::string nm = std::string("pre_adapter.") + kModName[s.mod] + "_embedder.";
            k::gemm_nt(tk.p[s.mod] + size_t(row - tk.row0[s.mod]) * size_t(tk.ld[s.mod]), tk.ld[s.mod], gl.ptr<float>(nm + "weight"), nullptr, f.chunk, 12288, rows, 12288,
                       int(gl.info(nm + "weight").shape[1]), nullptr);
            k::embed_finish(f.chunk, gl.ptr<float>(nm + "bias"), f.time.get() + size_t(row) * 64, rows, x + size_t(row) * 12288, nullptr);
        }
}

// final norm (fp32, 12288) then the fp32 linear on the 4 streams: vel [N, 64], video rows -> 48 columns, audio -> 64, text rows 0
void run_post_adapter(const LayerView& gl, Fwd& f, const bf16* x, float* vel) {
    k::ck(cudaMemsetAsync(vel, 0, size_t(f.N) * 64 * sizeof(float), nullptr), "memset velocity");
    if (f.chunk.size() < size_t(std::min(f.N, kChunk)) * 12288) f.chunk.alloc(size_t(std::min(f.N, kChunk)) * 12288);
    for (const Seg& s : f.segs) {
        if (s.mod == 2) continue;
        const std::string wl = std::string("post_adapter.final_linear_") + kModName[s.mod] + ".weight";
        for (int r0 = 0; r0 < s.n; r0 += kChunk) {
            const int rows = std::min(kChunk, s.n - r0), row = s.row0 + r0;
            k::rmsnorm(x + size_t(row) * 12288, f.chunk, rows, 12288, gl.ptr<float>(std::string("post_adapter.final_norm_") + kModName[s.mod] + ".weight"), 1, nullptr, nullptr);
            k::gemm_nt(f.chunk.get(), 12288, gl.ptr<float>(wl), nullptr, vel + size_t(row) * 64, 64, rows, int(gl.info(wl).shape[0]), 12288, nullptr);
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
// tools/magi2_ref/model.py layer_forward does.  Everything but the attention itself runs on blocks of f.B rows (the arithmetic is per row, so the result does not
// depend on the block size): first the attention branch's input side for every block, then the attention over all N rows, then its output side, then the MLP branch.
// `tap` (optional) sees the mHC coefficients and the intermediate streams; it needs a single block.  `mt`: the MoE pointer tables of the block that holds `lv`.
// `feed` (J5 tiers, MoE layers): the experts are not in `lv`; the MoE then runs head by head over the whole sequence (route every block, then each group of heads over every
// block, then the rest of the branch block by block), the experts of a head being resident or staged by `feed`.  Same arithmetic per row, so the same result.
void run_layer(const LayerView& lv, int L, Fwd& f, bf16* x, const TapFn& tap, MoeTab& mt, HeadFeed* feed = nullptr) {
    const int N = f.N, B = f.B, nblk = (N + B - 1) / B;
    if (tap && nblk > 1) throw std::runtime_error("run_layer: taps need a single block");
    f.cur_layer = L;
    const std::string P = "block.layers." + std::to_string(L) + ".";
    const bool mm = lv.has(P + "attention.linear_qkv.0.weight"), moe = lv.has(P + "mlp.moe_mlp.router.weight");
    auto F = [&](const std::string& n) { return lv.ptr<float>(P + n); };
    auto nmod = [&](const std::string& n, int D) { return lv.numel(P + n) / D; };
    auto mhc = [&](const char* br, int r0, int rows) {   // coefficients of the branch for rows [r0, r0 + rows) and its input u [rows, 3072]
        k::MhcW w;
        const std::string b = br;
        w.norm = F("mhc_norm.weight"); w.nmod = nmod("mhc_norm.weight", 12288); w.phi = F("mhc_phi_fused_" + b);
        w.a_pre = F("mhc_alpha_pre_" + b); w.a_post = F("mhc_alpha_post_" + b); w.a_res = F("mhc_alpha_res_" + b);
        w.b_pre = F("mhc_bias_pre_" + b); w.b_post = F("mhc_bias_post_" + b); w.b_res = F("mhc_bias_res_" + b);
        k::mhc_coef(x + size_t(r0) * 12288, w, f.dmod.get() + r0, rows, f.coef.get() + size_t(r0) * 24, nullptr);
        k::mhc_pre(x + size_t(r0) * 12288, f.coef.get() + size_t(r0) * 24, rows, f.u, nullptr);
    };

    // ---- attention branch (J3 kernels; linear_g is the small bf16 GEMM): input side
    for (int b = 0; b < nblk; ++b) {
        const int r0 = b * B, rows = std::min(B, N - r0);
        const std::vector<Seg>& sg = f.bsegs[size_t(b)];
        mhc("attn", r0, rows);
        f.mark(kCatMhc);
        if (tap) { tap("mhc_attn", f.coef, size_t(N) * 24, false); tap("attn_in", f.u, size_t(N) * 3072, true); }
        k::rmsnorm(f.u, f.h, rows, 3072, F("attention.pre_norm.weight"), nmod("attention.pre_norm.weight", 3072), f.dmod.get() + r0, nullptr);
        f.mark(kCatMhc);
        for (const Seg& s : sg) {
            const std::string gw = P + "attention.linear_g." + (mm ? std::to_string(s.mod) + "." : "") + "weight";
            k::gemm_nt(f.h.get() + size_t(s.row0) * 3072, 3072, lv.ptr<bf16>(gw), nullptr, f.g.get() + size_t(r0 + s.row0) * 24, 24, s.n, 24, 3072, nullptr);
        }
        dense_segv(f.sc, lv.lins(P + "attention.linear_qkv", mm), sg, f.h, f.qkv.get() + size_t(r0) * 9216);
        k::attn_prep(f.qkv.get() + size_t(r0) * 9216, 9216, rows, 24, F("attention.q_norm.weight"), F("attention.k_norm.weight"), nmod("attention.q_norm.weight", 128),
                     f.dmod.get() + r0, f.rope.get() + size_t(r0) * 96, nullptr);
        f.mark(kCatAttnLin);
    }
    k::FlashArgs fa;
    fa.q = f.qkv; fa.k = f.qkv.get() + 3072; fa.v = f.qkv.get() + 6144; fa.ldq = fa.ldk = fa.ldv = 9216;
    fa.sinks = F("attention.sinks"); fa.gate = f.g; fa.ldg = 24; fa.out = f.gated; fa.ldo = 3072; fa.N = N; fa.heads = 24;
    if (f.int8) k::flash_attn_int8(fa, f.asc, f.asc.size(), nullptr);
    else k::flash_attn(fa, 64, nullptr);
    f.mark(kCatFlash);
    for (int b = 0; b < nblk; ++b) {   // output side
        const int r0 = b * B, rows = std::min(B, N - r0);
        dense_segv(f.sc, lv.lins(P + "attention.linear_proj", mm), f.bsegs[size_t(b)], f.gated.get() + size_t(r0) * 3072, f.attn_o);
        f.mark(kCatAttnLin);
        k::mhc_connect(x + size_t(r0) * 12288, f.attn_o, f.coef.get() + size_t(r0) * 24, rows, nullptr);
        f.mark(kCatMhc);
    }
    if (tap) tap("s2", x, size_t(N) * 12288, true);

    // ---- MLP branch (J2 kernels): dense (layers 0, 1, 38, 39) or MoE, as test-mlp / test-moe
    constexpr int H = 12, E = H * k::kPerHead;
    const bool fed = moe && feed;
    if (tap && fed) throw std::runtime_error("run_layer: taps and fed experts do not go together");
    if (moe && !fed) {   // the whole bank is resident: pointer tables into the layer's block (rebuilt only when the block or the layout changed)
        const std::string R = P + "mlp.moe_mlp.";
        const int8_t *gw = lv.ptr<int8_t>(R + "gate_proj.weight"), *uw = lv.ptr<int8_t>(R + "up_proj.weight"), *dw = lv.ptr<int8_t>(R + "down_proj.weight");
        const float *gs = lv.ptr<float>(R + "gate_proj.weight_scale"), *us = lv.ptr<float>(R + "up_proj.weight_scale"), *ds = lv.ptr<float>(R + "down_proj.weight_scale");
        const void* sig[6] = {gw, uw, dw, gs, us, ds};
        if (std::memcmp(mt.sig, sig, sizeof sig)) {
            std::vector<const int8_t*> pg(E), pu(E), pd(E);
            std::vector<const float*> sg(E), su(E), sd(E);
            for (size_t e = 0; e < size_t(E); ++e) {
                pg[e] = gw + e * k::kExpertHid * k::kExpertIn; pu[e] = uw + e * k::kExpertHid * k::kExpertIn; pd[e] = dw + e * k::kExpertIn * k::kExpertHid;
                sg[e] = gs + e * k::kExpertHid; su[e] = us + e * k::kExpertHid; sd[e] = ds + e * k::kExpertIn;
            }
            auto put = [&](auto& dev, const auto& host) {   // pageable source: staged by the driver before the call returns, no wait for the device
                if (dev.size() == 0) dev.alloc(host.size());
                k::ck(cudaMemcpyAsync(dev.get(), host.data(), host.size() * sizeof(void*), cudaMemcpyHostToDevice, nullptr), "moe tables");
            };
            put(mt.g, pg); put(mt.u, pu); put(mt.d, pd); put(mt.gs, sg); put(mt.us, su); put(mt.ds, sd);
            std::memcpy(mt.sig, sig, sizeof sig);
        }
    }
    // from the routed output on: merge_linear, the shared experts, the sum into mlp_o (fed: the routed output of the block sits at row r0 of f.routed)
    auto moe_tail = [&](int r0, int rows, const std::vector<Seg>& sg) {
        dense_segv(f.sc, lv.lins(P + "mlp.merge_linear", false), sg, f.routed.get() + (fed ? size_t(r0) * 3072 : 0), f.moe_o);
        dense_segv(f.sc, lv.lins(P + "mlp.shared_expert_fc1", false), sg, f.h, f.x1);
        dense_segv(f.sc, lv.lins(P + "mlp.modality_specific_shared_expert_fc1", true), sg, f.h, f.x2);
        k::swiglu7(f.x1.get(), f.a1.get(), rows, 1280, 2560, 0, 1280, nullptr);
        k::swiglu7(f.x2.get(), f.a2.get(), rows, 1280, 2560, 0, 1280, nullptr);
        dense_segv(f.sc, lv.lins(P + "mlp.shared_expert_fc2", false), sg, f.a1, f.y1);
        dense_segv(f.sc, lv.lins(P + "mlp.modality_specific_shared_expert_fc2", true), sg, f.a2, f.y2);
        k::add_bf16(f.y1, f.y2, f.ysum, size_t(rows) * 3072, nullptr);
        k::add_bf16(f.moe_o, f.ysum, f.mlp_o, size_t(rows) * 3072, nullptr);
    };
    for (int b = 0; b < nblk; ++b) {
        const int r0 = b * B, rows = std::min(B, N - r0);
        const std::vector<Seg>& sg = f.bsegs[size_t(b)];
        mhc("mlp", r0, rows);
        if (tap) { tap("mhc_mlp", f.coef, size_t(N) * 24, false); tap("mlp_in", f.u, size_t(N) * 3072, true); }
        k::rmsnorm(f.u, f.h, rows, 3072, F("mlp.pre_norm.weight"), nmod("mlp.pre_norm.weight", 3072), f.dmod.get() + r0, nullptr);
        f.mark(kCatMhc);
        if (!moe) {
            dense_segv(f.sc, lv.lins(P + "mlp.up_gate_proj", true), sg, f.h, f.up);
            k::swiglu7(f.up.get(), f.act.get(), rows, 8192, 16384, 0, 8192, nullptr);
            dense_segv(f.sc, lv.lins(P + "mlp.down_proj", true), sg, f.act, f.mlp_o);
        } else {
            const size_t mr = fed ? size_t(r0) : 0;   // fed: the input and the routes of every block are kept, the experts come after all of them
            bf16* min_ = f.moe_in.get() + mr * 3072;
            int32_t* ix = f.idx.get() + mr * H * k::kTopK;
            float* pr = f.probs.get() + mr * H * k::kTopK;
            dense_segv(f.sc, lv.lins(P + "mlp.split_linear", false), sg, f.h, min_);
            k::route(min_, F("mlp.moe_mlp.router.weight"), F("mlp.moe_mlp.router.bias"), rows, H, 4.9f, ix, pr, nullptr, nullptr);
            if (fed) {
                if (uint32_t* c = feed->counts()) k::route_count(ix, int64_t(rows) * H * k::kTopK, H, c, nullptr);
                k::moe_plan(ix, rows, H, f.moe, f.moe.plan(f.mplan.get() + size_t(b) * f.moe.plan_ints()), nullptr);   // once per block: every group of heads reuses it
                f.mark(kCatMlp);
                continue;
            }
            const k::MoeBank bank = {mt.g.get(), mt.gs.get(), mt.u.get(), mt.us.get(), mt.d.get(), mt.ds.get()};
            k::moe_routed(f.moe_in, f.idx, f.probs, rows, H, bank, f.moe, 0, H, f.routed, nullptr);
            moe_tail(r0, rows, sg);
        }
        f.mark(kCatMlp);
        k::mhc_connect(x + size_t(r0) * 12288, f.mlp_o, f.coef.get() + size_t(r0) * 24, rows, nullptr);
        f.mark(kCatMhc);
    }
    if (!fed) return;
    for (int g = 0; g < feed->groups(); ++g) {   // the experts, a group of heads at a time, over every block
        int h0 = 0, h1 = H;
        const k::MoeBank bank = feed->bank(g, h0, h1);
        for (int b = 0; b < nblk; ++b) {
            const int r0 = b * B, rows = std::min(B, N - r0);
            k::moe_experts(f.moe_in.get() + size_t(r0) * 3072, f.probs.get() + size_t(r0) * H * k::kTopK, rows, H, bank, f.moe, f.moe.plan(f.mplan.get() + size_t(b) * f.moe.plan_ints()), h0, h1,
                           f.routed.get() + size_t(r0) * 3072, nullptr);
        }
        f.mark(kCatMlp);
        feed->done(g);
    }
    for (int b = 0; b < nblk; ++b) {   // x has not changed since the first loop (rows are independent): the branch input is rebuilt from the kept coefficients
        const int r0 = b * B, rows = std::min(B, N - r0);
        k::mhc_pre(x + size_t(r0) * 12288, f.coef.get() + size_t(r0) * 24, rows, f.u, nullptr);
        k::rmsnorm(f.u, f.h, rows, 3072, F("mlp.pre_norm.weight"), nmod("mlp.pre_norm.weight", 3072), f.dmod.get() + r0, nullptr);
        moe_tail(r0, rows, f.bsegs[size_t(b)]);
        f.mark(kCatMlp);
        k::mhc_connect(x + size_t(r0) * 12288, f.mlp_o, f.coef.get() + size_t(r0) * 24, rows, nullptr);
        f.mark(kCatMhc);
    }
}

// Tolerances (rel L2) and why.
//  - one layer on the golden input (a): every J2 / J3 piece is within ~1e-3 of the `port` goldens (dense MLP 0 .. 3e-5, MoE branch 2.7e-3 with the golden routing,
//    the W8A8x2 experts standing in for W8A16, flash a few 1e-3 on its branch); a routing flip (one (token, head) in 588 on some layers) adds ~1e-2 on the MoE branch
//    only, diluted in the 4-stream output.  But the layer amplifies its own branch errors: the noise model below already moves layer 0 by 1.1e-2 on one
//    layer (chain_noise[0]), and the GPU measured 1.14e-2 there with exact mHC taps.  Layer 21 is the noisiest (1.44e-2 cond) and the uncond branch reached
//    2.01e-2 there (J5), the size of one routing flip on top.  3e-2, still far under the 2e-1 of a wrong mHC / norm / weight.
//  - the chain (b) against the `port` chain: bf16 noise is amplified by the 40 layers (J0: 0.1 on the stream with two correct implementations), so the bound comes
//    from the noise itself: j4_port.safetensors `chain_tol` / `vel_tol` = 2 x the worst divergence of 3 chains perturbed by a 3e-3 relative noise on every branch
//    output (make_goldens_j4.py).  A C++ chain that stays under it behaves like a perturbed copy of the reference, a wrong layer shows up at once.
//  - input adapter: fp32 GEMM in another summation order, then bf16: a handful of 1-ulp flips -> 1e-3.  Output adapter: fp32 on a bf16 input: 1e-4.
//  - time embedding: the angle is t * 1000 * freq ~ 731 * freq, so a 1-ulp difference of exp() between torch and CUDA (6e-8 on freq) moves the angle by ~4e-5 (measured
//    on a numpy transcription: 2.8e-5 max abs); 1e-4 rel L2.
constexpr double kTolLayer = 3e-2, kTolPre = 1e-3, kTolPost = 1e-4, kTolTime = 1e-4;

bool parse_range(const std::string& s, int& a, int& b) {
    const size_t p = s.find("..");
    a = std::atoi(s.c_str());
    b = p == std::string::npos ? a : std::atoi(s.c_str() + p + 2);
    return a >= 0 && a <= b && b <= 39;
}

int test_forward_on(const Opts& o0, int gpu, Cap* cap) {
    if (o0.pos.size() != 2) throw std::runtime_error("usage: test-forward <index.json> <goldens dir> [--layers a..b] [--attn bf16|int8]");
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
    f.int8 = attn_is_int8(o, "bf16");   // the parity test keeps the bf16 kernel unless asked
    f.alloc(inputs.i64("modality"));
    const int N = f.N, tok_ld = int(inputs.shape("tokens")[1]);
    std::printf("%sforward on %d tokens (%zu modality segments), layers %d..%d, port goldens, attention %s\n", tag.c_str(), N, f.segs.size(), la, lb, f.int8 ? "int8" : "bf16");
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
        TokSrc tk;
        for (int mo = 0; mo < 3; ++mo) { tk.p[mo] = tokens; tk.ld[mo] = tok_ld; tk.row0[mo] = 0; }
        run_pre_adapter(gl, f, tk, f.tnorm, x_chain);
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
            run_layer(lv, L, f, x_imp, tap, f.mt[0]);
            const std::vector<float> gold = fwd.f32(key + "_out");
            gate(key + " (a) golden input", cmp(host_bf16(x_imp, size_t(N) * 12288), gold), kTolLayer);
            run_layer(lv, L, f, x_chain, nullptr, f.mt[0]);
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

// ======================================================================================================================================
// J5: a denoiser step.  The layers cross the disk once per pass (O_DIRECT into a ring of pinned buffers, stream.cpp), both cards copy them from the same buffer into
// two device slots (the layer being computed, the layer arriving), cond runs on one card and uncond on the other, the CFG mix and the sampler step run on the host.
// ======================================================================================================================================
struct Branch {   // one CFG branch: a sequence video | audio | text and, in tests, the goldens it is compared with
    int nv = 0, na = 0, nt = 0, N = 0;
    std::vector<int64_t> modality;
    std::vector<float> coords, text;   // [N, 9], [nt, 5120]
    const Gold* gold = nullptr;        // forward goldens: x_in, rope, layer<i>_out, velocity
    std::vector<float> chain_tol;
    double vel_tol = 0;
};

// the rows of tools/magi2_ref/model.py get_coords for a (T, H, W) grid, t shifted by t_off
void append_grid(std::vector<float>& c, int T, int H, int W, int rT, int rH, int rW, int t_off) {
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int w = 0; w < W; ++w) {
                const float r[9] = {float(t + t_off), float(h), float(w), float(T), float(H), float(W), float(rT), float(rH), float(rW)};
                c.insert(c.end(), r, r + 9);
            }
}
// build_inputs without reference images: video grid (T, H, W), na audio frames, text [nt, 5120]
Branch make_branch(int T, int H, int W, int na, std::vector<float> text) {
    Branch b;
    b.nv = T * H * W;
    b.na = na;
    b.nt = int(text.size() / 5120);
    b.N = b.nv + b.na + b.nt;
    b.text = std::move(text);
    b.modality.assign(size_t(b.nv), 0);
    b.modality.insert(b.modality.end(), size_t(b.na), 1);
    b.modality.insert(b.modality.end(), size_t(b.nt), 2);
    append_grid(b.coords, T, H, W, T, H, W, 0);
    append_grid(b.coords, na, 1, 1, (na - 1) / 8 + 1, 1, 1, 0);
    append_grid(b.coords, b.nt, 1, 1, 1, 1, 1, -b.nt);
    return b;
}

struct LayerT {   // one layer of one step on one card
    int layer = -1;
    double wait = 0, h2d = 0, cat[kCatCount] = {};   // ms: host blocked on the disk, copy to the card, compute classes
    ReadStat rd;
};
struct StepT {
    double wall = 0;   // ms, from the start of the step to the velocity on the host
    double cat_adapter = 0;
    std::vector<LayerT> layers;
};
struct GpuInfo {
    size_t free0 = 0, min_free = 0, total = 0, pool = 0, stage = 0, experts = 0, free_set = 0, global = 0, nrows = 0, block = 0, other = 0;   // bytes (free_set: free memory once everything but the resident experts is allocated)
};

// ---- J5 tiers: where the routed experts live.  Every MoE layer has 3072 experts (12 heads x 256) in six tensors (gate / up / down weights, their scales), the first dimension
// being the expert, so one expert is six contiguous slices.  Per layer, the first n_res experts of its heat order sit in VRAM for the whole run (the same on both cards), the others
// come to the card for each step, a head at a time, from the pinned RAM cache when the layer has one or from the disk (LayerRing) when it has not.
// shortcut: placement is fixed for the run (no promotion of experts to VRAM while it goes): at ~60k tokens every expert is used at every step, so a swap would buy nothing; the
// profile file is what ranks the experts, from one run to the next.
constexpr int kHeadsN = 12, kExpPerHead = k::kPerHead, kExpN = kHeadsN * kExpPerHead;
const char* const kExpTensor[6] = {"gate_proj.weight", "up_proj.weight", "down_proj.weight", "gate_proj.weight_scale", "up_proj.weight_scale", "down_proj.weight_scale"};

// A container of experts (the resident block of a layer, a staging buffer, the host cache of a layer) is planar: the slices of each tensor side by side, expert slot s of tensor t at
// plane(t, cap) + s * sz[t].  Every offset is a multiple of 256.
struct ExpertLayout {
    size_t sz[6] = {}, per = 0;   // bytes of one expert in each tensor, in all
    size_t plane(int t, size_t cap) const { size_t o = 0; for (int j = 0; j < t; ++j) o += sz[j]; return o * cap; }
};

bool has_routed(const Model& m, int layer) { return m.find("block.layers." + std::to_string(layer) + ".mlp.moe_mlp.gate_proj.weight") >= 0; }

ExpertLayout expert_layout(const Model& m, int layer) {
    ExpertLayout e;
    for (int t = 0; t < 6; ++t) {
        const int i = m.find("block.layers." + std::to_string(layer) + ".mlp.moe_mlp." + kExpTensor[t]);
        if (i < 0) throw std::runtime_error("layer " + std::to_string(layer) + ": no " + kExpTensor[t]);
        const TensorInfo& ti = m.tensors[size_t(i)].info;
        if (ti.shape.empty() || ti.shape[0] != kExpN || ti.nbytes % kExpN || (ti.nbytes / kExpN) % 256) throw std::runtime_error(ti.name + ": not 3072 experts of a multiple of 256 bytes");
        e.sz[t] = size_t(ti.nbytes / kExpN);
        e.per += e.sz[t];
    }
    return e;
}

struct LayerPlan {
    int layer = -1, row = -1, n_res = 0, n_nr = 0, t[6] = {};   // row: this layer's row in the profile; t: Model tensor index of the six expert tensors
    bool cached = false;
    size_t res_off = 0;                       // where the layer's resident experts start in the card's resident block
    uint8_t* cache = nullptr;                 // pinned, planar, n_nr experts in ascending order (cached layers)
    std::vector<int> hot, res_slot, nr_slot, nr_pos, nr_list;   // experts by heat; slot in the resident block / in the cache (-1 if not there); position among the non-resident experts of its head; all non-resident experts, ascending
    std::vector<std::vector<int>> head_nr;    // per head, its non-resident experts ascending: staging slot = index
};
struct Plan {
    ExpertLayout lay;
    std::vector<LayerPlan> lp;                // the MoE layers of the range, in order
    std::vector<int> by_layer;                // layer -> index in lp, -1 for the others
    std::vector<int> ring_seq;                // the layers the ring reads: every MoE layer in the first step, then the ones the RAM cache and VRAM do not serve
    std::vector<long> seq_of;                 // [steps * layers in the range]: ring sequence number of the layer in that step, -1: no disk read
    size_t res_bytes = 0, cache_bytes = 0, disk_bytes = 0;   // resident experts per card, pinned cache, disk bytes per step after the first (alignment included)
    long res_experts = 0, cached_experts = 0;
    int cached_layers = 0, disk_layers = 0;
    int index(int layer) const { return layer >= 0 && size_t(layer) < by_layer.size() ? by_layer[size_t(layer)] : -1; }
    ~Plan() { for (LayerPlan& l : lp) gpu::pinned_release(l.cache); }
};

struct StepRun {
    const Model* m = nullptr;
    Opts o;
    std::vector<int> layers;
    int steps = 1, ngpu = 2, dev[2] = {0, 1}, blk = 4096, t_idx = 0;
    int sched = 100;   // length of the sampler's schedule (bench-step and test-step run the first steps of the 100-step one; generate runs a whole schedule of `steps`)
    bool full = true, test = false, timing = true, gen = false;   // gen: print the progress of the clip after each step
    std::chrono::steady_clock::time_point t_run;
    Branch br[2];
    LayerRing* ring = nullptr;                 // made with the plan (the layers it reads depend on what the cards could keep)
    std::unique_ptr<LayerRing> ring_own;
    std::unique_ptr<Plan> plan;
    std::vector<uint32_t> prof, pcnt[2];       // routing profile: counts of the model's MoE layers (read, then written back), and what each card counted this run
    bool profile_count = false;
    std::vector<float> xv, xa;   // the sampler state in token layout: video [nv, 48], audio [na, 64]
    std::unique_ptr<FlowUniPC> sv, sa;
    float gv = 5.0f, ga = 7.0f;
    std::vector<float> vel[2];   // [N, 64] velocity of each branch on the host
    std::vector<StepT> st[2];
    GpuInfo info[2];
    std::vector<double> host_ms;   // CFG mix + sampler step, per step
    std::atomic<bool> failed{false};
    std::atomic<int> rc{0};
};

// rows of a [N, 64] velocity: video -> [nv, 48], audio -> [na, 64]
void split_velocity(const Branch& b, const std::vector<float>& vel, std::vector<float>& v, std::vector<float>& a) {
    v.resize(size_t(b.nv) * 48);
    a.resize(size_t(b.na) * 64);
    for (size_t r = 0; r < size_t(b.nv); ++r) std::memcpy(&v[r * 48], &vel[r * 64], 48 * sizeof(float));
    std::memcpy(a.data(), &vel[size_t(b.nv) * 64], a.size() * sizeof(float));
}

// the part of a step that is not on a card: CFG mix of the two velocities, then one sampler step of the video and of the audio latent
void step_host(StepRun& R) {
    using Clock = std::chrono::steady_clock;
    if (!R.full) return;   // a partial layer range gives no velocity
    if (R.test && R.ngpu < 2) return;
    const auto t0 = Clock::now();
    const Branch& c = R.br[0];
    std::vector<float> cv, ca, uv, ua;
    split_velocity(c, R.vel[0], cv, ca);
    if (R.ngpu == 2) split_velocity(R.br[1], R.vel[1], uv, ua);
    auto mix = [&](const std::vector<float>& vc, const std::vector<float>& vu, float scale) {
        std::vector<float> o(vc.size());
        if (R.ngpu == 2) cfg_mix(vc.data(), vu.data(), scale, o.data(), o.size());
        else o = vc;   // one card: no uncond branch, the sampler gets the cond velocity (timing runs only)
        return o;
    };
    const std::vector<float> mv = mix(cv, uv, R.gv), ma = mix(ca, ua, R.ga);
    if (R.test) {   // the same step from the goldens' velocities and from the cards': against SandAI's scheduler on the same inputs
        const Gold& j5 = *R.br[1].gold;
        std::vector<float> gcv, gca, guv, gua;
        split_velocity(c, R.br[0].gold->f32("velocity"), gcv, gca);
        split_velocity(R.br[1], j5.f32("velocity"), guv, gua);
        const std::vector<float> xv_ref = j5.f32("step_xv_next"), xa_ref = j5.f32("step_xa_next");
        auto run = [&](const char* what, const std::vector<float>& vv, const std::vector<float>& va, double tol) {
            FlowUniPC a(100, 7.0), b(100, 7.0);
            a.begin(R.t_idx);
            b.begin(R.t_idx);
            std::vector<float> xv = R.xv, xa = R.xa;
            a.step(vv.data(), xv.data(), xv.size());
            b.step(va.data(), xa.data(), xa.size());
            const Err ev = cmp(xv, xv_ref), ea = cmp(xa, xa_ref);
            std::printf("step: CFG + sampler on %s: video x_next rel_l2=%.3e max_abs=%.3g, audio rel_l2=%.3e max_abs=%.3g  (tolerance %.1e)\n", what, ev.rel_l2, ev.max_abs, ea.rel_l2, ea.max_abs, tol);
            if (ev.rel_l2 > tol || ea.rel_l2 > tol) { std::printf("      ^ OVER TOLERANCE\n"); R.rc = 1; }
        };
        std::vector<float> mgv(gcv.size()), mga(gca.size());
        cfg_mix(gcv.data(), guv.data(), R.gv, mgv.data(), mgv.size());
        cfg_mix(gca.data(), gua.data(), R.ga, mga.data(), mga.size());
        run("the golden velocities (host glue alone)", mgv, mga, 1e-5);
        run("the cards' velocities (bf16 noise of the chain, bound = the J4 velocity tolerance)", mv, ma, R.br[0].vel_tol);
    } else {
        R.sv->step(mv.data(), R.xv.data(), R.xv.size());
        R.sa->step(ma.data(), R.xa.data(), R.xa.size());
    }
    R.host_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    if (R.gen) {
        const double done = double(R.host_ms.size()), elapsed = std::chrono::duration<double>(Clock::now() - R.t_run).count();
        const double step_s = R.st[0].back().wall * 1e-3, eta = elapsed / done * (double(R.steps) - done);   // eta: the mean step so far (the first one is the coldest)
        auto hms = [](double s) { char b[32]; std::snprintf(b, sizeof b, "%d:%02d:%02d", int(s / 3600), int(s / 60) % 60, int(s) % 60); return std::string(b); };
        std::printf("generate: step %d/%d  %.1f s  elapsed %s  remaining ~%s\n", int(done), R.steps, step_s, hms(elapsed).c_str(), hms(eta).c_str());
        std::fflush(stdout);
    }
}

double mem_available_bytes() {
    std::FILE* fp = std::fopen("/proc/meminfo", "r");
    double v = 0;
    char line[256];
    while (fp && std::fgets(line, sizeof line, fp)) {
        long kb = 0;
        if (std::sscanf(line, "MemAvailable: %ld kB", &kb) == 1) v = double(kb) * 1024.0;
    }
    if (fp) std::fclose(fp);
    return v;
}

// the placement, made once both cards have allocated everything but their resident experts (it runs in the barrier's completion function): how many experts of each layer the
// cards hold, which layers the pinned RAM caches, which the ring reads again at every step; then the ring itself and the cache buffers
void make_plan(StepRun& R) {
    const Model& m = *R.m;
    const double GiB = double(1 << 30);
    std::unique_ptr<Plan> P(new Plan);
    std::vector<int> model_moe;   // the rows of the profile: the model's MoE layers, whatever the range run
    for (const auto& kv : m.layers) if (kv.first != kNoLayer && has_routed(m, kv.first)) model_moe.push_back(kv.first);
    R.prof.assign(model_moe.size() * kExpN, 0u);
    const std::string pf = R.o.get("--expert-profile", "");
    if (!pf.empty()) {
        std::FILE* fp = std::fopen(pf.c_str(), "rb");
        if (!fp) std::printf("expert profile %s: not there yet, the experts start unranked (ascending) and it is written at the end\n", pf.c_str());
        else {
            std::fseek(fp, 0, SEEK_END);
            const long bytes = std::ftell(fp);
            std::rewind(fp);
            if (size_t(bytes) != R.prof.size() * 4) std::printf("expert profile %s: %ld bytes, this model's is %zu layers x %d experts x 4 = %zu: not read, the experts start unranked\n", pf.c_str(), bytes, model_moe.size(), kExpN, R.prof.size() * 4);
            else if (std::fread(R.prof.data(), 4, R.prof.size(), fp) != R.prof.size()) { std::fill(R.prof.begin(), R.prof.end(), 0u); std::printf("expert profile %s: read error, not used\n", pf.c_str()); }
            std::fclose(fp);
        }
    }
    P->by_layer.assign(size_t(m.layers.rbegin()->first) + 1, -1);
    for (int l : R.layers) {
        if (!has_routed(m, l)) continue;
        LayerPlan L;
        L.layer = l;
        L.row = int(std::find(model_moe.begin(), model_moe.end(), l) - model_moe.begin());
        for (int t = 0; t < 6; ++t) L.t[t] = m.find("block.layers." + std::to_string(l) + ".mlp.moe_mlp." + kExpTensor[t]);
        if (P->lp.empty()) P->lay = expert_layout(m, l);
        else { const ExpertLayout e = expert_layout(m, l); if (std::memcmp(e.sz, P->lay.sz, sizeof e.sz)) throw std::runtime_error("layer " + std::to_string(l) + ": experts of another size than the first MoE layer's"); }
        P->by_layer[size_t(l)] = int(P->lp.size());
        P->lp.push_back(std::move(L));
    }
    const long nmoe = long(P->lp.size());
    const ExpertLayout& lay = P->lay;

    // ---- VRAM: the same experts on both cards, as many as the tighter card holds once the rest is in place
    size_t min_free = size_t(-1);
    for (int g = 0; g < R.ngpu; ++g) min_free = std::min(min_free, R.info[g].free_set);
    const double reserve = double(size_t(R.o.geti("--reserve-mib", 600)) << 20), vx = R.o.getd("--vram-experts", 1.0);
    if (vx < 0.0 || vx > 1.0) throw std::runtime_error("--vram-experts: 0..1");
    const double budget = nmoe ? std::max(0.0, double(min_free) - reserve) * vx : 0.0;
    const long long units = nmoe ? (long long)(budget / double(lay.per)) : 0, all = nmoe * kExpN;
    long long each = units >= all ? kExpN : (long long)std::floor(double(units) / double(all) * kExpN);   // frac * 3072, the leftover given out as whole experts in layer order
    while (each * nmoe > units) --each;
    long long left = units >= all ? 0 : units - each * nmoe;
    size_t off = 0;
    for (LayerPlan& L : P->lp) {
        L.n_res = int(each) + (left > 0 && each < kExpN ? 1 : 0);
        if (left > 0 && each < kExpN) --left;
        L.n_nr = kExpN - L.n_res;
        L.res_off = off;
        off += size_t(L.n_res) * lay.per;
        const uint32_t* cnt = R.prof.data() + size_t(L.row) * kExpN;
        L.hot.resize(kExpN);
        std::iota(L.hot.begin(), L.hot.end(), 0);
        std::stable_sort(L.hot.begin(), L.hot.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });   // hottest first, ties and an empty profile: ascending expert
        L.res_slot.assign(kExpN, -1);
        L.nr_slot.assign(kExpN, -1);
        L.nr_pos.assign(kExpN, -1);
        L.head_nr.assign(kHeadsN, {});
        for (int r = 0; r < L.n_res; ++r) L.res_slot[size_t(L.hot[size_t(r)])] = r;
        for (int e = 0; e < kExpN; ++e) {
            if (L.res_slot[size_t(e)] >= 0) continue;
            L.nr_slot[size_t(e)] = int(L.nr_list.size());
            L.nr_list.push_back(e);
            L.nr_pos[size_t(e)] = int(L.head_nr[size_t(e / kExpPerHead)].size());
            L.head_nr[size_t(e / kExpPerHead)].push_back(e);
        }
        P->res_experts += L.n_res;
    }
    P->res_bytes = off;

    // ---- RAM: what the ring pins is taken out of the budget, then the caches of the layers that fit, spread over the range so the disk works all along the step
    const int slots = R.o.geti("--ring", 3);
    size_t slot_bytes = 0;
    for (const LayerPlan& L : P->lp) { uint64_t hb = 0; layer_extents(m, L.layer, hb, true); slot_bytes = std::max<size_t>(slot_bytes, size_t(hb)); }
    const double avail = mem_available_bytes(), floor_b = R.o.getd("--ram-floor-gb", 8.0) * GiB, cap_b = R.o.getd("--ram-gb", 0.0) * GiB;
    double ram = std::max(0.0, avail - double(slot_bytes) * slots - floor_b);
    if (cap_b > 0) ram = std::min(ram, cap_b);
    if (R.steps < 2) ram = 0;   // one step: nothing is read twice
    std::vector<size_t> need;   // the layers with experts off the cards
    for (size_t i = 0; i < P->lp.size(); ++i) if (P->lp[i].n_nr > 0) need.push_back(i);
    size_t fit = 0;
    for (double acc = 0; fit < need.size(); ++fit) {
        const double b = double(P->lp[need[fit]].n_nr) * double(lay.per);
        if (acc + b > ram) break;
        acc += b;
    }
    std::vector<size_t> pick;
    for (size_t j = 0; j < need.size(); ++j) if ((j + 1) * fit / need.size() > j * fit / need.size()) pick.push_back(need[j]);
    for (;;) {   // the layers differ by an expert at most, but never past the budget
        double acc = 0;
        for (size_t i : pick) acc += double(P->lp[i].n_nr) * double(lay.per);
        if (acc <= ram || pick.empty()) break;
        pick.pop_back();
    }
    for (size_t i : pick) {   // the pinned caches first: a layer whose buffer cannot be had stays on the disk
        LayerPlan& L = P->lp[i];
        try { L.cache = static_cast<uint8_t*>(gpu::pinned_alloc(size_t(L.n_nr) * lay.per)); }
        catch (const std::exception& e) { std::printf("RAM cache: layer %d not cached (%s)\n", L.layer, e.what()); break; }
        L.cached = true;
        P->cached_layers++;
        P->cached_experts += L.n_nr;
        P->cache_bytes += size_t(L.n_nr) * lay.per;
    }
    // the ring: every MoE layer in the first step (the cards take their resident experts and the cache its experts from it), then the layers still on the disk
    P->seq_of.assign(size_t(R.steps) * R.layers.size(), -1);
    if (nmoe) {
        for (int step = 0; step < R.steps; ++step)
            for (size_t i = 0; i < R.layers.size(); ++i) {
                const int ix = P->index(R.layers[i]);
                if (ix < 0) continue;
                const LayerPlan& L = P->lp[size_t(ix)];
                if (step == 0 || (L.n_nr > 0 && !L.cached)) { P->seq_of[size_t(step) * R.layers.size() + i] = long(P->ring_seq.size()); P->ring_seq.push_back(R.layers[i]); }
            }
        R.ring_own.reset(new LayerRing(m, P->ring_seq, slots, R.ngpu, size_t(R.o.geti("--read-block-mib", 32)) << 20, R.o.geti("--read-threads", 2), true, true));
        R.ring = R.ring_own.get();
    }
    for (const LayerPlan& L : P->lp) {
        if (L.n_nr == 0 || L.cached) continue;
        uint64_t hb = 0;
        layer_extents(m, L.layer, hb, true);
        P->disk_bytes += size_t(hb);
        P->disk_layers++;
    }
    std::printf("tiers: %ld routed experts of %zu bytes (%.2f GB) in %ld MoE layers; VRAM per card: free %.2f GiB once the rest is allocated (the tighter card), reserve %.0f MiB, x %.2f -> %ld experts (%.1f%%, %.2f GiB), "
                "RAM cache %d layers (%.2f GiB pinned of a budget of %.2f GiB: available %.1f GiB - ring %.1f - floor %.1f%s), disk %d layers (%.2f GB read per step after the first)\n",
                nmoe * kExpN, lay.per, double(nmoe) * kExpN * double(lay.per) * 1e-9, nmoe, double(min_free) / GiB, reserve / double(1 << 20), vx, P->res_experts, nmoe ? 100.0 * double(P->res_experts) / double(nmoe * kExpN) : 0.0,
                double(P->res_bytes) / GiB, P->cached_layers, double(P->cache_bytes) / GiB, ram / GiB, avail / GiB, double(slot_bytes) * slots / GiB, floor_b / GiB, cap_b > 0 ? ", capped by --ram-gb" : "",
                P->disk_layers, double(P->disk_bytes) * 1e-9);
    std::fflush(stdout);
    R.plan = std::move(P);
    if (R.ring) R.ring->start();
}

// The routed experts of one card.  Resident ones: one block for all the layers, filled from the first step's ring read.  The others: staged a head (<= 256 experts, ~250 MB) at a time
// into two buffers on a transfer stream, the copy of head h + 2 starting as soon as head h's kernels are queued, so a layer needs ~0.5 GB of VRAM whatever its size; the pointer
// tables of every (layer, head) are built once (non-null for the head's experts only: the grouped MoE skips the null ones).
struct CardExperts : HeadFeed {
    const Model& m;
    const Plan* P = nullptr;
    int dev;
    cudaStream_t ts;
    bool profile;
    ExpertLayout lay;
    size_t one = 0;                      // bytes of one staging buffer
    uint8_t *res = nullptr, *stg = nullptr;
    size_t res_n = 0;
    k::Dev<const void*> tabs;            // [layer][head][6 tensors][3072]
    k::Dev<uint32_t> cnt;                // [layer][3072]
    cudaEvent_t ready[2] = {}, freed[2] = {};
    struct Span { cudaEvent_t a = nullptr, b = nullptr; bool on = false; };
    std::vector<Span> span;              // [layer][12 heads, resident upload]: the copies' own time
    int cur = -1, ng = 0;
    const uint8_t* base[6] = {};         // host planes of the layer being read (the ring's tensors by expert, or the cache by slot)
    bool by_slot = false;

    CardExperts(const Model& m_, int dev_, cudaStream_t ts_, const ExpertLayout& lay_, int nmoe, bool profile_) : m(m_), dev(dev_), ts(ts_), profile(profile_), lay(lay_) {
        one = size_t(kExpPerHead) * lay.per;
        if (k::budget_used() + 2 * one > k::budget_limit()) throw std::runtime_error("device budget exceeded by the staging buffers (--budget-mib)");
        stg = static_cast<uint8_t*>(gpu::alloc(dev, 2 * one));
        k::budget_used() += 2 * one;
        tabs.alloc(size_t(nmoe) * kHeadsN * 6 * kExpN);
        if (profile) { cnt.alloc(size_t(nmoe) * kExpN); cnt.zero(); }
        for (int i = 0; i < 2; ++i) {
            k::ck(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event");
            k::ck(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event");
        }
        span.resize(size_t(nmoe) * (kHeadsN + 1));
        for (Span& s : span) { k::ck(cudaEventCreate(&s.a), "event"); k::ck(cudaEventCreate(&s.b), "event"); }
    }
    ~CardExperts() {
        for (int i = 0; i < 2; ++i) { cudaEventDestroy(ready[i]); cudaEventDestroy(freed[i]); }
        for (Span& s : span) { cudaEventDestroy(s.a); cudaEventDestroy(s.b); }
        gpu::release(dev, stg);
        gpu::release(dev, res);
        k::budget_used() -= 2 * one;
    }
    size_t stage_bytes() const { return 2 * one + tabs.size() * sizeof(void*) + cnt.size() * 4; }

    // after the plan: the resident block (not charged to --budget-mib: its size comes from the free memory) and the pointer tables
    void setup(const Plan& plan) {
        P = &plan;
        res_n = plan.res_bytes;
        if (res_n) res = static_cast<uint8_t*>(gpu::alloc(dev, res_n));
        std::vector<const void*> t(size_t(6) * kExpN);
        for (size_t li = 0; li < plan.lp.size(); ++li) {
            const LayerPlan& L = plan.lp[li];
            const int groups = L.n_nr == 0 ? 1 : kHeadsN;
            for (int g = 0; g < groups; ++g) {
                std::fill(t.begin(), t.end(), nullptr);
                const int h0 = groups == 1 ? 0 : g, h1 = groups == 1 ? kHeadsN : g + 1;
                for (int e = h0 * kExpPerHead; e < h1 * kExpPerHead; ++e)
                    for (int k = 0; k < 6; ++k) {
                        const bool r = L.res_slot[size_t(e)] >= 0;
                        const uint8_t* b = r ? res + L.res_off + lay.plane(k, size_t(L.n_res)) + size_t(L.res_slot[size_t(e)]) * lay.sz[k]
                                             : stg + size_t(g % 2) * one + lay.plane(k, size_t(kExpPerHead)) + size_t(L.nr_pos[size_t(e)]) * lay.sz[k];
                        t[size_t(k) * kExpN + size_t(e)] = b;
                    }
                k::ck(cudaMemcpy(tabs.get() + (li * kHeadsN + size_t(g)) * 6 * kExpN, t.data(), t.size() * sizeof(void*), cudaMemcpyHostToDevice), "expert tables");
            }
        }
    }

    // experts idx[i] of the host planes (consecutive ones in one copy per tensor) to slots i.. of a device container of `cap` experts
    void copy_runs(const std::vector<int>& idx, uint8_t* dst, size_t cap) {
        for (size_t i = 0; i < idx.size();) {
            size_t j = i + 1;
            while (j < idx.size() && idx[j] == idx[j - 1] + 1) ++j;
            for (int k = 0; k < 6; ++k)
                k::ck(cudaMemcpyAsync(dst + lay.plane(k, cap) + i * lay.sz[k], base[k] + size_t(idx[i]) * lay.sz[k], (j - i) * lay.sz[k], cudaMemcpyHostToDevice, ts), "experts H2D");
            i = j;
        }
    }
    void copy_group(int g) {
        const LayerPlan& L = P->lp[size_t(cur)];
        const int b = g % 2;
        k::ck(cudaStreamWaitEvent(ts, freed[b], 0), "wait freed");
        Span& s = span[size_t(cur) * (kHeadsN + 1) + size_t(g)];
        k::ck(cudaEventRecord(s.a, ts), "event");
        std::vector<int> idx;
        for (int e : L.head_nr[size_t(g)]) idx.push_back(by_slot ? L.nr_slot[size_t(e)] : e);
        copy_runs(idx, stg + size_t(b) * one, size_t(kExpPerHead));
        k::ck(cudaEventRecord(s.b, ts), "event");
        s.on = true;
        k::ck(cudaEventRecord(ready[b], ts), "event");
    }
    // `hb`/`ext`: the ring copy of the layer (null when the layer is served from its RAM cache or sits in VRAM); first: the first step, the resident experts are loaded now
    void begin(int li, const uint8_t* hb, const std::vector<Extent>* ext, bool first) {
        const LayerPlan& L = P->lp[size_t(li)];
        cur = li;
        by_slot = hb == nullptr;
        if (hb) for (int k = 0; k < 6; ++k) base[k] = host_tensor(*ext, hb, m.tensors[size_t(L.t[k])]);
        else if (L.n_nr > 0) {
            if (!L.cached) throw std::runtime_error("layer " + std::to_string(L.layer) + ": experts neither read from the disk nor cached");
            for (int k = 0; k < 6; ++k) base[k] = L.cache + lay.plane(k, size_t(L.n_nr));
        }
        if (first) {
            if (!hb && L.n_res > 0) throw std::runtime_error("layer " + std::to_string(L.layer) + ": the first step reads every layer from the ring");
            Span& s = span[size_t(cur) * (kHeadsN + 1) + kHeadsN];
            k::ck(cudaEventRecord(s.a, ts), "event");
            copy_runs(std::vector<int>(L.hot.begin(), L.hot.begin() + L.n_res), res + L.res_off, size_t(L.n_res));
            k::ck(cudaEventRecord(s.b, ts), "event");
            s.on = true;
        }
        ng = L.n_nr == 0 ? 1 : kHeadsN;
        if (ng == 1) k::ck(cudaEventRecord(ready[0], ts), "event");   // after the resident upload, if any
        else { copy_group(0); copy_group(1); }
    }
    // the first step, from the ring: the non-resident experts packed into the layer's cache for the later steps
    void fill_cache(int li) {
        const LayerPlan& L = P->lp[size_t(li)];
        const std::vector<int>& v = L.nr_list;
        for (size_t i = 0; i < v.size();) {
            size_t j = i + 1;
            while (j < v.size() && v[j] == v[j - 1] + 1) ++j;
            for (int k = 0; k < 6; ++k) std::memcpy(L.cache + lay.plane(k, size_t(L.n_nr)) + i * lay.sz[k], base[k] + size_t(v[i]) * lay.sz[k], (j - i) * lay.sz[k]);
            i = j;
        }
    }
    double h2d_ms(int li) {   // the copies of the layer in the step that has just finished (the stream is idle)
        double ms = 0;
        for (int j = 0; j <= kHeadsN; ++j) {
            Span& s = span[size_t(li) * (kHeadsN + 1) + size_t(j)];
            if (!s.on) continue;
            float t = 0;
            cudaEventElapsedTime(&t, s.a, s.b);
            ms += t;
            s.on = false;
        }
        return ms;
    }
    int groups() override { return ng; }
    k::MoeBank bank(int g, int& h0, int& h1) override {
        k::ck(cudaStreamWaitEvent(nullptr, ready[ng == 1 ? 0 : g % 2], 0), "wait experts");
        h0 = ng == 1 ? 0 : g;
        h1 = ng == 1 ? kHeadsN : g + 1;
        const void* const* t = tabs.get() + (size_t(cur) * kHeadsN + size_t(g)) * 6 * kExpN;
        return {reinterpret_cast<const int8_t* const*>(t), reinterpret_cast<const float* const*>(t + 3 * kExpN), reinterpret_cast<const int8_t* const*>(t + kExpN),
                reinterpret_cast<const float* const*>(t + 4 * kExpN), reinterpret_cast<const int8_t* const*>(t + 2 * kExpN), reinterpret_cast<const float* const*>(t + 5 * kExpN)};
    }
    void done(int g) override {
        k::ck(cudaEventRecord(freed[ng == 1 ? 0 : g % 2], nullptr), "event");
        if (ng > 1 && g + 2 < kHeadsN) copy_group(g + 2);
    }
    uint32_t* counts() override { return profile ? cnt.get() + size_t(cur) * kExpN : nullptr; }
};

// one card: allocates what a forward on its branch needs (the non-expert weights of every layer stay in VRAM for the whole run), then for every step computes the layers while the
// routed experts that are not resident come to the card a head at a time (CardExperts), and computes the velocity
void run_gpu(StepRun& R, int g, const std::function<void()>& sync, const std::function<void()>& plan_sync) {
    using Clock = std::chrono::steady_clock;
    auto ms_since = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
    const Model& m = *R.m;
    Branch& br = R.br[g];
    const int dev = R.dev[g], L = int(R.layers.size()), la = R.layers.front();
    const std::string tag = "[gpu " + std::to_string(dev) + "] ";
    setup_device(R.o, dev);
    k::ck(cudaFree(nullptr), "cuda init");
    GpuInfo& gi = R.info[g];
    k::ck(cudaMemGetInfo(&gi.free0, &gi.total), "cudaMemGetInfo");
    gi.min_free = gi.free0;
    auto sample_free = [&] { size_t fr = 0, t = 0; if (cudaMemGetInfo(&fr, &t) == cudaSuccess) gi.min_free = std::min(gi.min_free, fr); };
    int rc = 0;
    auto gate = [&](const std::string& what, const Err& e, double tol) {
        show(tag + what, e);
        if (e.rel_l2 > tol) { std::printf("%s      ^ OVER TOLERANCE %.1e\n", tag.c_str(), tol); rc = 1; }
    };

    cudaStream_t ts;
    k::ck(cudaStreamCreateWithFlags(&ts, cudaStreamNonBlocking), "cudaStreamCreate");   // not the null stream: the copies must not wait for the kernels
    cudaEvent_t ev_end;
    k::ck(cudaEventCreateWithFlags(&ev_end, cudaEventBlockingSync | cudaEventDisableTiming), "event");

    // ---- what stays on the card: the adapters, the non-expert weights of every layer (5-6 GB at 40 layers), the activations of this branch, the staging buffers of the experts
    size_t b0 = k::budget_used();
    LayerView gl(m, kNoLayer, dev);   // through the mapped file (a few hundred MB, once); its pages are dropped from the page cache
    gi.global = k::budget_used() - b0;
    struct Block {   // a device allocation charged to the budget
        int dev = 0;
        size_t n = 0;
        uint8_t* p = nullptr;
        void alloc(int d, size_t bytes) {
            if (k::budget_used() + bytes > k::budget_limit()) throw std::runtime_error("device budget exceeded by the non-expert weights (" + std::to_string(bytes >> 20) + " MiB): --budget-mib");
            dev = d; p = static_cast<uint8_t*>(gpu::alloc(d, bytes)); n = bytes; k::budget_used() += n;
        }
        ~Block() { gpu::release(dev, p); k::budget_used() -= n; }
    } pool;
    std::vector<size_t> pool_off;
    size_t pool_bytes = 0;
    for (int l : R.layers) {
        std::vector<size_t> off;
        pool_off.push_back(pool_bytes);
        pool_bytes += GpuLayer::layout(m, l, off, false);
    }
    if (pool_bytes + (size_t(600) << 20) > gi.free0) throw std::runtime_error("the non-expert weights of the layers (" + std::to_string(pool_bytes >> 20) + " MiB) do not fit in the free memory of the card (" + std::to_string(gi.free0 >> 20) + " MiB)");
    pool.alloc(dev, pool_bytes);
    gi.pool = pool_bytes;
    {
        const auto t0 = Clock::now();
        for (int l : R.layers) { GpuLayer::upload_to(m, l, dev, pool.p + pool_off[size_t(l - la)], false); m.drop_cache(l); }
        std::printf("%snon-expert weights of %d layers resident: %.2f GiB in %.1f s\n", tag.c_str(), L, double(pool_bytes) / (1 << 30), ms_since(t0) * 1e-3);
    }
    b0 = k::budget_used();
    int nmoe = 0, first_moe = -1;
    for (int l : R.layers) if (has_routed(m, l)) { if (first_moe < 0) first_moe = l; ++nmoe; }
    Fwd f;
    f.int8 = attn_is_int8(R.o, "bf16");   // bf16 by default: int8 saves ~7 % of a 10 s step, ~1 % of a 3 s one, for a slightly larger error
    f.alloc(br.modality, R.blk, nmoe > 0);
    const int N = f.N;
    size_t fwd_nrows = (f.rope.size() + f.coef.size() + f.time.size() + f.dmod.size()) * 4 + (f.g.size() + f.qkv.size() + f.gated.size()) * 2 + f.asc.size();
    if (nmoe) fwd_nrows += (f.moe_in.size() + f.routed.size()) * 2 + (f.idx.size() + f.probs.size()) * 4;   // the MoE input, routes and output of the whole sequence
    gi.block = k::budget_used() - b0 - fwd_nrows;
    Prof prof;
    if (R.timing) { prof.init(16384); f.prof = &prof; }
    Dev<bf16> x(size_t(N) * 12288), x_imp;
    if (R.test) x_imp.alloc(size_t(N) * 12288);
    Dev<float> vel(size_t(N) * 64), dvid(size_t(br.nv) * 48), daud(size_t(br.na) * 64), dtext(size_t(br.nt) * 5120);
    f.tnorm.alloc(size_t(N));
    f.chunk.alloc(size_t(std::min(N, kChunk)) * 12288);   // the adapters' intermediate, allocated now so the free memory measured below is the final one
    dtext.up(br.text.data(), br.text.size());
    {   // the RoPE table only depends on the coordinates: once
        Dev<float> coords = dev_from(br.coords);
        k::rope_table(coords, gl.ptr<float>("pre_adapter.rope.bands"), N, f.rope, nullptr);
        k::ck(cudaDeviceSynchronize(), "rope table");
    }
    gi.nrows = fwd_nrows + x.size() * 2 + vel.size() * 4;
    TokSrc tk;
    const float* base[3] = {dvid.get(), daud.get(), dtext.get()};
    const int ld[3] = {48, 64, 5120}, row0[3] = {0, br.nv, br.nv + br.na};
    for (int i = 0; i < 3; ++i) { tk.p[i] = base[i]; tk.ld[i] = ld[i]; tk.row0[i] = row0[i]; }
    R.vel[g].resize(size_t(N) * 64);
    std::unique_ptr<CardExperts> ex;
    if (nmoe) ex.reset(new CardExperts(m, dev, ts, expert_layout(m, first_moe), nmoe, R.profile_count));
    if (ex) gi.stage = ex->stage_bytes();
    k::ck(cudaDeviceSynchronize(), "setup");
    {   // everything but the resident experts is in place: what is left decides how many experts the cards keep (both cards agree on the smaller)
        size_t fr = 0, t = 0;
        k::ck(cudaMemGetInfo(&fr, &t), "cudaMemGetInfo");
        gi.free_set = fr;
    }
    plan_sync();   // the barrier's completion function makes the plan (make_plan)
    if (R.failed) throw std::runtime_error("stopped: the placement of the experts or the other card failed");
    const Plan& P = *R.plan;
    if (ex) { ex->setup(P); gi.experts = P.res_bytes; }
    sample_free();
    std::printf("%sbranch: %d tokens (%d video, %d audio, %d text), %d blocks of %d rows, %d layers per pass, non-expert weights %.2f GiB, staging %.2f GiB, resident experts %.2f GiB, budget used %.0f MiB\n", tag.c_str(), N, br.nv, br.na, br.nt,
                int(f.bsegs.size()), f.B, L, double(pool_bytes) / (1 << 30), double(gi.stage) / (1 << 30), double(gi.experts) / (1 << 30), double(k::budget_used()) / (1 << 20));
    if (R.test) {
        gate("rope table vs the golden", cmp(host_f32(f.rope, size_t(N) * 96), br.gold->f32("rope")), 1e-5);
        if (br.gold->has("coords")) gate("coordinates built here vs the golden", cmp(host_f32(dev_from(br.coords), br.coords.size()), br.gold->f32("coords")), 0.0);
    }
    const std::vector<int> ord = R.layers;
    const long total = long(R.steps) * L;
    std::vector<double> wait_gi(size_t(total), 0.0);

    for (int step = 0; step < R.steps && !R.failed; ++step) {
        const auto t_step = Clock::now();
        const float tn = float(R.sv->timesteps()[size_t(R.t_idx + (R.test ? 0 : step))]) / 1000.0f;   // the sampler's t / 1000 in fp32; 0 for text.  A test that runs several steps repeats the same one (its goldens)
        std::vector<float> th(size_t(N), 0.0f);
        for (int i = 0; i < br.nv + br.na; ++i) th[size_t(i)] = tn;
        f.tnorm.up(th.data(), th.size());
        dvid.up(R.xv.data(), R.xv.size());
        daud.up(R.xa.data(), R.xa.size());
        prof.n = 0;
        prof.mark(-1, -1);
        run_pre_adapter(gl, f, tk, f.tnorm, x);
        prof.mark(kCatAdapter, -1);
        if (R.test) {
            k::ck(cudaDeviceSynchronize(), "adapters");
            gate("pre-adapter output vs x_in", cmp(host_bf16(x, size_t(N) * 12288), br.gold->f32("x_in")), kTolPre);
            if (la > 0) x.up(to_bf16_bits(br.gold->f32("layer" + std::to_string(la - 1) + "_out")).data(), size_t(N) * 12288);   // a partial run starts from the golden stream
        }
        for (int i = 0; i < L; ++i) {
            const long gi_ = long(step) * L + i;
            const int layer = ord[size_t(i)], li = P.index(layer);
            const long seq = P.seq_of[size_t(gi_)];
            prof.mark(-1, -1);
            const uint8_t* hb = nullptr;
            const std::vector<Extent>* ext = nullptr;
            if (seq >= 0) {   // the layer is read from the disk (blocks the host until it is in; the card works on the previous layer meanwhile)
                double w = 0;
                hb = R.ring->acquire(seq, &w);
                ext = &R.ring->extents(layer);
                wait_gi[size_t(gi_)] = w * 1e3;
            }
            LayerView lv(m, layer, pool.p + pool_off[size_t(i)], false);
            HeadFeed* fd = li >= 0 ? ex.get() : nullptr;
            if (li >= 0) ex->begin(li, hb, ext, step == 0);
            if (R.test) {   // (a): this layer on the golden input of the layer, before the chained run
                x_imp.up(to_bf16_bits(br.gold->f32(layer == 0 ? "x_in" : "layer" + std::to_string(layer - 1) + "_out")).data(), size_t(N) * 12288);
                run_layer(lv, layer, f, x_imp, nullptr, f.mt[0], fd);
                if (li >= 0) ex->begin(li, hb, ext, false);
            }
            run_layer(lv, layer, f, x, nullptr, f.mt[0], fd);
            if (seq >= 0) {
                if (g == 0 && step == 0 && P.lp[size_t(li)].cached) ex->fill_cache(li);   // one card packs the layer's experts into the RAM cache while the other copies them
                k::ck(cudaEventRecord(ev_end, ts), "event");
                k::ck(cudaEventSynchronize(ev_end), "copies");   // everything the ring copy feeds has been copied: the slot can be read again
                R.ring->release(seq);
            }
            if (R.test) {
                const std::string key = "layer" + std::to_string(layer);
                const std::vector<float> gold = br.gold->f32(key + "_out");
                gate(key + " (a) golden input", cmp(host_bf16(x_imp, size_t(N) * 12288), gold), kTolLayer);
                gate(key + " (b) chained", cmp(host_bf16(x, size_t(N) * 12288), gold), br.chain_tol[size_t(layer)]);
            }
        }
        if (R.full) {
            run_post_adapter(gl, f, x, vel);
            prof.mark(kCatAdapter, -1);
            vel.down(R.vel[g].data(), R.vel[g].size());
            if (R.test) gate("velocity of the chain vs the golden", cmp(R.vel[g], br.gold->f32("velocity")), br.vel_tol);
        } else {
            k::ck(cudaDeviceSynchronize(), "end of step");
        }
        k::ck(cudaStreamSynchronize(ts), "transfer stream");
        sample_free();
        StepT stt;
        stt.wall = ms_since(t_step);
        stt.layers.resize(size_t(L));
        for (int i = 0; i < L; ++i) {
            const long gi_ = long(step) * L + i;
            LayerT& lt = stt.layers[size_t(i)];
            lt.layer = ord[size_t(i)];
            lt.wait = wait_gi[size_t(gi_)];
            if (P.index(lt.layer) >= 0) lt.h2d = ex->h2d_ms(P.index(lt.layer));
            if (P.seq_of[size_t(gi_)] >= 0) lt.rd = R.ring->stat(P.seq_of[size_t(gi_)]);
        }
        for (size_t e = 1; e < prof.n; ++e) {
            if (prof.cat[e] < 0) continue;
            float ms = 0;
            cudaEventElapsedTime(&ms, prof.ev[e - 1], prof.ev[e]);
            if (prof.layer[e] < 0) stt.cat_adapter += ms;
            else stt.layers[size_t(prof.layer[e] - la)].cat[prof.cat[e]] += ms;
        }
        R.st[g].push_back(std::move(stt));
        sync();   // both cards have their velocity: the completion function mixes and steps the sampler
    }
    sample_free();
    if (ex && R.profile_count) { R.pcnt[g].resize(size_t(nmoe) * kExpN); ex->cnt.down(R.pcnt[g].data(), R.pcnt[g].size()); }
    gi.other = k::budget_used() - gi.global - gi.pool - gi.stage - gi.block - gi.nrows;   // tokens, tnorm, the adapters' chunk, MoE tables
    R.rc |= rc;
    cudaEventDestroy(ev_end);
    cudaStreamDestroy(ts);
}

double vm_hwm_gib() {   // peak resident set of this process
    std::FILE* fp = std::fopen("/proc/self/status", "r");
    double v = 0;
    char line[256];
    while (fp && std::fgets(line, sizeof line, fp)) {
        long kb = 0;
        if (std::sscanf(line, "VmHWM: %ld kB", &kb) == 1) v = double(kb) / (1 << 20);
    }
    if (fp) std::fclose(fp);
    return v;
}

// the report: per step the wall times, the disk, the overlap; for the last step the per-layer table of card 0; memory; the extrapolation to a clip
void report_step(StepRun& R, double ring_gib) {
    const double GiB = double(1 << 30);
    for (size_t s = 0; s < R.st[0].size(); ++s) {
        double wall[2] = {0, 0}, busy[2] = {0, 0}, wait[2] = {0, 0}, h2d[2] = {0, 0}, cat[2][kCatCount] = {};
        double rd_busy = 0, rd_bytes = 0;
        for (int g = 0; g < R.ngpu; ++g) {
            if (s >= R.st[size_t(g)].size()) continue;
            const StepT& t = R.st[size_t(g)][s];
            wall[g] = t.wall;
            cat[g][kCatAdapter] = t.cat_adapter;
            for (const LayerT& l : t.layers) {
                wait[g] += l.wait;
                h2d[g] += l.h2d;
                for (int c = 0; c < kCatAdapter; ++c) cat[g][c] += l.cat[c];
            }
            for (int c = 0; c < kCatCount; ++c) busy[g] += cat[g][c];
        }
        for (const LayerT& l : R.st[0][s].layers) { rd_busy += (l.rd.t1 - l.rd.t0) * 1e3; rd_bytes += double(l.rd.bytes); }
        const double hostms = s < R.host_ms.size() ? R.host_ms[s] : 0;
        std::printf("\nstep %zu: wall %.1f s (gpu0) / %.1f s (gpu1), host CFG + sampler %.0f ms\n", s + 1, wall[0] * 1e-3, wall[1] * 1e-3, hostms);
        std::printf("  disk: %.2f GB read, %.1f s reading = %.2f GB/s while reading, %.2f GB/s over the step; gpu0 waited %.1f s for the disk, gpu1 %.1f s\n", rd_bytes * 1e-9, rd_busy * 1e-3,
                    rd_bytes * 1e-9 / std::max(rd_busy * 1e-3, 1e-9), rd_bytes * 1e-9 / std::max(wall[0] * 1e-3, 1e-9), wait[0] * 1e-3, wait[1] * 1e-3);
        if (R.timing) {
            for (int g = 0; g < R.ngpu; ++g)
                std::printf("  gpu%d compute %.1f s = mHC+norms %.1f, attention linears %.1f, flash %.1f, MLP/MoE %.1f, adapters %.1f; waiting for weights/idle %.1f s; copies to the card %.1f s (on the transfer stream)\n", R.dev[g],
                            busy[g] * 1e-3, cat[g][kCatMhc] * 1e-3, cat[g][kCatAttnLin] * 1e-3, cat[g][kCatFlash] * 1e-3, cat[g][kCatMlp] * 1e-3, cat[g][kCatAdapter] * 1e-3,
                            (wall[g] - busy[g]) * 1e-3, h2d[g] * 1e-3);
            const double mn = std::min(rd_busy, busy[0]);
            std::printf("  read/compute overlap: %.0f%% (read busy %.1f s, compute busy %.1f s, step %.1f s; 100%% = the shorter one fully hidden)\n",
                        mn > 0 ? 100.0 * std::max(0.0, std::min(1.0, (rd_busy + busy[0] - wall[0]) / mn)) : 0.0, rd_busy * 1e-3, busy[0] * 1e-3, wall[0] * 1e-3);
        }
    }
    const size_t last = R.st[0].size() - 1;
    std::printf("\nper layer, step %zu, gpu%d (ms; read = the reader's time for the layer, wait = this card blocked on it, copy = host to card):\n", last + 1, R.dev[0]);
    std::printf("  layer  read_ms  GB/s  wait_ms  copy_ms    mHC  attn-lin   flash     MLP  compute_ms\n");
    for (const LayerT& l : R.st[0][last].layers) {
        const double rd = (l.rd.t1 - l.rd.t0) * 1e3, comp = l.cat[0] + l.cat[1] + l.cat[2] + l.cat[3];
        std::printf("  %5d %8.0f %5.2f %8.0f %8.0f %6.0f %9.0f %7.0f %7.0f %11.0f\n", l.layer, rd, double(l.rd.bytes) * 1e-6 / std::max(rd, 1e-9), l.wait, l.h2d, l.cat[0], l.cat[1], l.cat[2], l.cat[3], comp);
    }
    std::printf("\nmemory:\n");
    for (int g = 0; g < R.ngpu; ++g) {
        const GpuInfo& gi = R.info[g];
        std::printf("  gpu%d VRAM: peak taken by this process %.2f GiB (CUDA context excluded; the card shows %.2f GiB used in all, other processes and context included) of %.1f GiB; "
                    "our allocations: resident experts %.2f, non-expert weights of the layers %.2f, expert staging + tables %.2f, adapters %.2f, buffers per token of the sequence %.2f, block buffers %.2f, other %.2f GiB\n",
                    R.dev[g], double(gi.free0 - gi.min_free) / GiB, double(gi.total - gi.min_free) / GiB, double(gi.total) / GiB, double(gi.experts) / GiB, double(gi.pool) / GiB, double(gi.stage) / GiB,
                    double(gi.global) / GiB, double(gi.nrows) / GiB, double(gi.block) / GiB, double(gi.other) / GiB);
    }
    const Plan& P = *R.plan;
    const double all_exp = double(P.lp.size()) * kExpN, on_disk = all_exp - double(P.res_experts) - double(P.cached_experts);
    double h2d_last = 0, rd_last = 0;
    for (const LayerT& l : R.st[0].back().layers) { h2d_last += l.h2d; rd_last += double(l.rd.bytes); }
    std::printf("  tiers (routed experts, %.0f in all): VRAM per card %ld (%.1f%%, %.2f GiB), pinned RAM cache %ld (%.1f%%, %.2f GiB, %d layers), disk %.0f (%.1f%%, %d layers): %.2f GB expected per step after the first, %.2f GB read in the last step; "
                "copies to gpu%d in the last step %.1f s\n", all_exp, P.res_experts, all_exp > 0 ? 100.0 * double(P.res_experts) / all_exp : 0.0, double(P.res_bytes) / GiB, P.cached_experts,
                all_exp > 0 ? 100.0 * double(P.cached_experts) / all_exp : 0.0, double(P.cache_bytes) / GiB, P.cached_layers, on_disk, all_exp > 0 ? 100.0 * on_disk / all_exp : 0.0, P.disk_layers,
                double(P.disk_bytes) * 1e-9, rd_last * 1e-9, R.dev[0], h2d_last * 1e-3);
    std::printf("  host RAM: pinned ring %.2f GiB, expert cache %.2f GiB, process peak resident %.2f GiB (page cache: not used by the weights, O_DIRECT)\n", ring_gib, double(P.cache_bytes) / GiB, vm_hwm_gib());
    // extrapolation: the last step is the steady one (the reader prefetched its first layers during the previous step's tail); the clip is 100 steps of the preview, no refiner
    double wall = 0, rd_busy = 0, busy0 = 0;
    for (int g = 0; g < R.ngpu; ++g) wall = std::max(wall, R.st[size_t(g)][last].wall);
    for (const LayerT& l : R.st[0][last].layers) { rd_busy += (l.rd.t1 - l.rd.t0) * 1e3; busy0 += l.cat[0] + l.cat[1] + l.cat[2] + l.cat[3]; }
    wall += last < R.host_ms.size() ? R.host_ms[last] : 0;
    std::printf("\nclip (100 steps, preview only, no refiner, no text encoder / VAE): last step %.1f s -> %.0f min.  Bounds of the pipeline per step: disk %.1f s, compute on one card %.1f s%s\n",
                wall * 1e-3, wall * 1e-3 * 100 / 60.0, rd_busy * 1e-3, busy0 * 1e-3, R.layers.size() == 40 ? "" : "  (partial layer range: not a clip estimate)");
}

// the routing counts of this run added to the profile read at the start, written back (a temporary file, then renamed over it)
void write_profile(StepRun& R) {
    const std::string path = R.o.get("--expert-profile", "");
    const Plan& P = *R.plan;
    for (int g = 0; g < R.ngpu; ++g) {
        if (R.pcnt[g].size() != P.lp.size() * kExpN) continue;
        for (size_t i = 0; i < P.lp.size(); ++i)
            for (size_t e = 0; e < size_t(kExpN); ++e) R.prof[size_t(P.lp[i].row) * kExpN + e] += R.pcnt[g][i * kExpN + e];
    }
    const std::string tmp = path + ".tmp";
    std::FILE* fp = std::fopen(tmp.c_str(), "wb");
    const bool ok = fp && std::fwrite(R.prof.data(), 4, R.prof.size(), fp) == R.prof.size();
    if (fp) std::fclose(fp);
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); std::printf("expert profile %s: not written\n", path.c_str()); return; }
    std::printf("expert profile %s: %zu layers x %d experts written\n", path.c_str(), R.prof.size() / kExpN, kExpN);
}

// shared by test-step and bench-step: ring, one thread per card, host step in the barrier's completion function
int run_step(StepRun& R) {
    k::ck(cudaSetDevice(R.dev[0]), "cudaSetDevice");   // the pinned buffers of the ring belong to a card that is used
    for (const auto& kv : R.m->layers) R.m->drop_cache(kv.first);   // opening the model read the small comfy_quant tensors through the mapping: nothing of it stays in the page cache
    struct Done { StepRun& R; ~Done() { R.ring = nullptr; R.ring_own.reset(); R.plan.reset(); } } done_guard{R};   // the ring and the caches go before the model they read
    R.sv.reset(new FlowUniPC(R.sched, 7.0));
    R.sa.reset(new FlowUniPC(R.sched, 7.0));
    if (!R.test) { R.sv->begin(R.t_idx); R.sa->begin(R.t_idx); }
    R.profile_count = !R.test && !R.o.get("--expert-profile", "").empty() && R.o.geti("--profile-readonly", 0) == 0;
    auto plan_done = [&]() noexcept {   // runs once, when both cards have everything but their resident experts allocated: the placement, the ring, the RAM cache
        try { if (!R.failed) make_plan(R); }
        catch (const std::exception& e) { std::printf("placement of the experts: error: %s\n", e.what()); R.failed = true; R.rc = 1; }
    };
    auto completion = [&]() noexcept {   // runs once per step, when both cards have handed in their velocity
        try { if (!R.failed) step_host(R); }
        catch (const std::exception& e) { std::printf("host step: error: %s\n", e.what()); R.failed = true; R.rc = 1; if (R.ring) R.ring->abort(); }
    };
    std::barrier pbar(R.ngpu, plan_done);
    std::barrier bar(R.ngpu, completion);
    const std::function<void()> sync = [&] { bar.arrive_and_wait(); };
    const std::function<void()> plan_sync = [&] { pbar.arrive_and_wait(); };
    std::vector<std::thread> th;
    for (int g = 0; g < R.ngpu; ++g)
        th.emplace_back([&, g] {
            try { run_gpu(R, g, sync, plan_sync); }
            catch (const std::exception& e) {
                std::printf("gpu %d: error: %s\n", R.dev[g], e.what());
                R.failed = true;
                R.rc = 1;
                if (R.ring) R.ring->abort();
                pbar.arrive_and_drop();
                bar.arrive_and_drop();
            }
        });
    for (auto& t : th) t.join();
    if (R.failed || R.st[0].empty()) return 2;
    report_step(R, R.ring ? double(R.ring->pinned_bytes()) / (1 << 30) : 0.0);
    if (R.profile_count) write_profile(R);
    return R.rc;
}

// --layers a..b (default 0..39): the layers streamed.  Anything but the whole model gives no velocity, no CFG and no sampler step.
void step_layers(const Opts& o, StepRun& R) {
    int la = 0, lb = 39;
    if (!parse_range(o.get("--layers", "0..39"), la, lb)) throw std::runtime_error("--layers: a..b with 0 <= a <= b <= 39");
    for (int l = la; l <= lb; ++l) R.layers.push_back(l);
    R.full = la == 0 && lb == 39;
    const std::vector<int> g = parse_ints(o.get("--gpus", "0,1"));
    if (g.empty() || g.size() > 2) throw std::runtime_error("--gpus: one or two card numbers");
    R.ngpu = int(g.size());
    for (size_t i = 0; i < g.size(); ++i) R.dev[i] = g[i];
    R.blk = o.geti("--block", 4096);
    R.timing = o.geti("--timing", 1) != 0;
    R.o = o;
    if (!R.o.kv.count("--budget-mib")) R.o.kv["--budget-mib"] = "20000";
    std::printf("attention kernel: %s (--attn)\n", attn_is_int8(o, "bf16") ? "int8 (SageAttention-style Q K^T, bf16 P V)" : "bf16");
}

// test-step: one step on the tiny sequence, cond on one card and uncond (another text) on the other, against the goldens
int cmd_test_step(const Opts& o) {
    if (o.pos.size() != 2) throw std::runtime_error("usage: test-step <index.json> <goldens dir> [--layers a..b] [--gpus 0,1] [--block B] [--ring R] [--read-block-mib M] [--read-threads T] [--host-only 1] [--steps S] "
                                                    "[--vram-experts F] [--reserve-mib M] [--ram-gb G] [--ram-floor-gb G] [--attn bf16|int8]");
    StepRun R;
    R.test = true;
    step_layers(o, R);
    R.steps = o.geti("--steps", 1);
    if (R.steps < 1 || R.steps > 10) throw std::runtime_error("--steps: 1..10");
    const std::string dir = o.pos[1];
    Model m({o.pos[0]});
    R.m = &m;
    Gold inputs(dir + "/inputs.safetensors"), fwd(dir + "/forward_port.safetensors"), j4(dir + "/j4_port.safetensors"), j5(dir + "/j5_port.safetensors");
    // cond: exactly the J4 tiny case; the sampler state is its video / audio tokens
    const std::vector<float> tokens = inputs.f32("tokens"), coords = inputs.f32("coords");
    const int tok_ld = int(inputs.shape("tokens")[1]);
    const std::vector<int64_t> mod = inputs.i64("modality");
    Branch c;
    c.N = int(mod.size());
    c.modality = mod;
    c.coords = coords;
    for (int64_t v : mod) (v == 0 ? c.nv : v == 1 ? c.na : c.nt)++;
    for (int i = 0; i < c.nv; ++i) R.xv.insert(R.xv.end(), &tokens[size_t(i) * tok_ld], &tokens[size_t(i) * tok_ld] + 48);
    for (int i = 0; i < c.na; ++i) R.xa.insert(R.xa.end(), &tokens[size_t(c.nv + i) * tok_ld], &tokens[size_t(c.nv + i) * tok_ld] + 64);
    for (int i = 0; i < c.nt; ++i) c.text.insert(c.text.end(), &tokens[size_t(c.nv + c.na + i) * tok_ld], &tokens[size_t(c.nv + c.na + i) * tok_ld] + 5120);
    c.gold = &fwd;
    c.chain_tol = j4.f32("chain_tol");
    c.vel_tol = double(j4.f32("vel_tol")[0]);
    R.br[0] = std::move(c);
    // uncond: the same video / audio, the text of the j5 golden; coordinates built here from the tiny grid (T, H, W read from the cond coordinates)
    const int T = int(coords[3]), H = int(coords[4]), W = int(coords[5]);
    Branch u = make_branch(T, H, W, R.br[0].na, j5.f32("text_u"));
    if (u.nv != R.br[0].nv) throw std::runtime_error("the grid of the coordinates does not give the video token count");
    {   // the coordinates / modalities built here must be the ones of the J0 inputs (the bench has no other source)
        const Branch chk = make_branch(T, H, W, R.br[0].na, R.br[0].text);
        if (chk.coords != R.br[0].coords || chk.modality != R.br[0].modality) throw std::runtime_error("make_branch does not rebuild the golden coordinates / modalities");
    }
    u.gold = &j5;
    u.chain_tol = R.br[0].chain_tol;   // shortcut: the cond chain's noise envelope also bounds the uncond chain (same amplification, another text), measure its own if this ever flags
    u.vel_tol = R.br[0].vel_tol;
    R.br[1] = std::move(u);
    const int t_int = int(inputs.i64("t_int")[0]);
    {   // the schedule position of the golden's timestep (the first step of a run that starts there has order 1, as in SandAI's scheduler)
        FlowUniPC s(100, 7.0);
        auto it = std::find(s.timesteps().begin(), s.timesteps().end(), int64_t(t_int));
        if (it == s.timesteps().end()) throw std::runtime_error("t_int is not in the 100-step shift-7 schedule");
        R.t_idx = int(it - s.timesteps().begin());
    }
    if (o.geti("--host-only", 0)) {   // the CFG mix + sampler step alone, on the goldens' own velocities: no GPU, no weights read
        R.ngpu = 2;
        R.full = true;
        R.vel[0] = fwd.f32("velocity");
        R.vel[1] = j5.f32("velocity");
        step_host(R);
        std::printf("test-step --host-only: %s\n", R.rc ? "FAILED" : "ok");
        return R.rc;
    }
    if (R.ngpu == 1) std::printf("one card: the uncond branch, the CFG step and the velocity comparison are skipped\n");
    if (!R.full) std::printf("partial layer range: per-layer parity only\n");
    return run_step(R);
}

// bench-step: one step (or --steps S) at the real size with synthetic inputs, timings per layer
int cmd_bench_step(const Opts& o) {
    if (o.pos.size() != 1) throw std::runtime_error("usage: bench-step <index.json> [--tokens N] [--video T,H,W] [--audio A] [--uncond-text U] [--steps S] [--layers a..b] [--gpus 0,1] [--block B] "
                                                    "[--ring R] [--read-block-mib M] [--read-threads T] [--timing 0|1] [--vram-experts F] [--reserve-mib M] [--ram-gb G] [--ram-floor-gb G] [--expert-profile P] [--profile-readonly 0|1] [--attn bf16|int8]");
    StepRun R;
    step_layers(o, R);
    Model m({o.pos[0]});
    R.m = &m;
    const std::vector<int> thw = parse_ints(o.get("--video", "32,32,56"));
    if (thw.size() != 3) throw std::runtime_error("--video: T,H,W");
    const int na = o.geti("--audio", 250), nv = thw[0] * thw[1] * thw[2], N = o.geti("--tokens", nv + na + 2000), nu = o.geti("--uncond-text", 400);
    if (N <= nv + na) throw std::runtime_error("--tokens must exceed video + audio tokens (the rest is the cond text)");
    R.steps = o.geti("--steps", 1);
    if (R.steps < 1 || R.steps > 100) throw std::runtime_error("--steps: 1..100");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto randn = [&](size_t n) { std::vector<float> v(n); for (float& e : v) e = nd(rng); return v; };
    R.xv = randn(size_t(nv) * 48);
    R.xa = randn(size_t(na) * 64);
    R.br[0] = make_branch(thw[0], thw[1], thw[2], na, randn(size_t(N - nv - na) * 5120));
    R.br[1] = make_branch(thw[0], thw[1], thw[2], na, randn(size_t(nu) * 5120));
    if (R.ngpu == 1) std::printf("one card: cond branch only, no CFG mix\n");
    std::printf("bench-step: cond %d tokens (%d video, %d audio, %d text), uncond %d, %d step(s) of the 100-step shift-7 schedule, CFG %.1f video / %.1f audio\n", R.br[0].N, nv, na, R.br[0].nt, R.br[1].N,
                R.steps, double(R.gv), double(R.ga));
    return run_step(R);
}

// ======================================================================================================================================
// J6: generate = the whole preview clip.  Same machinery as bench-step (streamed layers, cond / uncond on the two cards, CFG + FlowUniPC on the host),
// but with the real text embeddings, the clip's own initial noise and a schedule of `--steps` steps from its first step; the final latents are written out.
// ======================================================================================================================================
struct OutTensor { std::string name; std::vector<int64_t> shape; const std::vector<float>* data; };   // fp32 only

void write_safetensors(const std::string& path, const std::vector<OutTensor>& ts, const std::vector<std::pair<std::string, std::string>>& meta) {
    std::string h = "{\"__metadata__\":{";
    for (size_t i = 0; i < meta.size(); ++i) h += (i ? ",\"" : "\"") + meta[i].first + "\":\"" + meta[i].second + "\"";
    h += "}";
    uint64_t off = 0;
    for (const OutTensor& t : ts) {
        size_t n = 1;
        for (int64_t d : t.shape) n *= size_t(d);
        if (n != t.data->size()) throw std::runtime_error("write_safetensors: " + t.name + " shape does not match its data");
        h += ",\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) h += (i ? "," : "") + std::to_string(t.shape[i]);
        h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + n * 4) + "]}";
        off += n * 4;
    }
    h += "}";
    while (h.size() % 8) h += ' ';
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    const uint64_t hl = h.size();   // little-endian on every platform this builds on
    bool ok = std::fwrite(&hl, 8, 1, f) == 1 && std::fwrite(h.data(), 1, h.size(), f) == h.size();
    for (const OutTensor& t : ts) ok = ok && std::fwrite(t.data->data(), 4, t.data->size(), f) == t.data->size();
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) throw std::runtime_error("write error on " + path);
}

int cmd_generate(const Opts& o) {
    if (o.pos.size() != 2 || (!o.kv.count("--out") && !o.kv.count("--prepare-only")))
        throw std::runtime_error("usage: generate <index.json> <embeddings.safetensors> --out <latents.safetensors> [--seed S] [--steps N] [--width W] [--height H] [--seconds D] [--gpus 0,1] "
                                 "[--block B] [--ring R] [--read-block-mib M] [--read-threads T] [--timing 0|1] [--budget-mib M] [--prepare-only <inputs.safetensors>] [--vram-experts F] [--reserve-mib M] [--ram-gb G] [--ram-floor-gb G] "
                                 "[--expert-profile P] [--profile-readonly 0|1] [--attn bf16|int8]");
    StepRun R;
    step_layers(o, R);
    if (!R.full || R.ngpu != 2) throw std::runtime_error("generate: the whole model (--layers 0..39) on two cards (--gpus 0,1)");
    R.gen = true;
    R.sched = R.steps = o.geti("--steps", 100);
    if (R.steps < 1 || R.steps > 1000) throw std::runtime_error("--steps: 1..1000");
    const int seed = o.geti("--seed", 42);
    // the clip's geometry as SandAI computes it (Magi2InferenceEngine._resolve_lengths and evaluate): fps 12.5, vae_stride 8 x 16 x 16, patch 1, audio latents at 25 Hz.
    // shortcut: fps / strides / audio rate are the preview's constants, not read from a config; change them here if another model of the family is ever run.
    const double seconds = std::atof(o.get("--seconds", "10").c_str());
    const int width = o.geti("--width", 896), height = o.geti("--height", 512);   // the 540p preset: 896 x 512 -> latent 32 x 56
    const int frames = int(std::nearbyint(seconds * 12.5 * 2));                   // Python round(): ties to even
    const int T = (frames - 1) / 8 + 1, H = height / 16, W = width / 16, na = int(std::nearbyint(seconds * 25.0));
    if (frames < 1 || H < 1 || W < 1 || na < 1) throw std::runtime_error("--seconds / --width / --height: too small");
    const int nv = T * H * W;

    Gold emb(o.pos[1]);
    if (emb.shape("cond").size() != 2 || emb.shape("cond")[1] != 5120 || emb.shape("uncond").size() != 2 || emb.shape("uncond")[1] != 5120)
        throw std::runtime_error("embeddings: cond and uncond must be [L, 5120]");
    if (emb.has("lens")) {
        const std::vector<int64_t> l = emb.i64("lens");
        if (l.size() != 2 || l[0] != emb.shape("cond")[0] || l[1] != emb.shape("uncond")[0]) throw std::runtime_error("embeddings: lens does not match the tensors");
    }
    if (emb.shape("cond")[0] < 1 || emb.shape("uncond")[0] < 1) throw std::runtime_error("embeddings: empty text");   // shortcut: SandAI's no-negative-prompt case (0 uncond tokens) is not run here; the preview config uses a negative prompt

    // initial noise, drawn in SandAI's order: video [1, 48, T, H, W] first, then audio [1, A, 64].
    // shortcut: std::mt19937 + normal_distribution, not torch's CUDA generator (not reproducible off a GPU of the same shape): the same distribution, not the same numbers as SandAI's seed 42.
    std::mt19937 rng{uint32_t(seed)};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> noise_v(size_t(nv) * 48), xa(size_t(na) * 64);
    for (float& e : noise_v) e = nd(rng);
    for (float& e : xa) e = nd(rng);
    R.xv.resize(noise_v.size());   // token layout [(t h w), 48] (SandAI's img2tokens with a 1 x 1 x 1 patch)
    for (int c = 0; c < 48; ++c)
        for (int tok = 0; tok < nv; ++tok) R.xv[size_t(tok) * 48 + size_t(c)] = noise_v[size_t(c) * size_t(nv) + size_t(tok)];
    R.xa = xa;
    R.br[0] = make_branch(T, H, W, na, emb.f32("cond"));
    R.br[1] = make_branch(T, H, W, na, emb.f32("uncond"));

    if (o.kv.count("--prepare-only")) {   // what a check against SandAI needs; returns before any CUDA call
        const Branch& b = R.br[0];
        std::vector<float> modality(b.modality.begin(), b.modality.end()), geom = {float(T), float(H), float(W), float(na), float(b.nt), float(R.br[1].nt)};
        write_safetensors(o.get("--prepare-only", ""), {{"noise_video", {48, T, H, W}, &noise_v}, {"tokens_video", {nv, 48}, &R.xv}, {"audio", {na, 64}, &R.xa},
                                                        {"coords", {b.N, 9}, &b.coords}, {"modality", {b.N}, &modality}, {"geometry", {6}, &geom}},
                          {{"seed", std::to_string(seed)}});
        std::printf("generate --prepare-only: %d x %d x %d video tokens (%d), %d audio, %d + %d text; written to %s\n", T, H, W, nv, na, b.nt, R.br[1].nt, o.get("--prepare-only", "").c_str());
        return 0;
    }

    Model m({o.pos[0]});
    R.m = &m;
    std::printf("generate: seed %d, %d step(s), CFG %.1f video / %.1f audio, video latent 48 x %d x %d x %d (%d tokens), audio %d, text %d cond / %d uncond -> %d / %d tokens per branch\n", seed,
                R.steps, double(R.gv), double(R.ga), T, H, W, nv, na, R.br[0].nt, R.br[1].nt, R.br[0].N, R.br[1].N);
    std::fflush(stdout);
    R.t_run = std::chrono::steady_clock::now();
    const int rc = run_step(R);
    if (rc != 0) return rc;
    std::vector<float> video(R.xv.size());   // back to [48, T, H, W]
    for (int c = 0; c < 48; ++c)
        for (int tok = 0; tok < nv; ++tok) video[size_t(c) * size_t(nv) + size_t(tok)] = R.xv[size_t(tok) * 48 + size_t(c)];
    write_safetensors(o.get("--out", ""), {{"video", {48, T, H, W}, &video}, {"audio", {na, 64}, &R.xa}},
                      {{"seed", std::to_string(seed)}, {"steps", std::to_string(R.steps)}, {"seconds", std::to_string(seconds)}});
    std::printf("generate: latents written to %s\n", o.get("--out", "").c_str());
    return 0;
}

}  // namespace

bool is_ops_command(const std::string& c) {
    return c == "test-ops" || c == "test-mlp" || c == "test-moe" || c == "bench-gemm" || c == "bench-moe" || c == "bench-mma" || c == "bench-quant" || c == "test-attn" || c == "bench-attn" || c == "test-forward" || c == "test-step" || c == "bench-step" || c == "generate";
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
    if (c == "test-step") return cmd_test_step(o);
    if (c == "bench-step") return cmd_bench_step(o);
    if (c == "generate") return cmd_generate(o);
    throw std::runtime_error("unknown command " + c);
}

}  // namespace magi2
