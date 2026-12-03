// src/magi2/sampler.cpp - see sampler.hpp.  Line by line from FlowUniPCMultistepScheduler (inference/pipeline/sampler.py): set_timesteps, convert_model_output,
// multistep_uni_c_bh_update (corrector), multistep_uni_p_bh_update (predictor), step.  Scalars are float32 like the 0-dim torch tensors, the schedule is float64 like numpy.
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "weights.hpp"

namespace magi2 {

namespace {

constexpr int kSolverOrder = 2;

float lambda_of(float sigma) { return std::log(1.0f - sigma) - std::log(sigma); }   // log(alpha) - log(sigma), alpha = 1 - sigma

// h, h_phi_1 = expm1(-h), B_h = expm1(-h) (bh2) and b[k] of the R rho = b system, as the update functions compute them (predict_x0: hh = -h)
struct Bh {
    float h = 0, h_phi_1 = 0, B_h = 0, b[kSolverOrder] = {};
};
Bh bh_coefs(float lambda_t, float lambda_s0) {
    Bh r;
    r.h = lambda_t - lambda_s0;
    const float hh = -r.h;
    r.h_phi_1 = std::expm1(hh);
    float h_phi_k = r.h_phi_1 / hh - 1.0f;
    r.B_h = std::expm1(hh);
    int factorial = 1;
    for (int i = 1; i <= kSolverOrder; ++i) {
        r.b[i - 1] = h_phi_k * float(factorial) / r.B_h;
        factorial *= i + 1;
        h_phi_k = h_phi_k / hh - float(1.0 / factorial);
    }
    return r;
}

// solve [[1, 1], [rk, 1]] rho = b with partial pivoting (torch.linalg.solve on the 2x2 R of order 2)
void solve2(float rk, const float* b, float* rho) {
    float a00 = 1, a01 = 1, a10 = rk, a11 = 1, b0 = b[0], b1 = b[1];
    if (std::fabs(a10) > std::fabs(a00)) { std::swap(a00, a10); std::swap(a01, a11); std::swap(b0, b1); }
    const float l = a10 / a00, u11 = a11 - l * a01, y1 = b1 - l * b0;
    rho[1] = y1 / u11;
    rho[0] = (b0 - a01 * rho[1]) / a00;
}

}  // namespace

FlowUniPC::FlowUniPC(int steps, double shift) {
    if (steps < 1) throw std::runtime_error("FlowUniPC: steps must be at least 1");
    // __init__: alphas = linspace(1, 1/1000, 1000)[::-1], sigmas = 1 - alphas as float32, shifted by the config's shift (1.0: unchanged): 0.999 ... 0
    const double sigma_max = double(float(1.0 - 1.0 / 1000.0)), sigma_min = 0.0;
    // set_timesteps: np.linspace(sigma_max, sigma_min, steps + 1)[:-1] = i * step + start, then s -> shift s / (1 + (shift - 1) s)
    const double step = (sigma_min - sigma_max) / double(steps);
    for (int i = 0; i < steps; ++i) {
        const double s = double(i) * step + sigma_max;
        const double sh = shift * s / (1 + (shift - 1) * s);
        timesteps_.push_back(int64_t(sh * 1000.0));   // .to(torch.int64) truncates
        sigmas_.push_back(float(sh));
    }
    sigmas_.push_back(0.0f);
}

void FlowUniPC::step(const float* v, float* x, size_t n) {
    const int i = index_;
    if (i >= steps()) throw std::runtime_error("FlowUniPC::step called more than steps() times");
    const float sigma = sigmas_[size_t(i)];
    conv_.resize(n);
    for (size_t k = 0; k < n; ++k) conv_[k] = x[k] - sigma * v[k];   // convert_model_output: x0 = sample - sigma * v

    if (i > 0 && have_last_) {   // UniC: corrects the sample of this step with the output just computed, from the sample before the last predictor
        const int order = this_order_;
        const float sigma_s0 = sigmas_[size_t(i - 1)];
        const float alpha_t = 1.0f - sigma, l_t = lambda_of(sigma), l_s0 = lambda_of(sigma_s0);
        const Bh c = bh_coefs(l_t, l_s0);
        float rk = 1.0f, rho[2] = {0.5f, 0.5f};
        if (order == 2) {
            rk = (lambda_of(sigmas_[size_t(i - 2)]) - l_s0) / c.h;
            solve2(rk, c.b, rho);
        }
        const float ratio = sigma / sigma_s0, a_h = alpha_t * c.h_phi_1, a_B = alpha_t * c.B_h;
        const std::vector<float>& m0 = m_[1];
        const std::vector<float>& mi = m_[0];
        for (size_t k = 0; k < n; ++k) {
            const float d1t = conv_[k] - m0[k];
            const float corr = order == 2 ? rho[0] * ((mi[k] - m0[k]) / rk) + rho[1] * d1t : rho[1] * d1t;
            x[k] = ratio * last_[k] - a_h * m0[k] - a_B * corr;
        }
    }

    m_[0].swap(m_[1]);
    m_[1].swap(conv_);
    int order = std::min(kSolverOrder, steps() - i);   // lower_order_final
    this_order_ = std::min(order, lower_order_nums_ + 1);   // warm-up of the multistep
    last_.assign(x, x + n);
    have_last_ = true;

    {   // UniP: x at sigma[i + 1] from the sample at sigma[i]
        order = this_order_;
        const float sigma_t = sigmas_[size_t(i + 1)];
        const float alpha_t = 1.0f - sigma_t, l_t = lambda_of(sigma_t), l_s0 = lambda_of(sigma);
        const Bh c = bh_coefs(l_t, l_s0);
        const float ratio = sigma_t / sigma, a_h = alpha_t * c.h_phi_1, a_B = alpha_t * c.B_h;
        const std::vector<float>& m0 = m_[1];
        if (order == 2) {
            const float rk = (lambda_of(sigmas_[size_t(i - 1)]) - l_s0) / c.h;
            const std::vector<float>& mi = m_[0];
            for (size_t k = 0; k < n; ++k) x[k] = ratio * x[k] - a_h * m0[k] - a_B * (0.5f * ((mi[k] - m0[k]) / rk));
        } else {
            for (size_t k = 0; k < n; ++k) x[k] = ratio * x[k] - a_h * m0[k];
        }
    }
    if (lower_order_nums_ < kSolverOrder) ++lower_order_nums_;
    ++index_;
}

void cfg_mix(const float* cond, const float* uncond, float scale, float* out, size_t n) {
    for (size_t k = 0; k < n; ++k) out[k] = uncond[k] + scale * (cond[k] - uncond[k]);
}

namespace {

std::vector<float> read_f32(const Model& m, const std::string& name) {
    const int i = m.find(name);
    if (i < 0) throw std::runtime_error("golden tensor missing: " + name);
    const Tensor& t = m.tensors[size_t(i)];
    if (t.info.dtype != DType::F32) throw std::runtime_error(name + ": not fp32");
    std::vector<float> o(size_t(t.info.nbytes) / 4);
    std::memcpy(o.data(), t.data, size_t(t.info.nbytes));
    return o;
}
std::vector<int64_t> read_i64(const Model& m, const std::string& name) {
    const int i = m.find(name);
    if (i < 0) throw std::runtime_error("golden tensor missing: " + name);
    const Tensor& t = m.tensors[size_t(i)];
    if (t.info.dtype != DType::I64) throw std::runtime_error(name + ": not int64");
    std::vector<int64_t> o(size_t(t.info.nbytes) / 8);
    std::memcpy(o.data(), t.data, size_t(t.info.nbytes));
    return o;
}

}  // namespace

int run_sampler_test(const std::vector<std::string>& args) {
    if (args.size() != 1) throw std::runtime_error("usage: test-sampler <sampler golden.safetensors>");
    Model m({args[0]});
    int rc = 0;
    // rel L2 of the sample after any step.  The two sides differ by the libm's log / expm1 (1 ulp), amplified by the cancellations of h_phi_k = expm1(-h) / (-h) - 1 over 100 steps:
    // 7.6e-6 and 9.9e-6 measured, while torch's own float32 run is 1.1e-5 and 1.5e-5 from its float64 run (same inputs), so 2e-5.
    constexpr double kTol = 2e-5;
    for (int c = 0; m.find("c" + std::to_string(c) + "_steps") >= 0; ++c) {
        const std::string p = "c" + std::to_string(c) + "_";
        const int steps = int(read_i64(m, p + "steps")[0]);
        const double shift = double(read_f32(m, p + "shift")[0]);
        const float scale = read_f32(m, p + "scale")[0];
        const std::vector<float> sig = read_f32(m, p + "sigmas"), x0 = read_f32(m, p + "x0"), vc = read_f32(m, p + "vc"), vu = read_f32(m, p + "vu"), xs = read_f32(m, p + "x");
        const std::vector<int64_t> ts = read_i64(m, p + "timesteps");
        const size_t n = x0.size();
        if (vc.size() != n * size_t(steps) || vu.size() != vc.size() || xs.size() != vc.size()) throw std::runtime_error(p + ": bad shapes");

        FlowUniPC s(steps, shift);
        const bool same_sigmas = s.sigmas().size() == sig.size() && !std::memcmp(s.sigmas().data(), sig.data(), sig.size() * sizeof(float));
        const bool same_ts = s.timesteps() == ts;
        std::vector<float> x = x0, v(n);
        double worst = 0, worst_abs = 0;
        int worst_step = 0;
        for (int i = 0; i < steps; ++i) {
            cfg_mix(&vc[size_t(i) * n], &vu[size_t(i) * n], scale, v.data(), n);
            s.step(v.data(), x.data(), n);
            double d2 = 0, r2 = 0;
            for (size_t k = 0; k < n; ++k) {
                const double r = double(xs[size_t(i) * n + k]), d = double(x[k]) - r;
                d2 += d * d;
                r2 += r * r;
                worst_abs = std::max(worst_abs, std::fabs(d));
            }
            const double rel = r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
            if (rel > worst) { worst = rel; worst_step = i; }
        }
        const bool ok = same_sigmas && same_ts && worst <= kTol;
        std::printf("case %d: %d steps, shift %g, cfg %g, n=%zu: sigmas %s, timesteps %s, sample after each step: worst rel L2 %.2e (step %d), max_abs %.2e  %s\n", c, steps, shift,
                    double(scale), n, same_sigmas ? "identical" : "DIFFER", same_ts ? "identical" : "DIFFER", worst, worst_step, worst_abs, ok ? "ok" : "OVER TOLERANCE");
        rc |= !ok;
    }
    std::printf("test-sampler: %s\n", rc ? "FAILED" : "all cases within 2e-5 of SandAI's FlowUniPCMultistepScheduler");
    return rc;
}

}  // namespace magi2
