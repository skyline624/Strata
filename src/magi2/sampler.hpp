// src/magi2/sampler.hpp - the MAGI-2 preview sampler on the host (J5): SandAI's FlowUniPCMultistepScheduler (inference/pipeline/sampler.py)
// and the CFG mix of Magi2PreviewSampler.cfg_velocity.  Plain C++, float32 like the torch CPU tensors, no CUDA: the velocity of a step is
// 2.8 M values, the host does it in a few ms.  tools/magi2_ref/sampler_golden.py produces the goldens `strata-magi2 test-sampler` compares to.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace magi2 {

// The preview's settings: flow prediction, predict_x0, UniPC bh2, solver_order 2, lower_order_final, corrector on at every step, final sigma 0, no
// thresholding.  Construct, then call step() steps() times with the model output at the current sample.
class FlowUniPC {
public:
    FlowUniPC(int steps, double shift);                                    // the constructor's defaults, then set_timesteps(steps, shift=shift)
    int steps() const { return int(timesteps_.size()); }
    const std::vector<float>& sigmas() const { return sigmas_; }           // steps() + 1 values, the last is 0
    const std::vector<int64_t>& timesteps() const { return timesteps_; }   // int(sigma * 1000): the model gets t / 1000
    void begin(int index) { index_ = index; }   // start at schedule position `index` (scheduler._init_step_index): the first step then has order 1
    // v: the (CFG-mixed) velocity at x, n values.  x (n values) becomes the sample of the next sigma.
    void step(const float* v, float* x, size_t n);

private:
    std::vector<float> sigmas_;
    std::vector<int64_t> timesteps_;
    int index_ = 0, lower_order_nums_ = 0, this_order_ = 0;
    std::vector<float> m_[2], conv_, last_;   // the last two converted outputs (m_[1] the newest), the output being converted, the sample before the last predictor
    bool have_last_ = false;
};

// out = uncond + scale * (cond - uncond), the order of operations of cfg_velocity (no skimmed CFG, no rescale: both off in the preview config)
void cfg_mix(const float* cond, const float* uncond, float scale, float* out, size_t n);

// `strata-magi2 test-sampler <sampler golden.safetensors>`: schedules, then every step of several runs, against SandAI's scheduler.  No GPU.
int run_sampler_test(const std::vector<std::string>& args);

}  // namespace magi2
