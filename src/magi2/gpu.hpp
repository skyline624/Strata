// src/magi2/gpu.hpp - the few CUDA runtime calls strata-magi2 needs, behind a header with no CUDA include, so the host-side
// files (safetensors, weights, main) stay plain C++.  Every call throws std::runtime_error on a CUDA error.
#pragma once

#include <cstddef>

namespace magi2::gpu {

struct MemInfo { size_t free = 0, total = 0; };

int device_count();                       // 0 when there is no usable driver
MemInfo mem_info(int device);             // creates the CUDA context of `device` if it has none
void* alloc(int device, size_t bytes);
void release(int device, void* p) noexcept;
void h2d(int device, void* dst, const void* src, size_t bytes);   // synchronous
void d2h(int device, void* dst, const void* src, size_t bytes);   // synchronous
void* pinned_alloc(size_t bytes);
void pinned_release(void* p) noexcept;

}  // namespace magi2::gpu
