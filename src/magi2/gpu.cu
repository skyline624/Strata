// src/magi2/gpu.cu - see gpu.hpp.  No kernels yet (J1 only moves bytes); it is a .cu so that nvcc, and with it the sm_86 target,
// is part of the strata-magi2 build from the first milestone.
#include "gpu.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace magi2::gpu {

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void use(int device) { ck(cudaSetDevice(device), "cudaSetDevice"); }
}  // namespace

int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { cudaGetLastError(); return 0; }
    return n;
}

MemInfo mem_info(int device) {
    use(device);
    MemInfo m;
    ck(cudaMemGetInfo(&m.free, &m.total), "cudaMemGetInfo");
    return m;
}

void* alloc(int device, size_t bytes) {
    use(device);
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
    return p;
}

void release(int device, void* p) noexcept {
    if (!p) return;
    cudaSetDevice(device);
    cudaFree(p);
}

void h2d(int device, void* dst, const void* src, size_t bytes) {
    use(device);
    ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
}

void d2h(int device, void* dst, const void* src, size_t bytes) {
    use(device);
    ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
}

void* pinned_alloc(size_t bytes) {
    void* p = nullptr;
    ck(cudaHostAlloc(&p, bytes, cudaHostAllocPortable), "cudaHostAlloc");   // portable: the J5 ring is read by the DMA engines of both cards
    return p;
}

void pinned_release(void* p) noexcept {
    if (p) cudaFreeHost(p);
}

}  // namespace magi2::gpu
