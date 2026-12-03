#pragma once
// serveur-ia: sleep.  SLEEP / WAKE of the --serve engine: the model leaves the GPUs (its big device allocations go back to
// the driver) and comes back in seconds, every device address unchanged - so the captured CUDA graphs, the WeightRef
// pointers, the packed-Q8 registry and the rope tables stay valid.
//
// How: a big allocation made through `alloc` is a virtual-memory (driver VMM) region: its address range is reserved once and
// physical memory is mapped into it.  SLEEP copies what must survive to host RAM (Policy::Keep), unmaps and releases the
// physical memory and keeps the reservation; WAKE creates the memory again, maps it at the same address and restores it.
// The driver functions are reached through the runtime's entry-point query (as expert_cache.cpp and vmm.cpp do), so nothing
// links the driver library.  CUDA only: under HIP / Metal the functions below are plain cudaMalloc / cudaFree and
// sleep_all refuses.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace strata::core::sleep_pool {

enum class Policy {
    Keep,      ///< copied to host RAM at SLEEP and back at WAKE (weights)
    Discard,   ///< dropped at SLEEP, zero at WAKE (scratch the next request rewrites)
    Experts,   ///< as Discard; the caller refills the expert slots from the host's expert source after WAKE
};

struct Report {
    std::vector<std::pair<int, int64_t>> freed_mib;   ///< per device (ascending): the MiB SLEEP gave back, as the card reports
    uint64_t host_bytes = 0;                          ///< host RAM the copies hold now
    int regions = 0;                                  ///< regions slept
};

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
/// Turns the pool on for the current device (call once, before the first big allocation).  false: no virtual memory
/// management here; `alloc` then stays cudaMalloc and sleep_all refuses.
bool enable();
bool enabled();
/// cudaMalloc, for the current device, as a region the pool can put to sleep.  Under 1 MiB, or when the driver refuses the
/// region, it IS a plain cudaMalloc (that memory stays on the card while asleep).  Same error codes as cudaMalloc.
cudaError_t alloc(void** p, size_t bytes, Policy policy);
template <class T> inline cudaError_t alloc(T** p, size_t bytes, Policy policy) {
    return alloc(reinterpret_cast<void**>(p), bytes, policy);
}
/// cudaFree, for any pointer (a pool region is unmapped and its range returned, whether it is asleep or not).
cudaError_t release(void* p);
/// A Keep region does not copy [p, p + bytes) at SLEEP (it must lie inside one region); WAKE zeroes it.  Ignored otherwise.
void discard_range(const void* p, size_t bytes);
bool asleep();
/// Host RAM a SLEEP now would copy to.
uint64_t host_bytes_needed();
/// Both are idempotent.  The caller has synchronized the devices and nothing runs on them.  On false the pool is as before
/// (SLEEP) or partly awake and can be woken again (WAKE); `err` says why.
bool sleep_all(std::string& err, Report& rep);
bool wake_all(std::string& err, Report& rep);
#else
inline bool enable() { return false; }
inline bool enabled() { return false; }
inline cudaError_t alloc(void** p, size_t bytes, Policy) { return cudaMalloc(p, bytes); }
template <class T> inline cudaError_t alloc(T** p, size_t bytes, Policy policy) {
    return alloc(reinterpret_cast<void**>(p), bytes, policy);
}
inline cudaError_t release(void* p) { return cudaFree(p); }
inline void discard_range(const void*, size_t) {}
inline bool asleep() { return false; }
inline uint64_t host_bytes_needed() { return 0; }
inline bool sleep_all(std::string& err, Report&) { err = "sleep is not supported on this build"; return false; }
inline bool wake_all(std::string&, Report&) { return true; }
#endif

}  // namespace strata::core::sleep_pool
