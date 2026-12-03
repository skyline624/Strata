// serveur-ia: sleep.  See strata/core/sleep_pool.hpp for what this is and why the addresses never move.
#include "strata/core/sleep_pool.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <thread>

#include "strata/core/on_device.hpp"

namespace strata::core::sleep_pool {
namespace {

constexpr size_t kMinBytes = size_t(1) << 20;   // below this a region is not worth a reservation (and the driver rounds it to 2 MiB)

struct Api {
    bool ok = false;
    decltype(&cuDeviceGetAttribute) attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

const Api& api() {
    static Api& a = *new Api;   // never destroyed: caches free their regions from static destructors at exit
    static std::once_flag once;
    std::call_once(once, [] {
        a.ok = resolve("cuDeviceGetAttribute", a.attr) && resolve("cuMemGetAllocationGranularity", a.granularity) &&
               resolve("cuMemAddressReserve", a.reserve) && resolve("cuMemAddressFree", a.free_va) &&
               resolve("cuMemCreate", a.create) && resolve("cuMemRelease", a.release) && resolve("cuMemMap", a.map) &&
               resolve("cuMemUnmap", a.unmap) && resolve("cuMemSetAccess", a.access);
    });
    return a;
}

struct Region {
    uintptr_t base = 0;      // the reserved address == the pointer handed out
    size_t reserved = 0;     // the reservation and the mapping, a whole number of granules
    size_t bytes = 0;        // what the caller asked for
    int dev = 0;
    Policy policy = Policy::Keep;
    unsigned long long handle = 0;
    bool mapped = false;
    std::vector<std::pair<size_t, size_t>> drop;   // Keep: (offset, length) not copied at SLEEP, zeroed at WAKE
    char* host = nullptr;                          // Keep, asleep: the kept bytes back to back
    size_t host_bytes = 0;
};

struct Pool {
    std::mutex mu;
    std::map<uintptr_t, Region> regions;   // by base address
    bool on = false;
    std::atomic<bool> asleep{false};
    uint64_t fallback_bytes = 0;           // big allocations the driver refused: plain cudaMalloc, they stay on the card
    int fallback_said = 0;
};

Pool& pool() {
    static Pool& p = *new Pool;
    return p;
}

CUmemAllocationProp prop_of(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;   // the runtime's ordinal is the driver's
    return prop;
}

bool device_supports_vmm(int dev) {
    int v = 0;
    return api().ok && api().attr(&v, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) dev) == CUDA_SUCCESS && v;
}

// physical memory under the reserved range of `r` (the current device must be r.dev), readable and writable by its
// device and by every peer that can reach it: a cudaMalloc'd buffer would be reachable once peer access is enabled, and
// a mapped one only through this
CUresult map_region(Region& r) {
    const Api& a = api();
    const CUmemAllocationProp prop = prop_of(r.dev);
    CUmemGenericAllocationHandle h = 0;
    CUresult rc = a.create(&h, r.reserved, &prop, 0);
    if (rc != CUDA_SUCCESS) return rc;
    rc = a.map((CUdeviceptr) r.base, r.reserved, 0, h, 0);
    if (rc != CUDA_SUCCESS) {
        a.release(h);
        return rc;
    }
    std::vector<CUmemAccessDesc> d(1);
    d[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d[0].location.id = r.dev;
    d[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { (void) cudaGetLastError(); n = 0; }
    for (int p = 0; p < n; ++p) {
        int can = 0;
        if (p != r.dev && cudaDeviceCanAccessPeer(&can, p, r.dev) == cudaSuccess && can) {
            CUmemAccessDesc x = d[0];
            x.location.id = p;
            d.push_back(x);
        }
        (void) cudaGetLastError();
    }
    rc = a.access((CUdeviceptr) r.base, r.reserved, d.data(), d.size());
    if (rc != CUDA_SUCCESS && d.size() > 1) rc = a.access((CUdeviceptr) r.base, r.reserved, d.data(), 1);   // its own card alone
    if (rc != CUDA_SUCCESS) {
        a.unmap((CUdeviceptr) r.base, r.reserved);
        a.release(h);
        return rc;
    }
    r.handle = h;
    r.mapped = true;
    return CUDA_SUCCESS;
}

// the memory goes back to the driver, the address range stays reserved
CUresult unmap_region(Region& r) {
    const Api& a = api();
    const CUresult rc = a.unmap((CUdeviceptr) r.base, r.reserved);
    if (rc != CUDA_SUCCESS) return rc;
    a.release((CUmemGenericAllocationHandle) r.handle);
    r.handle = 0;
    r.mapped = false;
    return CUDA_SUCCESS;
}

// the pieces of [0, bytes) a Keep region copies: everything but the dropped ranges, as (offset, length)
std::vector<std::pair<size_t, size_t>> kept(const Region& r) {
    std::vector<std::pair<size_t, size_t>> d = r.drop, out;
    std::sort(d.begin(), d.end());
    size_t at = 0;
    for (const auto& [o, n] : d) {
        if (o > at) out.emplace_back(at, o - at);
        at = std::max(at, o + n);
    }
    if (at < r.bytes) out.emplace_back(at, r.bytes - at);
    return out;
}

size_t kept_bytes(const Region& r) {
    size_t t = 0;
    for (const auto& s : kept(r)) t += s.second;
    return t;
}

cudaError_t fallback(void** p, size_t bytes, const char* why) {
    Pool& P = pool();
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e == cudaSuccess) {
        std::lock_guard<std::mutex> lk(P.mu);
        P.fallback_bytes += bytes;
        if (P.fallback_said++ < 4)
            std::fprintf(stderr, "strata sleep: %llu MiB stay on the card while asleep (%s)\n",
                         (unsigned long long) (bytes >> 20), why);
    }
    return e;
}

struct Fail {
    std::mutex mu;
    std::string msg;
    void set(const std::string& s) {
        std::lock_guard<std::mutex> lk(mu);
        if (msg.empty()) msg = s;
    }
    bool any() {
        std::lock_guard<std::mutex> lk(mu);
        return !msg.empty();
    }
};

using Group = std::vector<std::pair<int, std::vector<Region*>>>;

// f(index, device, regions) once per device, the devices in parallel (each on its own thread: its own PCIe link)
template <class F> void run_devices(Group& groups, F f) {
    if (groups.size() <= 1) {
        for (size_t i = 0; i < groups.size(); ++i) f(i, groups[i].first, groups[i].second);
        return;
    }
    std::vector<std::thread> th;
    for (size_t i = 0; i < groups.size(); ++i) th.emplace_back([&f, &groups, i] { f(i, groups[i].first, groups[i].second); });
    for (auto& t : th) t.join();
}

std::string cuda_text(const char* what, int dev, cudaError_t e) {
    (void) cudaGetLastError();
    return std::string("CUDA") + std::to_string(dev) + ": " + what + ": " + cudaGetErrorString(e);
}

// a woken Keep region gets its bytes back (the dropped ranges zero), the others are zero: the current device is r.dev
bool restore(Region& r, std::string& why) {
    if (r.policy != Policy::Keep) {
        const cudaError_t e = cudaMemset((void*) r.base, 0, r.bytes);
        if (e != cudaSuccess) { why = cuda_text("zeroing a region", r.dev, e); return false; }
        return true;
    }
    size_t at = 0;
    for (const auto& [o, n] : kept(r)) {
        const cudaError_t e = cudaMemcpy((void*) (r.base + o), r.host + at, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { why = cuda_text("copying the weights back", r.dev, e); return false; }
        at += n;
    }
    for (const auto& [o, n] : r.drop) {
        const cudaError_t e = cudaMemset((void*) (r.base + o), 0, n);
        if (e != cudaSuccess) { why = cuda_text("zeroing a region", r.dev, e); return false; }
    }
    std::free(r.host);
    r.host = nullptr;
    r.host_bytes = 0;
    return true;
}

}  // namespace

bool enable() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    (void) cudaFree(nullptr);   // the device's context exists before any driver call
    pool().on = device_supports_vmm(dev);   // the other cards are judged by their first region (the driver may refuse: cudaMalloc)
    return pool().on;
}

bool enabled() { return pool().on; }
bool asleep() { return pool().asleep.load(); }

cudaError_t alloc(void** p, size_t bytes, Policy policy) {
    Pool& P = pool();
    if (!P.on || bytes < kMinBytes) return cudaMalloc(p, bytes);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return cudaMalloc(p, bytes); }
    (void) cudaFree(nullptr);
    const Api& a = api();
    const CUmemAllocationProp prop = prop_of(dev);
    size_t gran = 0;
    if (a.granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || gran == 0)
        return fallback(p, bytes, "no allocation granularity");
    Region r;
    r.dev = dev;
    r.policy = policy;
    r.bytes = bytes;
    r.reserved = (bytes + gran - 1) / gran * gran;
    CUdeviceptr va = 0;
    if (a.reserve(&va, r.reserved, 0, 0, 0) != CUDA_SUCCESS) return fallback(p, bytes, "no address range");
    r.base = (uintptr_t) va;
    if (map_region(r) != CUDA_SUCCESS) {   // out of VRAM most of the time: cudaMalloc then fails the same way, with its own error
        a.free_va(va, r.reserved);
        return fallback(p, bytes, "the driver refused the mapping");
    }
    {
        std::lock_guard<std::mutex> lk(P.mu);
        P.regions.emplace(r.base, std::move(r));
    }
    *p = (void*) va;
    return cudaSuccess;
}

cudaError_t release(void* p) {
    if (p == nullptr) return cudaSuccess;
    Pool& P = pool();
    Region r;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        const auto it = P.regions.find((uintptr_t) p);
        if (it != P.regions.end()) {
            r = std::move(it->second);
            P.regions.erase(it);
            found = true;
        }
    }
    if (!found) return cudaFree(p);
    std::free(r.host);
    const OnDevice on(r.dev);
    if (r.mapped) {
        (void) cudaDeviceSynchronize();   // cudaFree's own wait: nothing may still read the memory
        unmap_region(r);
    }
    api().free_va((CUdeviceptr) r.base, r.reserved);
    (void) cudaGetLastError();
    return cudaSuccess;
}

void discard_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    Pool& P = pool();
    std::lock_guard<std::mutex> lk(P.mu);
    const uintptr_t at = (uintptr_t) p;
    auto it = P.regions.upper_bound(at);
    if (it == P.regions.begin()) return;
    Region& r = (--it)->second;
    if (r.policy != Policy::Keep || at + bytes > r.base + r.bytes) return;
    r.drop.emplace_back(at - r.base, bytes);
}

uint64_t host_bytes_needed() {
    Pool& P = pool();
    std::lock_guard<std::mutex> lk(P.mu);
    uint64_t t = 0;
    for (const auto& [base, r] : P.regions)
        if (r.mapped && r.policy == Policy::Keep) t += kept_bytes(r);
    return t;
}

bool sleep_all(std::string& err, Report& rep) {
    Pool& P = pool();
    std::lock_guard<std::mutex> lk(P.mu);
    rep = Report{};
    if (!P.on) {
        err = "sleep is off (this GPU or driver has no virtual memory management, or STRATA_SLEEP=0)";
        return false;
    }
    if (P.asleep.load()) return true;
    std::map<int, std::vector<Region*>> by_dev;
    for (auto& [base, r] : P.regions)
        if (r.mapped) by_dev[r.dev].push_back(&r);
    Group groups(by_dev.begin(), by_dev.end());
    std::vector<int64_t> before(groups.size(), 0), after(groups.size(), 0);
    Fail fail;
    // 1. everything that must survive goes to host RAM while all of it is still mapped: a failure here changes nothing
    run_devices(groups, [&](size_t gi, int dev, std::vector<Region*>& list) {
        const OnDevice on(dev);
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) before[gi] = (int64_t) f; else (void) cudaGetLastError();
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { fail.set(cuda_text("synchronizing", dev, se)); return; }
        for (Region* r : list) {
            if (r->policy != Policy::Keep) continue;
            const size_t total = kept_bytes(*r);
            if (total == 0) continue;
            r->host = static_cast<char*>(std::malloc(total));
            if (r->host == nullptr) { fail.set("no host RAM for the copy of " + std::to_string(total >> 20) + " MiB"); return; }
            r->host_bytes = total;
            size_t at = 0;
            for (const auto& [o, n] : kept(*r)) {
                const cudaError_t e = cudaMemcpy(r->host + at, (const void*) (r->base + o), n, cudaMemcpyDeviceToHost);
                if (e != cudaSuccess) { fail.set(cuda_text("copying the weights out", dev, e)); return; }
                at += n;
            }
        }
    });
    if (fail.any()) {
        for (auto& [base, r] : P.regions) {
            std::free(r.host);
            r.host = nullptr;
            r.host_bytes = 0;
        }
        err = fail.msg;
        return false;
    }
    // 2. the physical memory goes back to the driver; the address ranges stay.  A region the driver will not unmap stays
    // mapped as it is (its copy is dropped): it only costs VRAM
    std::atomic<int> slept{0}, stuck{0};
    run_devices(groups, [&](size_t gi, int dev, std::vector<Region*>& list) {
        const OnDevice on(dev);
        for (Region* r : list) {
            if (unmap_region(*r) == CUDA_SUCCESS) {
                ++slept;
            } else {
                ++stuck;
                std::free(r->host);
                r->host = nullptr;
                r->host_bytes = 0;
            }
        }
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) after[gi] = (int64_t) f; else (void) cudaGetLastError();
    });
    for (size_t i = 0; i < groups.size(); ++i) rep.freed_mib.emplace_back(groups[i].first, (after[i] - before[i]) >> 20);
    for (const auto& [base, r] : P.regions) rep.host_bytes += r.host_bytes;
    rep.regions = slept.load();
    if (stuck.load() > 0)
        std::fprintf(stderr, "strata sleep: %d region(s) could not be unmapped and stay on the card\n", stuck.load());
    if (P.fallback_bytes > 0)
        std::fprintf(stderr, "strata sleep: %llu MiB were allocated outside the pool and stay on the card\n",
                     (unsigned long long) (P.fallback_bytes >> 20));
    P.asleep = true;
    return true;
}

bool wake_all(std::string& err, Report& rep) {
    Pool& P = pool();
    std::lock_guard<std::mutex> lk(P.mu);
    rep = Report{};
    if (!P.asleep.load()) return true;
    std::map<int, std::vector<Region*>> by_dev;
    for (auto& [base, r] : P.regions)
        if (!r.mapped) by_dev[r.dev].push_back(&r);
    Group groups(by_dev.begin(), by_dev.end());
    Fail fail;
    std::atomic<int> woken{0};
    // a region is mapped and restored in one go; one that fails is left unmapped (its copy kept), so a second WAKE goes on from there
    run_devices(groups, [&](size_t, int dev, std::vector<Region*>& list) {
        const OnDevice on(dev);
        (void) cudaFree(nullptr);
        for (Region* r : list) {
            const CUresult rc = map_region(*r);
            if (rc != CUDA_SUCCESS) {
                fail.set("CUDA" + std::to_string(dev) + ": " + std::to_string(r->bytes >> 20) +
                         " MiB of VRAM could not be mapped again (driver code " + std::to_string((int) rc) +
                         "): is another program holding the card?");
                return;
            }
            std::string why;
            if (!restore(*r, why)) {
                unmap_region(*r);
                fail.set(why);
                return;
            }
            ++woken;
        }
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) fail.set(cuda_text("synchronizing", dev, e));
    });
    rep.regions = woken.load();
    if (fail.any()) {
        err = fail.msg;
        return false;
    }
    P.asleep = false;
    return true;
}

}  // namespace strata::core::sleep_pool
#endif
