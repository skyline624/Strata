// src/magi2/stream.cpp - see stream.hpp.
#include "stream.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

#include "gpu.hpp"

namespace magi2 {

namespace {

constexpr uint64_t kPage = 4096;
constexpr uint64_t kMergeGap = 1u << 20;   // two ranges closer than this are read as one: the bytes between are cheaper to read than a second call

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

std::vector<Extent> layer_extents(const Model& m, int layer, uint64_t& host_bytes, bool routed_only) {
    auto it = m.layers.find(layer);
    if (it == m.layers.end()) throw std::runtime_error("no tensors for layer " + std::to_string(layer));
    std::vector<Extent> ext;
    for (int i : it->second) {
        const Tensor& t = m.tensors[size_t(i)];
        if (t.info.nbytes == 0 || (routed_only && !is_routed_expert(t))) continue;
        ext.push_back({t.shard, t.info.offset / kPage * kPage, (t.info.offset + t.info.nbytes + kPage - 1) / kPage * kPage, 0});
    }
    std::sort(ext.begin(), ext.end(), [](const Extent& a, const Extent& b) { return a.shard != b.shard ? a.shard < b.shard : a.begin < b.begin; });
    std::vector<Extent> merged;
    for (const Extent& e : ext) {
        if (!merged.empty() && merged.back().shard == e.shard && e.begin <= merged.back().end + kMergeGap) merged.back().end = std::max(merged.back().end, e.end);
        else merged.push_back(e);
    }
    host_bytes = 0;
    for (Extent& e : merged) { e.host = host_bytes; host_bytes += e.end - e.begin; }
    return merged;
}

const uint8_t* host_tensor(const std::vector<Extent>& ext, const uint8_t* buf, const Tensor& t) {
    for (const Extent& e : ext)
        if (e.shard == t.shard && e.begin <= t.info.offset && t.info.offset + t.info.nbytes <= e.end) return buf + e.host + (t.info.offset - e.begin);
    throw std::runtime_error(t.info.name + ": not inside the host copy of its layer");
}

LayerRing::LayerRing(const Model& m, const std::vector<int>& sequence, int slots, int consumers, size_t block, int threads, bool pinned, bool routed_only)
    : m_(m), order_(sequence), total_(long(sequence.size())), slots_(slots), consumers_(consumers), threads_(threads), block_(block), pinned_(pinned) {
    if (sequence.empty() || slots < 2 || consumers < 1 || threads < 1 || block == 0 || block % kPage) throw std::runtime_error("LayerRing: bad arguments");
    std::map<int, std::pair<std::vector<Extent>, uint64_t>> seen;   // the extents of a layer are worked out once, whatever the number of times it is read
    for (int l : order_) {
        auto it = seen.find(l);
        if (it == seen.end()) {
            uint64_t hb = 0;
            std::vector<Extent> e = layer_extents(m, l, hb, routed_only);
            it = seen.emplace(l, std::make_pair(std::move(e), hb)).first;
        }
        ext_.push_back(it->second.first);
        slot_bytes_ = std::max<size_t>(slot_bytes_, size_t(it->second.second));
    }
    for (const Shard& s : m.shards) {
        const int fd = ::open(s.path.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0) { for (int f : fd_) ::close(f); throw std::runtime_error(s.path + ": cannot open with O_DIRECT"); }
        fd_.push_back(fd);
    }
    slot_.resize(size_t(slots));
    stats_.resize(size_t(total_));
    try {
        for (int i = 0; i < slots; ++i) buf_.push_back(static_cast<uint8_t*>(pinned ? gpu::pinned_alloc(slot_bytes_) : std::aligned_alloc(kPage, slot_bytes_)));
    } catch (...) {
        for (uint8_t* b : buf_) free_buf(b);
        for (int f : fd_) ::close(f);
        throw;
    }
}

void LayerRing::free_buf(uint8_t* b) {
    if (pinned_) gpu::pinned_release(b);
    else std::free(b);
}

LayerRing::~LayerRing() {
    abort();
    if (reader_.joinable()) reader_.join();
    for (uint8_t* b : buf_) free_buf(b);
    for (int f : fd_) ::close(f);
}

void LayerRing::start() {
    t_start_ = now();
    reader_ = std::thread([this] { run(); });
}

void LayerRing::abort() {
    { std::lock_guard<std::mutex> lk(mu_); abort_ = true; }
    cv_.notify_all();
}

const std::vector<Extent>& LayerRing::extents(int layer) const {
    for (size_t i = 0; i < order_.size(); ++i) if (order_[i] == layer) return ext_[i];
    throw std::runtime_error("LayerRing: layer " + std::to_string(layer) + " is not in the order");
}

const uint8_t* LayerRing::acquire(long seq, double* waited) {
    const double t0 = now();
    std::unique_lock<std::mutex> lk(mu_);
    const size_t k = size_t(seq % slots_);
    cv_.wait(lk, [&] { return abort_ || (slot_[k].seq == seq && slot_[k].ready); });
    if (abort_) throw std::runtime_error("layer ring aborted" + (error_.empty() ? std::string() : ": " + error_));
    if (waited) *waited = now() - t0;
    return buf_[k];
}

void LayerRing::release(long seq) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        Slot& s = slot_[size_t(seq % slots_)];
        if (s.seq != seq || s.users <= 0) throw std::runtime_error("LayerRing::release: sequence " + std::to_string(seq) + " is not held");
        if (--s.users == 0) { s.seq = -1; s.ready = false; }
    }
    cv_.notify_all();
}

ReadStat LayerRing::stat(long seq) const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_[size_t(seq)];
}

void LayerRing::read_layer(int pos, uint8_t* dst, uint64_t* bytes) {
    struct Job { int fd; uint64_t off; uint8_t* dst; uint64_t len, file_size; };
    std::vector<Job> jobs;
    for (const Extent& e : ext_[size_t(pos)])
        for (uint64_t o = e.begin; o < e.end; o += block_)
            jobs.push_back({fd_[size_t(e.shard)], o, dst + e.host + (o - e.begin), std::min<uint64_t>(block_, e.end - o), m_.shards[size_t(e.shard)].file_size});
    // shortcut: the reader threads of a layer join before the next layer starts (a small bubble per layer); read across layers if the disk ever shows idle gaps
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> got{0};
    std::string err;
    std::mutex err_mu;
    auto work = [&] {
        for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
            const Job& jb = jobs[j];
            uint64_t done = 0;
            while (done < jb.len) {
                const ssize_t r = ::pread(jb.fd, jb.dst + done, size_t(jb.len - done), off_t(jb.off + done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    std::lock_guard<std::mutex> lk(err_mu);
                    err = std::string("pread: ") + std::strerror(errno);
                    return;
                }
                if (r == 0) break;   // end of file: the last range of a shard is rounded up past it
                done += uint64_t(r);
                if (done % kPage && jb.off + done < jb.file_size) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    err = "short O_DIRECT read inside the file";
                    return;
                }
            }
            if (done < jb.len && jb.off + done < jb.file_size) {
                std::lock_guard<std::mutex> lk(err_mu);
                err = "unexpected end of read";
                return;
            }
            got += done;
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < threads_; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    if (!err.empty()) throw std::runtime_error(err + " (layer " + std::to_string(order_[size_t(pos)]) + ")");
    *bytes = got;
}

void LayerRing::run() {
    try {
        for (long seq = 0; seq < total_; ++seq) {
            const size_t k = size_t(seq % slots_), pos = size_t(seq);
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return abort_ || slot_[k].seq == -1; });   // the previous occupant of the slot (seq - slots_) is released
                if (abort_) return;
            }
            ReadStat st;
            st.layer = order_[pos];
            st.t0 = now() - t_start_;
            read_layer(int(pos), buf_[k], &st.bytes);
            st.t1 = now() - t_start_;
            {
                std::lock_guard<std::mutex> lk(mu_);
                stats_[size_t(seq)] = st;
                slot_[k].seq = seq;
                slot_[k].ready = true;
                slot_[k].users = consumers_;
            }
            cv_.notify_all();
        }
    } catch (const std::exception& e) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            error_ = e.what();
            abort_ = true;
        }
        cv_.notify_all();
    }
}

int run_ring_test(const std::vector<std::string>& args) {
    if (args.empty()) throw std::runtime_error("usage: test-ring <index.json | shard...> [--layers 0,38,-1]   (-1 = the adapters)");
    std::vector<std::string> files;
    std::vector<int> order;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--layers" && i + 1 < args.size()) {
            const std::string& v = args[++i];
            for (size_t p = 0; p < v.size();) {
                order.push_back(std::atoi(v.c_str() + p));
                const size_t c = v.find(',', p);
                p = c == std::string::npos ? v.size() : c + 1;
            }
        } else files.push_back(args[i]);
    }
    if (order.empty()) order = {0, kNoLayer, 38};
    Model m(files);
    int bad = 0;
    for (int l : order) {   // where each layer sits: the extents the reader will ask for
        uint64_t hb = 0;
        const std::vector<Extent> ext = layer_extents(m, l, hb);
        std::printf("layer %d: %zu bytes in the file, %zu range(s):", l, size_t(m.layer_bytes(l)), ext.size());
        for (const Extent& e : ext) std::printf(" shard %d [%llu, %llu)", e.shard, (unsigned long long)e.begin, (unsigned long long)e.end);
        std::printf(" -> %.1f MiB read\n", double(hb) / (1 << 20));
    }
    LayerRing ring(m, order, 2, 1, size_t(32) << 20, 2, false);
    ring.start();
    double bytes = 0, secs = 0;
    for (long seq = 0; seq < ring.sequences(); ++seq) {
        double w = 0;
        const uint8_t* buf = ring.acquire(seq, &w);
        const ReadStat st = ring.stat(seq);
        const int l = st.layer;
        size_t n = 0, diff = 0;
        for (int i : m.layers.at(l)) {
            const Tensor& t = m.tensors[size_t(i)];
            ++n;
            if (std::memcmp(host_tensor(ring.extents(l), buf, t), t.data, size_t(t.info.nbytes))) { ++diff; std::printf("  DIFFERS: %s\n", t.info.name.c_str()); }
        }
        ring.release(seq);
        m.drop_cache(l);   // the comparison read the layer through the mapping
        bad += diff != 0;
        bytes += double(st.bytes);
        secs += st.t1 - st.t0;
        std::printf("layer %d: %zu tensors, %zu differ; read %.0f MiB in %.2f s = %.2f GB/s\n", l, n, diff, double(st.bytes) / (1 << 20), st.t1 - st.t0, double(st.bytes) * 1e-9 / std::max(st.t1 - st.t0, 1e-9));
    }
    std::printf("test-ring: %s (%.2f GB read, %.2f GB/s on average)\n", bad ? "FAILED" : "every tensor identical to the mapped file", bytes * 1e-9, bytes * 1e-9 / std::max(secs, 1e-9));
    return bad ? 1 : 0;
}

}  // namespace magi2
