// src/magi2/stream.hpp - J5: the weights of one layer read once from the shard files (O_DIRECT, big aligned blocks, no page cache) into a ring of pinned host buffers,
// from where every card copies them with cudaMemcpyAsync.  One reader for all the consumers: a layer crosses the disk once per pass, whatever the number of cards.
//
// Plain C++ (the pinned allocation goes through gpu.hpp).  Layers are read strictly in the order of the `sequence` given; sequence number `seq` is layer sequence[seq].
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "weights.hpp"

namespace magi2 {

// A file range holding tensors of one layer, [begin, end) rounded to 4096 (O_DIRECT).  A host copy of the layer holds its ranges one after the other:
// `host` is where this range starts in the buffer (a multiple of 4096).  Real checkpoints have one range per shard the layer touches.
struct Extent { int shard; uint64_t begin, end, host; };

// routed_only: just the six routed-expert tensors of an MoE layer (J5: the rest of the layer is resident on the cards)
std::vector<Extent> layer_extents(const Model& m, int layer, uint64_t& host_bytes, bool routed_only = false);
// where tensor `t` sits in a host copy `buf` of `ext`; throws when it lies outside
const uint8_t* host_tensor(const std::vector<Extent>& ext, const uint8_t* buf, const Tensor& t);

struct ReadStat { int layer = -1; double t0 = 0, t1 = 0; uint64_t bytes = 0; };   // seconds since start(), bytes read from the disk (alignment included)

class LayerRing {
public:
    // sequence: the layers to read, one entry per sequence number (the same layer may come many times, a layer a pass does not need is simply left out);
    // slots: pinned buffers (each as big as the biggest layer of `sequence`); consumers: how many threads acquire and release every sequence number;
    // block: bytes per read call (multiple of 4096); threads: parallel readers inside one layer; pinned false: plain aligned memory (test-ring, no CUDA call)
    LayerRing(const Model& m, const std::vector<int>& sequence, int slots, int consumers, size_t block, int threads, bool pinned = true, bool routed_only = false);
    ~LayerRing();
    LayerRing(const LayerRing&) = delete;
    LayerRing& operator=(const LayerRing&) = delete;

    void start();                                         // launches the reader thread
    const uint8_t* acquire(long seq, double* waited);     // blocks until sequence `seq` is in memory (`waited`: seconds spent blocked); throws after abort() or a read error
    void release(long seq);                               // this consumer is done with it; the slot is refilled when all consumers have released it
    void abort();                                         // wakes every waiter with an exception
    const std::vector<Extent>& extents(int layer) const;
    size_t pinned_bytes() const { return slot_bytes_ * size_t(slots_); }
    long sequences() const { return total_; }
    ReadStat stat(long seq) const;                        // valid once acquire(seq) returned

private:
    void run();
    void free_buf(uint8_t* b);
    void read_layer(int pos, uint8_t* dst, uint64_t* bytes);   // pos: position in `order_`

    const Model& m_;
    std::vector<int> order_;                 // the sequence
    long total_ = 0;
    int slots_, consumers_, threads_;
    size_t block_, slot_bytes_ = 0;
    std::vector<std::vector<Extent>> ext_;   // per position in `order_`
    std::vector<int> fd_;                    // per shard, O_DIRECT
    std::vector<uint8_t*> buf_;
    bool pinned_;
    struct Slot { long seq = -1; bool ready = false; int users = 0; };
    std::vector<Slot> slot_;
    std::vector<ReadStat> stats_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool abort_ = false;
    std::string error_;
    std::thread reader_;
    double t_start_ = 0;
};

// `strata-magi2 test-ring <index.json> [--layers 0,38,-1]`: reads the layers through a LayerRing into plain memory and compares every tensor with the mapped file.  No GPU.
int run_ring_test(const std::vector<std::string>& args);

}  // namespace magi2
