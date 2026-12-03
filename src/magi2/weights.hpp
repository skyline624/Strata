// src/magi2/weights.hpp - the MAGI-2 checkpoint as a table of tensors grouped per layer, read in place from the safetensors
// shards (mmap, no copy), and the upload of one layer to one GPU with dtype and layout unchanged.
//
// Layer grouping follows the checkpoint's names: `block.layers.N.*` belongs to layer N; everything else (adapters, final
// norms, rope bands) is layer kNoLayer.  `Tensor::scale` and `Tensor::quant` tie a quantized `X.weight` to its sibling
// `X.weight_scale` and to the decoded `X.comfy_quant` metadata.  Linux only (POSIX mmap), like the rest of the J1 build.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "safetensors.hpp"

namespace magi2 {

constexpr int kNoLayer = -1;

// the decoded `comfy_quant` tensor: {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256, "num_experts": 3072}
struct QuantMeta {
    std::string format;
    bool convrot = false;
    int groupsize = 0;
    int num_experts = 0;   // 0 when absent (dense linears)
};

struct Tensor {
    TensorInfo info;
    int shard = 0;
    const uint8_t* data = nullptr;   // points into the mapped shard, valid while the Model lives
    int layer = kNoLayer;
    std::string kind;                // the name without the layer prefix and without numeric parts: "mlp.up_gate_proj.weight"
    int scale = -1;                  // index of "<base>.weight_scale" in Model::tensors, -1 if none
    bool has_quant = false;          // true when "<base>.comfy_quant" exists
    QuantMeta quant;
};

class Model {
public:
    // `args`: one `*.json` shard index, or the shard files themselves.  Throws std::runtime_error on anything inconsistent.
    explicit Model(const std::vector<std::string>& args);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    std::vector<Shard> shards;
    std::vector<Tensor> tensors;
    std::map<int, std::vector<int>> layers;                     // layer -> tensor indices, sorted by name
    std::vector<std::pair<std::string, std::string>> metadata;  // `__metadata__` of the first shard
    std::vector<std::string> notes;                             // non-fatal oddities (index total_size mismatch, ...)
    int64_t index_total_size = -1;

    int find(const std::string& name) const;                    // tensor index or -1
    uint64_t layer_bytes(int layer) const;                      // sum of the tensors' bytes (no padding)
    // unmaps the layer's pages and drops them from the page cache (clean file pages only): a pass over the 115 GB must not push out what the
    // other engines of the machine keep cached.  Safe at any time (a page still needed is simply read again).
    void drop_cache(int layer) const;

private:
    std::vector<std::pair<void*, size_t>> maps_;
    std::map<std::string, int> by_name_;
};

// The six tensors that hold the routed experts of an MoE layer (gate / up / down weights and their scales, [3072 experts, ...]): the expert tiers of J5 place them apart from the rest.
bool is_routed_expert(const Tensor& t);
constexpr size_t kNoOffset = size_t(-1);   // GpuLayer::layout: the tensor has no place in the block

// One layer's tensors in one device allocation, each at a 256-byte aligned offset, bytes copied as they are in the file.
class GpuLayer {
public:
    ~GpuLayer();
    GpuLayer(const GpuLayer&) = delete;
    GpuLayer& operator=(const GpuLayer&) = delete;

    int device = 0;
    int layer = kNoLayer;
    const uint8_t* base = nullptr;            // device pointer
    size_t bytes = 0;                         // allocation size, padding included
    std::vector<int> ids;                     // Model tensor indices, same order as `offset`
    std::vector<size_t> offset;
    std::vector<uint64_t> nbytes;

    static size_t padded_bytes(const Model& m, int layer);   // what upload() will allocate
    // where upload() puts each tensor of the layer inside its device block (same order as Model::layers[layer], 256-byte aligned); returns the block size.
    // J5 keeps the layers' non-expert tensors in one device block with this layout instead of calling upload().  routed false: the six routed-expert tensors get kNoOffset and no room.
    static size_t layout(const Model& m, int layer, std::vector<size_t>& offset, bool routed = true);
    // copies the layer's tensors (not the routed experts when `routed` is false) from the mapped file into `block` (device, `device`) at the layout() offsets
    static void upload_to(const Model& m, int layer, int device, uint8_t* block, bool routed);
    // staging_bytes > 0: copy through a pinned buffer of that size (chunked); 0: cudaMemcpy straight from the mapped file
    static std::unique_ptr<GpuLayer> upload(const Model& m, int layer, int device, size_t staging_bytes);
    // copies tensor `k` (position in `ids`) back from the device, `n` bytes from byte `from`
    void download(int k, size_t from, void* dst, size_t n) const;

private:
    GpuLayer() = default;
};

}  // namespace magi2
