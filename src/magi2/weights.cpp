// src/magi2/weights.cpp - see weights.hpp.
#include "weights.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <set>

#include "gpu.hpp"
#include "json.hpp"

namespace magi2 {

namespace {

constexpr size_t kAlign = 256;
constexpr uint64_t kMaxQuantBlob = 4096;

size_t round_up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

bool ends_with(const std::string& s, const char* suf) {
    size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// "block.layers.12.attention.x" -> 12 and the rest "attention.x"; anything else -> kNoLayer and the whole name
int split_layer(const std::string& name, std::string& rest) {
    static const char kPre[] = "block.layers.";
    const size_t pl = sizeof(kPre) - 1;
    rest = name;
    if (name.compare(0, pl, kPre) != 0) return kNoLayer;
    size_t e = pl;
    while (e < name.size() && name[e] >= '0' && name[e] <= '9') ++e;
    if (e == pl || e - pl > 6 || e >= name.size() || name[e] != '.') return kNoLayer;
    rest = name.substr(e + 1);
    return std::stoi(name.substr(pl, e - pl));
}

// drops the all-digit dot-separated parts: "mlp.up_gate_proj.0.weight" -> "mlp.up_gate_proj.weight"
std::string strip_digits(const std::string& s) {
    std::string out;
    size_t b = 0;
    while (b <= s.size()) {
        size_t e = s.find('.', b);
        if (e == std::string::npos) e = s.size();
        std::string part = s.substr(b, e - b);
        bool digits = !part.empty() && std::all_of(part.begin(), part.end(), [](char c) { return c >= '0' && c <= '9'; });
        if (!digits) { if (!out.empty()) out += '.'; out += part; }
        b = e + 1;
    }
    return out;
}

QuantMeta decode_quant(const Tensor& t) {
    if (t.info.dtype != DType::U8 || t.info.nbytes == 0 || t.info.nbytes > kMaxQuantBlob)
        throw std::runtime_error(t.info.name + ": comfy_quant is not a small U8 blob");
    Json j;
    try { j = parse_json(reinterpret_cast<const char*>(t.data), size_t(t.info.nbytes)); }
    catch (const std::exception& e) { throw std::runtime_error(t.info.name + ": " + e.what()); }
    if (!j.is(Json::T::Obj)) throw std::runtime_error(t.info.name + ": comfy_quant is not a JSON object");
    QuantMeta q;
    if (const Json* v = j.find("format"); v && v->is(Json::T::Str)) q.format = v->s;
    if (const Json* v = j.find("convrot"); v && v->is(Json::T::Bool)) q.convrot = v->b;
    if (const Json* v = j.find("convrot_groupsize"); v && v->is(Json::T::Int) && v->i >= 0 && v->i <= 65536) q.groupsize = int(v->i);
    if (const Json* v = j.find("num_experts"); v && v->is(Json::T::Int) && v->i >= 0 && v->i <= (1 << 24)) q.num_experts = int(v->i);
    return q;
}

}  // namespace

Model::Model(const std::vector<std::string>& args) {
    if (args.empty()) throw std::runtime_error("no shard or index given");
    std::vector<std::string> paths = args;
    IndexFile idx;
    const bool have_index = args.size() == 1 && ends_with(args[0], ".json");
    if (have_index) {
        idx = read_index(args[0]);
        paths = idx.shard_paths;
        index_total_size = idx.total_size;
    }
    try {
        for (auto& p : paths) {
            shards.push_back(read_shard(p));
            const Shard& sh = shards.back();
            int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error(p + ": cannot open");
            struct stat st;
            if (fstat(fd, &st) != 0 || uint64_t(st.st_size) != sh.file_size) { ::close(fd); throw std::runtime_error(p + ": size changed while reading"); }
            void* m = sh.file_size ? mmap(nullptr, sh.file_size, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
            ::close(fd);
            if (m == MAP_FAILED) throw std::runtime_error(p + ": mmap failed");
            maps_.emplace_back(m, sh.file_size);
        }
    } catch (...) {
        for (auto& m : maps_) munmap(m.first, m.second);
        throw;
    }

    for (size_t s = 0; s < shards.size(); ++s) {
        for (const TensorInfo& ti : shards[s].tensors) {
            Tensor t;
            t.info = ti;
            t.shard = int(s);
            t.data = static_cast<const uint8_t*>(maps_[s].first) + ti.offset;
            std::string rest;
            t.layer = split_layer(ti.name, rest);
            t.kind = strip_digits(rest);
            if (!by_name_.emplace(ti.name, int(tensors.size())).second)
                throw std::runtime_error("tensor '" + ti.name + "' appears in more than one shard");
            tensors.push_back(std::move(t));
        }
    }
    if (!shards.empty()) metadata = shards[0].metadata;

    if (have_index) {   // the index and the shard headers must tell the same story
        std::set<std::string> listed;
        for (auto& [name, file] : idx.weight_map) {
            int i = find(name);
            if (i < 0) throw std::runtime_error("index lists '" + name + "' but no shard has it");
            if (std::filesystem::path(shards[size_t(tensors[size_t(i)].shard)].path).filename() != file)
                throw std::runtime_error("index puts '" + name + "' in " + file + " but it is in another shard");
            listed.insert(name);
        }
        if (listed.size() != tensors.size())
            notes.push_back("shards hold " + std::to_string(tensors.size() - listed.size()) + " tensors the index does not list");
        uint64_t sum = 0;
        for (auto& t : tensors) sum += t.info.nbytes;
        if (idx.total_size >= 0 && uint64_t(idx.total_size) != sum)
            notes.push_back("index total_size " + std::to_string(idx.total_size) + " differs from the tensors' " + std::to_string(sum));
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        Tensor& t = tensors[i];
        if (ends_with(t.info.name, ".weight")) {
            const std::string base = t.info.name.substr(0, t.info.name.size() - 7);
            t.scale = find(base + ".weight_scale");
            int q = find(base + ".comfy_quant");
            if (q >= 0) { t.has_quant = true; t.quant = decode_quant(tensors[size_t(q)]); }
        }
        layers[t.layer].push_back(int(i));
    }
    for (auto& [l, v] : layers)
        std::sort(v.begin(), v.end(), [&](int a, int b) { return tensors[size_t(a)].info.name < tensors[size_t(b)].info.name; });
}

Model::~Model() {
    for (auto& m : maps_) munmap(m.first, m.second);
}

int Model::find(const std::string& name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? -1 : it->second;
}

uint64_t Model::layer_bytes(int layer) const {
    uint64_t n = 0;
    auto it = layers.find(layer);
    if (it != layers.end()) for (int i : it->second) n += tensors[size_t(i)].info.nbytes;
    return n;
}

void Model::drop_cache(int layer) const {
    auto it = layers.find(layer);
    if (it == layers.end()) return;
    const uint64_t pg = uint64_t(sysconf(_SC_PAGESIZE));
    std::vector<int> fds(shards.size(), -1);
    for (int i : it->second) {
        const Tensor& t = tensors[size_t(i)];
        const uint64_t a = t.info.offset / pg * pg, b = (t.info.offset + t.info.nbytes + pg - 1) / pg * pg;
        if (b <= a) continue;
        madvise(static_cast<uint8_t*>(maps_[size_t(t.shard)].first) + a, size_t(b - a), MADV_DONTNEED);
        int& fd = fds[size_t(t.shard)];
        if (fd < 0) fd = ::open(shards[size_t(t.shard)].path.c_str(), O_RDONLY);
        if (fd >= 0) posix_fadvise(fd, off_t(a), off_t(b - a), POSIX_FADV_DONTNEED);
    }
    for (int fd : fds) if (fd >= 0) ::close(fd);
}

bool is_routed_expert(const Tensor& t) {
    static const char* const kKinds[] = {"mlp.moe_mlp.gate_proj.weight", "mlp.moe_mlp.up_proj.weight", "mlp.moe_mlp.down_proj.weight", "mlp.moe_mlp.gate_proj.weight_scale",
                                         "mlp.moe_mlp.up_proj.weight_scale", "mlp.moe_mlp.down_proj.weight_scale"};
    for (const char* k : kKinds) if (t.kind == k) return true;
    return false;
}

GpuLayer::~GpuLayer() { gpu::release(device, const_cast<uint8_t*>(base)); }

size_t GpuLayer::padded_bytes(const Model& m, int layer) {
    size_t n = 0;
    auto it = m.layers.find(layer);
    if (it != m.layers.end()) for (int i : it->second) n += round_up(size_t(m.tensors[size_t(i)].info.nbytes));
    return n;
}

size_t GpuLayer::layout(const Model& m, int layer, std::vector<size_t>& offset, bool routed) {
    auto it = m.layers.find(layer);
    if (it == m.layers.end()) throw std::runtime_error("no tensors for layer " + std::to_string(layer));
    size_t off = 0;
    offset.clear();
    for (int i : it->second) {
        if (!routed && is_routed_expert(m.tensors[size_t(i)])) { offset.push_back(kNoOffset); continue; }
        offset.push_back(off);
        off += round_up(size_t(m.tensors[size_t(i)].info.nbytes));
    }
    return off;
}

void GpuLayer::upload_to(const Model& m, int layer, int device, uint8_t* block, bool routed) {
    std::vector<size_t> off;
    layout(m, layer, off, routed);
    const std::vector<int>& ids = m.layers.at(layer);
    for (size_t j = 0; j < ids.size(); ++j) {
        if (off[j] == kNoOffset) continue;
        const Tensor& t = m.tensors[size_t(ids[j])];
        for (size_t done = 0; done < t.info.nbytes;) {
            const size_t c = std::min<size_t>(size_t(t.info.nbytes) - done, size_t(1) << 30);
            gpu::h2d(device, block + off[j] + done, t.data + done, c);
            done += c;
        }
    }
}

std::unique_ptr<GpuLayer> GpuLayer::upload(const Model& m, int layer, int device, size_t staging_bytes) {
    auto it = m.layers.find(layer);
    if (it == m.layers.end()) throw std::runtime_error("no tensors for layer " + std::to_string(layer));
    std::unique_ptr<GpuLayer> g(new GpuLayer);
    g->device = device;
    g->layer = layer;
    g->bytes = padded_bytes(m, layer);
    g->base = static_cast<const uint8_t*>(gpu::alloc(device, std::max<size_t>(g->bytes, 1)));   // owned from here: ~GpuLayer frees it
    void* stage = staging_bytes ? gpu::pinned_alloc(staging_bytes) : nullptr;
    try {
        size_t off = 0;
        for (int i : it->second) {
            const Tensor& t = m.tensors[size_t(i)];
            g->ids.push_back(i);
            g->offset.push_back(off);
            g->nbytes.push_back(t.info.nbytes);
            uint8_t* dst = const_cast<uint8_t*>(g->base) + off;
            for (size_t done = 0; done < t.info.nbytes;) {
                size_t c = size_t(t.info.nbytes) - done;
                if (stage) {
                    c = std::min(c, staging_bytes);
                    std::memcpy(stage, t.data + done, c);
                    gpu::h2d(device, dst + done, stage, c);
                } else {
                    c = std::min<size_t>(c, size_t(1) << 30);
                    gpu::h2d(device, dst + done, t.data + done, c);
                }
                done += c;
            }
            off += round_up(size_t(t.info.nbytes));
        }
    } catch (...) {
        gpu::pinned_release(stage);
        throw;
    }
    gpu::pinned_release(stage);
    return g;
}

void GpuLayer::download(int k, size_t from, void* dst, size_t n) const {
    if (k < 0 || size_t(k) >= ids.size() || from > nbytes[size_t(k)] || n > nbytes[size_t(k)] - from)
        throw std::runtime_error("GpuLayer::download out of range");
    gpu::d2h(device, dst, base + offset[size_t(k)] + from, n);
}

}  // namespace magi2
