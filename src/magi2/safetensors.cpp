// src/magi2/safetensors.cpp - see safetensors.hpp.
#include "safetensors.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>

#include "json.hpp"

namespace magi2 {
namespace fs = std::filesystem;

namespace {

constexpr uint64_t kMaxHeader = 100ull << 20;   // the safetensors reference implementation's cap
constexpr uint64_t kMaxIndex = 64ull << 20;

struct DT { const char* name; DType t; size_t bytes; };
constexpr DT kTypes[] = {
    {"BOOL", DType::Bool, 1}, {"U8", DType::U8, 1},   {"I8", DType::I8, 1},     {"I16", DType::I16, 2},
    {"U16", DType::U16, 2},   {"F16", DType::F16, 2}, {"BF16", DType::BF16, 2}, {"I32", DType::I32, 4},
    {"U32", DType::U32, 4},   {"F32", DType::F32, 4}, {"I64", DType::I64, 8},   {"U64", DType::U64, 8},
    {"F64", DType::F64, 8},   {"F8_E4M3", DType::F8E4M3, 1}, {"F8_E5M2", DType::F8E5M2, 1}};

[[noreturn]] void fail(const std::string& path, const std::string& msg) { throw std::runtime_error(path + ": " + msg); }

std::string read_file(const std::string& path, uint64_t cap) {
    std::error_code ec;
    uint64_t n = fs::file_size(path, ec);
    if (ec) fail(path, "cannot stat: " + ec.message());
    if (n > cap) fail(path, "file too large");
    std::ifstream f(path, std::ios::binary);
    if (!f) fail(path, "cannot open");
    std::string s(n, '\0');
    f.read(s.data(), std::streamsize(n));
    if (uint64_t(f.gcount()) != n) fail(path, "short read");
    return s;
}

// product of the dimensions times the element size, or false on overflow
bool checked_bytes(const std::vector<int64_t>& shape, size_t elem, uint64_t& out) {
    uint64_t n = elem;
    for (int64_t d : shape) {
        if (d < 0) return false;
        if (d != 0 && n > UINT64_MAX / uint64_t(d)) return false;
        n *= uint64_t(d);
    }
    out = n;
    return true;
}

}  // namespace

const char* dtype_name(DType t) {
    for (auto& d : kTypes) if (d.t == t) return d.name;
    return "?";
}
size_t dtype_bytes(DType t) {
    for (auto& d : kTypes) if (d.t == t) return d.bytes;
    return 0;
}

Shard read_shard(const std::string& path) {
    Shard sh;
    sh.path = path;
    std::error_code ec;
    sh.file_size = fs::file_size(path, ec);
    if (ec) fail(path, "cannot stat: " + ec.message());
    std::ifstream f(path, std::ios::binary);
    if (!f) fail(path, "cannot open");
    if (sh.file_size < 8) fail(path, "shorter than the 8-byte header length");
    unsigned char lb[8];
    f.read(reinterpret_cast<char*>(lb), 8);
    if (!f) fail(path, "short read");
    uint64_t hl = 0;
    for (int k = 7; k >= 0; --k) hl = (hl << 8) | lb[k];
    if (hl > kMaxHeader) fail(path, "header larger than 100 MiB");
    if (hl > sh.file_size - 8) fail(path, "header length runs past the end of the file");
    sh.header_len = hl;
    std::string h(hl, '\0');
    f.read(h.data(), std::streamsize(hl));
    if (uint64_t(f.gcount()) != hl) fail(path, "short read of the header");

    Json j;
    try { j = parse_json(h.data(), h.size()); } catch (const std::exception& e) { fail(path, std::string("header: ") + e.what()); }
    if (!j.is(Json::T::Obj)) fail(path, "header is not a JSON object");

    const uint64_t data_start = 8 + hl, data_len = sh.file_size - data_start;
    std::set<std::string> seen;
    for (size_t n = 0; n < j.keys.size(); ++n) {
        const std::string& key = j.keys[n];
        const Json& v = j.a[n];
        if (!seen.insert(key).second) fail(path, "duplicate header key '" + key + "'");
        if (key == "__metadata__") {
            if (!v.is(Json::T::Obj)) fail(path, "__metadata__ is not an object");
            for (size_t m = 0; m < v.keys.size(); ++m) {
                if (!v.a[m].is(Json::T::Str)) fail(path, "__metadata__ value for '" + v.keys[m] + "' is not a string");
                sh.metadata.emplace_back(v.keys[m], v.a[m].s);
            }
            continue;
        }
        if (!v.is(Json::T::Obj)) fail(path, "tensor '" + key + "' is not an object");
        const Json* jd = v.find("dtype");
        const Json* js = v.find("shape");
        const Json* jo = v.find("data_offsets");
        if (!jd || !js || !jo) fail(path, "tensor '" + key + "' lacks dtype, shape or data_offsets");
        TensorInfo t;
        t.name = key;
        if (!jd->is(Json::T::Str)) fail(path, "tensor '" + key + "': dtype is not a string");
        const DT* dt = nullptr;
        for (auto& d : kTypes) if (jd->s == d.name) dt = &d;
        if (!dt) fail(path, "tensor '" + key + "': unknown dtype '" + jd->s + "'");
        t.dtype = dt->t;
        if (!js->is(Json::T::Arr) || js->a.size() > 8) fail(path, "tensor '" + key + "': bad shape");
        for (auto& d : js->a) {
            if (!d.is(Json::T::Int) || d.i < 0) fail(path, "tensor '" + key + "': bad dimension");
            t.shape.push_back(d.i);
        }
        if (!jo->is(Json::T::Arr) || jo->a.size() != 2 || !jo->a[0].is(Json::T::Int) || !jo->a[1].is(Json::T::Int))
            fail(path, "tensor '" + key + "': bad data_offsets");
        int64_t b = jo->a[0].i, e = jo->a[1].i;
        if (b < 0 || e < b || uint64_t(e) > data_len) fail(path, "tensor '" + key + "': data_offsets outside the file");
        uint64_t want;
        if (!checked_bytes(t.shape, dt->bytes, want)) fail(path, "tensor '" + key + "': shape overflows");
        if (want != uint64_t(e - b)) fail(path, "tensor '" + key + "': data_offsets size differs from shape x dtype");
        t.offset = data_start + uint64_t(b);
        t.nbytes = uint64_t(e - b);
        sh.tensors.push_back(std::move(t));
    }

    // no two tensors may share bytes
    std::vector<const TensorInfo*> by_off;
    by_off.reserve(sh.tensors.size());
    for (auto& t : sh.tensors) by_off.push_back(&t);
    std::sort(by_off.begin(), by_off.end(), [](auto* x, auto* y) { return x->offset < y->offset; });
    for (size_t n = 1; n < by_off.size(); ++n)
        if (by_off[n]->offset < by_off[n - 1]->offset + by_off[n - 1]->nbytes)
            fail(path, "tensors '" + by_off[n - 1]->name + "' and '" + by_off[n]->name + "' overlap");
    return sh;
}

IndexFile read_index(const std::string& path) {
    std::string s = read_file(path, kMaxIndex);
    Json j;
    try { j = parse_json(s.data(), s.size()); } catch (const std::exception& e) { fail(path, e.what()); }
    if (!j.is(Json::T::Obj)) fail(path, "index is not a JSON object");
    const Json* wm = j.find("weight_map");
    if (!wm || !wm->is(Json::T::Obj)) fail(path, "no weight_map object");
    IndexFile ix;
    std::set<std::string> files;
    for (size_t n = 0; n < wm->keys.size(); ++n) {
        const Json& v = wm->a[n];
        // a shard is named, never addressed by path: keep the index from pointing outside its own folder
        if (!v.is(Json::T::Str) || v.s.empty() || v.s.find('/') != std::string::npos || v.s.find('\\') != std::string::npos ||
            v.s == ".." || v.s == ".")
            fail(path, "weight_map entry '" + wm->keys[n] + "' is not a plain file name");
        ix.weight_map.emplace_back(wm->keys[n], v.s);
        files.insert(v.s);
    }
    if (const Json* md = j.find("metadata")) {
        const Json* ts = md->find("total_size");
        if (ts && ts->is(Json::T::Int) && ts->i >= 0) ix.total_size = ts->i;
    }
    fs::path dir = fs::path(path).parent_path();
    for (auto& f : files) ix.shard_paths.push_back((dir / f).string());
    return ix;
}

}  // namespace magi2
