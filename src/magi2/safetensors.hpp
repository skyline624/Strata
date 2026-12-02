// src/magi2/safetensors.hpp - reader of the safetensors header (8-byte little-endian length + JSON), for a list of shards or a
// `.safetensors.index.json`.  It reads headers only: no tensor data is touched here (weights.hpp maps the files).
//
// Trust boundary: the files are not ours.  Every length and offset is checked against the file size, tensors may not overlap,
// each tensor's byte range must equal shape x dtype size, and the header size is capped.  Anything off throws
// std::runtime_error naming the file; nothing is clamped or guessed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace magi2 {

enum class DType : uint8_t { Bool, U8, I8, I16, U16, F16, BF16, I32, U32, F32, I64, U64, F64, F8E4M3, F8E5M2 };

const char* dtype_name(DType t);   // the safetensors spelling: "I8", "BF16", "F8_E4M3", ...
size_t dtype_bytes(DType t);

struct TensorInfo {
    std::string name;
    DType dtype = DType::U8;
    std::vector<int64_t> shape;
    uint64_t offset = 0;   // absolute byte offset in the file (header included)
    uint64_t nbytes = 0;
};

struct Shard {
    std::string path;
    uint64_t file_size = 0;
    uint64_t header_len = 0;
    std::vector<TensorInfo> tensors;                              // in header order
    std::vector<std::pair<std::string, std::string>> metadata;    // `__metadata__` (string -> string)
};

Shard read_shard(const std::string& path);

struct IndexFile {
    std::vector<std::string> shard_paths;                         // sorted, unique, resolved next to the index file
    std::vector<std::pair<std::string, std::string>> weight_map;  // tensor name -> shard file name, in file order
    int64_t total_size = -1;                                      // metadata.total_size, -1 if absent
};

IndexFile read_index(const std::string& path);

}  // namespace magi2
