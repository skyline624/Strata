// src/magi2/json.hpp - a small strict JSON parser for the safetensors headers, the shard index and the `comfy_quant` blobs.
//
// There is no JSON library in third_party/, and these three inputs are small and flat, so this is ~150 lines instead of a
// dependency.  It is strict (RFC 8259 grammar, no comments, no trailing commas), bounded in depth, and throws
// std::runtime_error on anything malformed: the inputs come from files the engine does not control.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace magi2 {

struct Json {
    enum class T { Null, Bool, Int, Real, Str, Arr, Obj };
    T t = T::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0;
    std::string s;
    std::vector<Json> a;                 // array items, or object values (parallel to `keys`)
    std::vector<std::string> keys;       // object keys, in file order (duplicates are kept, see find())

    bool is(T x) const { return t == x; }
    // first value stored under `k`, or nullptr (objects only)
    const Json* find(const std::string& k) const {
        if (t != T::Obj) return nullptr;
        for (size_t n = 0; n < keys.size(); ++n)
            if (keys[n] == k) return &a[n];
        return nullptr;
    }
};

namespace json_detail {

struct Parser {
    const char* p;
    const char* e;
    static constexpr int kMaxDepth = 32;

    [[noreturn]] void fail(const char* what) const { throw std::runtime_error(std::string("json: ") + what); }
    void ws() {
        while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    void lit(const char* w) {
        for (; *w; ++w, ++p)
            if (p >= e || *p != *w) fail("bad literal");
    }
    unsigned hex4() {
        if (e - p < 4) fail("short \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k, ++p) {
            v <<= 4;
            if (*p >= '0' && *p <= '9') v |= unsigned(*p - '0');
            else if (*p >= 'a' && *p <= 'f') v |= unsigned(*p - 'a' + 10);
            else if (*p >= 'A' && *p <= 'F') v |= unsigned(*p - 'A' + 10);
            else fail("bad \\u escape");
        }
        return v;
    }
    static void utf8(std::string& o, unsigned c) {
        if (c < 0x80) o += char(c);
        else if (c < 0x800) { o += char(0xC0 | (c >> 6)); o += char(0x80 | (c & 63)); }
        else if (c < 0x10000) { o += char(0xE0 | (c >> 12)); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
        else { o += char(0xF0 | (c >> 18)); o += char(0x80 | ((c >> 12) & 63)); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
    }
    std::string str() {  // p is just after the opening quote
        std::string o;
        for (;;) {
            if (p >= e) fail("unterminated string");
            unsigned char c = (unsigned char)*p++;
            if (c == '"') return o;
            if (c < 0x20) fail("control character in string");
            if (c != '\\') { o += char(c); continue; }
            if (p >= e) fail("unterminated escape");
            switch (*p++) {
                case '"': o += '"'; break;
                case '\\': o += '\\'; break;
                case '/': o += '/'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'u': {
                    unsigned u = hex4();
                    if (u >= 0xD800 && u < 0xDC00) {
                        if (e - p < 2 || p[0] != '\\' || p[1] != 'u') fail("lone surrogate");
                        p += 2;
                        unsigned lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) fail("bad surrogate pair");
                        u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (u >= 0xDC00 && u <= 0xDFFF) fail("lone surrogate");
                    utf8(o, u);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }
    void number(Json& j) {
        const char* s = p;
        bool real = false;
        if (p < e && *p == '-') ++p;
        if (p >= e || *p < '0' || *p > '9') fail("bad number");
        if (*p == '0') ++p;
        else while (p < e && *p >= '0' && *p <= '9') ++p;
        if (p < e && *p == '.') {
            real = true;
            ++p;
            if (p >= e || *p < '0' || *p > '9') fail("bad number");
            while (p < e && *p >= '0' && *p <= '9') ++p;
        }
        if (p < e && (*p == 'e' || *p == 'E')) {
            real = true;
            ++p;
            if (p < e && (*p == '+' || *p == '-')) ++p;
            if (p >= e || *p < '0' || *p > '9') fail("bad number");
            while (p < e && *p >= '0' && *p <= '9') ++p;
        }
        std::string tok(s, p);
        errno = 0;
        if (!real) {
            long long v = std::strtoll(tok.c_str(), nullptr, 10);
            if (errno != ERANGE) { j.t = Json::T::Int; j.i = v; return; }
            errno = 0;
        }
        j.t = Json::T::Real;
        j.d = std::strtod(tok.c_str(), nullptr);
    }
    Json value(int depth) {
        if (depth > kMaxDepth) fail("nesting too deep");
        ws();
        if (p >= e) fail("unexpected end");
        Json j;
        switch (*p) {
            case '{': {
                ++p;
                j.t = Json::T::Obj;
                ws();
                if (p < e && *p == '}') { ++p; return j; }
                for (;;) {
                    ws();
                    if (p >= e || *p != '"') fail("expected object key");
                    ++p;
                    j.keys.push_back(str());
                    ws();
                    if (p >= e || *p != ':') fail("expected ':'");
                    ++p;
                    j.a.push_back(value(depth + 1));
                    ws();
                    if (p < e && *p == ',') { ++p; continue; }
                    if (p < e && *p == '}') { ++p; return j; }
                    fail("expected ',' or '}'");
                }
            }
            case '[': {
                ++p;
                j.t = Json::T::Arr;
                ws();
                if (p < e && *p == ']') { ++p; return j; }
                for (;;) {
                    j.a.push_back(value(depth + 1));
                    ws();
                    if (p < e && *p == ',') { ++p; continue; }
                    if (p < e && *p == ']') { ++p; return j; }
                    fail("expected ',' or ']'");
                }
            }
            case '"': ++p; j.t = Json::T::Str; j.s = str(); return j;
            case 't': lit("true"); j.t = Json::T::Bool; j.b = true; return j;
            case 'f': lit("false"); j.t = Json::T::Bool; return j;
            case 'n': lit("null"); return j;
            default: number(j); return j;
        }
    }
};

}  // namespace json_detail

// Parses exactly one JSON value; trailing whitespace is allowed (safetensors pads headers with spaces), anything else is not.
inline Json parse_json(const char* data, size_t n) {
    json_detail::Parser ps{data, data + n};
    Json j = ps.value(0);
    ps.ws();
    if (ps.p != ps.e) ps.fail("trailing characters");
    return j;
}

}  // namespace magi2
