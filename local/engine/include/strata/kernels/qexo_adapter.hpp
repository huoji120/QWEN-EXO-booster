#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <filesystem>

// The trusted launcher checks content hashes including the public GGUF shards.
// Native offsets are derived, never supplied by the checkpoint. Dense weights are
// already tiled in GGUF order. B includes the training projection's alpha/rank.
namespace qexo {
inline std::string file;
constexpr int first = 16, layers = 48, stride = 8 * 3200;
constexpr size_t route_count = 512 * 3 * stride;
struct Shape { int in, out, rank; };
constexpr Shape shapes[] = {{2560,10240,16}, {2560,6144,16}, {2560,48,16}, {2560,48,16}, {6144,2560,16},
                            {2560,12288,16}, {2560,512,16}, {2560,512,16}, {6144,2560,16}, {0,0,0},
                            {2560,640,32}, {2560,640,32}, {640,2560,32}};
inline bool present(int l, int t) {
    return t >= 10 || (l % 4 == 3 ? t >= 5 && t < 9 : t < 5);
}
inline size_t dense_count() {
    size_t n = 0;
    for (int l = first; l < layers; ++l) for (int t = 0; t < 13; ++t)
        if (present(l, t)) n += (shapes[t].in + shapes[t].out) * shapes[t].rank;
    return n;
}
class Reader {
    std::ifstream input;
    void read(void* dst, size_t n) {
        if (!input.read(static_cast<char*>(dst), static_cast<std::streamsize>(n)))
            throw std::runtime_error("QEXO: truncated adapter");
    }
public:
    uint32_t width = 0;
    Reader() : input(std::filesystem::u8path(file), std::ios::binary) {
        char magic[8]; uint32_t count; uint64_t dense;
        read(magic, 8); read(&width, 4); read(&count, 4); read(&dense, 8);
        if (std::memcmp(magic, "QEXOLR01", 8) || (width != 2 && width != 4) || count < 1 || count > 128 || dense != dense_count())
            throw std::runtime_error("QEXO: not a Flash-Next v7 adapter");
        const size_t begin = 88 + count * 32;
        const size_t size = begin + 4 * dense + (layers - first) * route_bytes();
        input.seekg(0, std::ios::end);
        if (input.tellg() != static_cast<std::streamoff>(size)) throw std::runtime_error("QEXO: invalid payload size");
        input.seekg(static_cast<std::streamoff>(begin));
    }
    size_t route_bytes() const { return width * route_count; }
    void dense(float* dst) { read(dst, dense_count() * sizeof(float)); }
    void routed(void* dst) { read(dst, route_bytes()); }
};
} // namespace qexo
