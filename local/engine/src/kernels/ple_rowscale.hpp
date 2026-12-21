#pragma once

// Read-only, demand-paged Flash-Next PLE shards. The launcher authenticates
// the manifest and shard digests. Recheck the actual mapped tensor boundaries
// here: a row and its scale need not be adjacent, or even in that order.
#include "../mgpu/json_lite.hpp"
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::kernels {

class RowScaleShard {
    const uint8_t* view_ = nullptr;
    size_t size_ = 0;
    const uint8_t* data_ = nullptr;
    const uint8_t* scales_ = nullptr;

    bool map(const std::filesystem::path& path) {
#ifdef _WIN32
        HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER length{};
        HANDLE section = nullptr;
        if (GetFileSizeEx(file, &length) && length.QuadPart > 0) {
            size_ = size_t(length.QuadPart);
            section = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        }
        CloseHandle(file);
        if (!section) return false;
        view_ = static_cast<const uint8_t*>(MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(section);
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            size_ = size_t(st.st_size);
            void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p != MAP_FAILED) {
                view_ = static_cast<const uint8_t*>(p);
                madvise(p, size_, MADV_RANDOM);
            }
        }
        ::close(fd);
#endif
        return view_ != nullptr;
    }

public:
    static constexpr uint32_t rows = 2500012;
    static constexpr uint32_t dim = 160;
    static constexpr uint32_t count = 128;
    RowScaleShard() = default;
    RowScaleShard(const RowScaleShard&) = delete;
    RowScaleShard& operator=(const RowScaleShard&) = delete;
    ~RowScaleShard() {
        if (!view_) return;
#ifdef _WIN32
        UnmapViewOfFile(view_);
#else
        munmap(const_cast<uint8_t*>(view_), size_);
#endif
    }

    bool open(const std::filesystem::path& path) {
        if (!map(path) || size_ < 8) return false;
        uint64_t len;
        std::memcpy(&len, view_, sizeof len);
        constexpr size_t data_bytes = size_t(rows) * dim;
        constexpr size_t scale_bytes = size_t(rows) * sizeof(float);
        if (len > (1u << 20) || size_ != 8 + len + data_bytes + scale_bytes) return false;
        using namespace strata::mgpu::json;
        const std::string header(reinterpret_cast<const char*>(view_ + 8), size_t(len));
        Value root;
        std::string err;
        if (!Parser(header).parse(root, err)) return false;
        const auto* payload = view_ + 8 + len;
        auto tensor = [&](const char* name, const char* dtype, bool matrix, size_t bytes, size_t alt) -> const uint8_t* {
            const auto* t = root.get(name);
            if (!t || t->str_or("dtype", "") != dtype) return nullptr;
            const auto* shape = t->get("shape");
            const auto* span = t->get("data_offsets");
            if (!shape || shape->a.size() != (matrix ? 2 : 1) || shape->a[0].n != rows ||
                (matrix && shape->a[1].n != dim) || !span || span->a.size() != 2 ||
                span->a[0].type != Value::Number || span->a[1].type != Value::Number) return nullptr;
            const double start = span->a[0].n;
            if ((start != 0 && start != alt) || span->a[1].n != start + bytes) return nullptr;
            return payload + size_t(start);
        };
        data_ = tensor("data", "F8_E4M3", true, data_bytes, scale_bytes);
        scales_ = tensor("scale", "F32", false, scale_bytes, data_bytes);
        return data_ && scales_ && ((data_ == payload) != (scales_ == payload));
    }

    const uint8_t* data(uint32_t index) const { return data_ + size_t(index) * dim; }
    const uint8_t* scale(uint32_t index) const { return scales_ + size_t(index) * sizeof(float); }
};

}  // namespace strata::kernels
