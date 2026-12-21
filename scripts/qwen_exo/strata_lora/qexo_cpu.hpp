#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

// The pool and CUDA read the same pinned projections. A job always holds one
// physical expert, possibly shared by several tokens. No copies of the base.
namespace qexo {
struct HostWeights {
    const unsigned char* data = nullptr;
    int width = 0;
    HostWeights expert(int id) const { return {data + static_cast<size_t>(id) * 3 * 25600 * width, width}; }
    float value(int i) const {
        float f;
        if (width == 4) std::memcpy(&f, data + i * 4, 4);
        else {
            uint16_t v;
            std::memcpy(&v, data + i * 2, 2);
            const uint32_t bits = static_cast<uint32_t>(v) << 16;
            std::memcpy(&f, &bits, 4);
        }
        return f;
    }
    void project(const float* x, int p, float* ax) const {
        const int n = p == 2 ? 640 : 2560;
        for (int r = 0; r < 8; ++r) {
            float sum = 0;
            const int base = p * 25600 + r * n;
            for (int j = 0; j < n; ++j) sum += value(base + j) * x[j];
            ax[r] = sum;
        }
    }
    float delta(int p, int row, const float* ax) const {
        const int start = p * 25600 + ((p == 2 ? 640 : 2560) + row) * 8;
        float lo = 0, hi = 0;
        for (int k = 0; k < 4; ++k) {
            lo += value(start + k) * ax[k];
            hi += value(start + k + 4) * ax[k + 4];
        }
        return lo + hi;
    }
};
inline HostWeights host_layer[48];
} // namespace qexo
