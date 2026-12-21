#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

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
#if defined(_M_X64) || defined(__SSE2__)
        // Vectorize over ranks, not features: each lane keeps the scalar
        // dot's accumulation order. The mapped FP32 A is laid out [8,n].
        if (width == 4) {
            const auto* a = reinterpret_cast<const float*>(data) + p * 25600;
            for (int r = 0; r < 8; r += 4) {
                __m128 sum = _mm_setzero_ps();
                const float* rows = a + r * n;
                for (int j = 0; j < n; j += 4) {
                    __m128 c0 = _mm_loadu_ps(rows + j);
                    __m128 c1 = _mm_loadu_ps(rows + n + j);
                    __m128 c2 = _mm_loadu_ps(rows + 2 * n + j);
                    __m128 c3 = _mm_loadu_ps(rows + 3 * n + j);
                    _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                    sum = _mm_add_ps(sum, _mm_mul_ps(c0, _mm_set1_ps(x[j])));
                    sum = _mm_add_ps(sum, _mm_mul_ps(c1, _mm_set1_ps(x[j + 1])));
                    sum = _mm_add_ps(sum, _mm_mul_ps(c2, _mm_set1_ps(x[j + 2])));
                    sum = _mm_add_ps(sum, _mm_mul_ps(c3, _mm_set1_ps(x[j + 3])));
                }
                _mm_storeu_ps(ax + r, sum);
            }
            return;
        }
#endif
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
