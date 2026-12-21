#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
struct NativeExpertLayout;

// A single-slot QXL prompt borrows one staging area on its compute stream.
// Only the selected experts in this group are copied from mapped host memory.
struct QexoBatch {
    static constexpr int max_experts = 16;
    static constexpr int elements = 3 * 8 * (2560 + 640);
    const float* mixed = nullptr;
    const void* weights = nullptr;
    void* stage = nullptr;
    int width = 0;
};

void* qexo_batch_stage();
bool qexo_cache_routes(const std::vector<std::pair<int32_t, int32_t>>& profile, int mib, std::string& err);
const void* const* qexo_decode_rows(int layer, int& width);
void qexo_prefill(const NativeExpertLayout& layout, const QexoBatch& batch, const int32_t* experts,
                  const unsigned long long* blobs, const int32_t* starts, const int32_t* count,
                  const int32_t* identity, const int32_t* tokens, int groups, int rows,
                  const void* xq, float* scratch, float* output, void* stream);
}  // namespace strata::kernels
