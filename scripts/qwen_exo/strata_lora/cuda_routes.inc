// Included in iq_kernels.cu, next to native_expert_grouped. Use its unfused
// row dots and scratch layout so the deltas precede SwiGLU and slot reduction.
template<class T> __device__ inline float qexo_get(T v) {
    if constexpr (sizeof(T) == 2) return __uint_as_float(static_cast<unsigned>(v) << 16);
    else return v;
}

template<class T, bool Down>
__global__ void qexo_delta(const T* weights, const int* starts, const int* groups,
                            const int* dst, const int* tok, const int* ids,
                            const float* x, float* gate, float* up, float* out) {
    constexpr int I = Down ? 640 : 2560, O = Down ? 2560 : 640;
    if (*groups <= 0) return;
    const int e = starts[0] + blockIdx.x;
    if (e >= starts[*groups]) return;
    const int slot = dst[e], projection = Down ? 2 : blockIdx.y;
    const int expert = ids[slot];
    if (expert < 0 || expert >= 512) { asm("trap;"); return; }
    const T* a = weights + (expert * 3 + projection) * 25600;
    const T* b = a + 8 * I;
    const float* row = x + (Down ? e : tok[e]) * I;
    const int r = threadIdx.x / 32;
    float partial = 0;
    for (int k = threadIdx.x & 31; k < I; k += 32) partial += qexo_get(a[r * I + k]) * row[k];
    for (int offset = 16; offset; offset /= 2) partial += __shfl_down_sync(0xffffffffu, partial, offset);
    __shared__ float ax[8];
    if ((threadIdx.x & 31) == 0) ax[r] = partial;
    __syncthreads();
    float* y = Down ? out + slot * O : (projection ? up : gate) + e * O;
    for (int j = threadIdx.x; j < O; j += 256) {
        float lo = 0, hi = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo += qexo_get(b[j * 8 + k]) * ax[k];
            hi += qexo_get(b[j * 8 + k + 4]) * ax[k + 4];
        }
        y[j] += lo + hi;
    }
}

__global__ void qexo_hidden(const float* gate, const float* up, const int* starts, const int* groups,
                             float* h, block_q8_1* hq) {
    if (*groups <= 0) return;
    const int i = starts[0] * 640 + blockIdx.x * 256 + threadIdx.x;
    if (i >= starts[*groups] * 640) return;
    const float g = gate[i];
    const float v = __fmul_rn(g / (1.f + __expf(-g)), up[i]);
    h[i] = v;
    q8_1_store(v, hq, i);
}

void qexo_grouped(const NativeExpertLayout& L, const unsigned long long* ptr, const int* start, const int* ng,
                  const int* dst, const int* tok, int cap, const void* quant, void* scratch, float* out,
                  void* stream, const float* x, const int* ids, const void* weights, int width) {
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const block_q8_1*>(quant);
    float* gate = static_cast<float*>(scratch);
    float* up = gate + cap * 640;
    float* h = up + cap * 640;
    auto* hq = reinterpret_cast<block_q8_1*>(h + cap * 640);
    // 640 FP32s already align to 256 bytes. The second (PCIe) dispatch's
    // group starts include the first dispatch's entries. Never reindex them.
    switch (L.gu_type) {
#define QEXO_GU(T) case T: native_gu_kernel<T><<<dim3(1280 / GU_ROWS, cap), 256, 0, s>>>(ptr, start, ng, tok, xq, L, gate, up); break
        QEXO_GU(18); QEXO_GU(21); QEXO_GU(22); QEXO_GU(23);
#undef QEXO_GU
        default: std::fprintf(stderr, "QEXO: unsupported gate/up format %d\n", L.gu_type); std::exit(1);
    }
    if (width == 4) qexo_delta<float, false><<<dim3(cap, 2), 256, 0, s>>>(static_cast<const float*>(weights), start, ng, dst, tok, ids, x, gate, up, out);
    else qexo_delta<uint16_t, false><<<dim3(cap, 2), 256, 0, s>>>(static_cast<const uint16_t*>(weights), start, ng, dst, tok, ids, x, gate, up, out);
    qexo_hidden<<<(cap * 640 + 255) / 256, 256, 0, s>>>(gate, up, start, ng, h, hq);
    switch (L.d_type) {
#define QEXO_DOWN(T) case T: native_down_kernel<T><<<dim3(2560 / 8, cap), 256, 0, s>>>(ptr, start, ng, dst, hq, L, out); break
        QEXO_DOWN(8); QEXO_DOWN(20); QEXO_DOWN(42);
#undef QEXO_DOWN
        default: std::fprintf(stderr, "QEXO: unsupported down format %d\n", L.d_type); std::exit(1);
    }
    if (width == 4) qexo_delta<float, true><<<cap, 256, 0, s>>>(static_cast<const float*>(weights), start, ng, dst, tok, ids, h, gate, up, out);
    else qexo_delta<uint16_t, true><<<cap, 256, 0, s>>>(static_cast<const uint16_t*>(weights), start, ng, dst, tok, ids, h, gate, up, out);
    check("QEXO routed LoRA");
}
