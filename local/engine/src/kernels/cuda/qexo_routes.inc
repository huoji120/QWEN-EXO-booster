// Shared rank-8 arithmetic for QXL prompt and decode (included in iq_kernels.cu).
template<class T> __device__ inline float qexo_get(T v) {
    if constexpr (sizeof(T) == 2) return __uint_as_float(static_cast<unsigned>(v) << 16);
    else return v;
}

// The FP32 B rows are aligned, contiguous pairs of float4. Loading a full
// row avoids eight strided PCIe reads for each warp on mapped decode weights.
template<class T>
__device__ __forceinline__ float qexo_b(const T* b, const float* ax) {
    if constexpr (sizeof(T) == 4) {
        const float4 lo = reinterpret_cast<const float4*>(b)[0];
        const float4 hi = reinterpret_cast<const float4*>(b)[1];
        float a = 0, c = 0;
        a += lo.x * ax[0]; a += lo.y * ax[1]; a += lo.z * ax[2]; a += lo.w * ax[3];
        c += hi.x * ax[4]; c += hi.y * ax[5]; c += hi.z * ax[6]; c += hi.w * ax[7];
        return a + c;
    } else {
        const uint4 row = *reinterpret_cast<const uint4*>(b);
        const unsigned short* v = reinterpret_cast<const unsigned short*>(&row);
        float a = 0, c = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            a += qexo_get(v[k]) * ax[k];
            c += qexo_get(v[k + 4]) * ax[k + 4];
        }
        return a + c;
    }
}

template<class T, bool Down, bool Batch = false>
__global__ void qexo_delta(const T* weights, const int* starts, const int* groups,
                            const int* dst, const int* tok, const int* ids,
                            const float* x, float* gate, float* up, float* out,
                            const void* const* table = nullptr) {
    constexpr int I = Down ? 640 : 2560, O = Down ? 2560 : 640;
    const int n = *groups;
    if (n <= 0) return;
    const int e = starts[0] + blockIdx.x;
    if (e >= starts[n]) return;
    const int slot = Batch ? e : dst[e], projection = Down ? 2 : blockIdx.y;
    int expert;
    if constexpr (Batch) {
        // The record is rebased at every flush, including a partial group.
        expert = 0;
        for (int bit = 8; bit; bit >>= 1) {
            const int next = expert + bit;
            if (next < n && starts[next] <= e) expert = next;
        }
    } else {
        expert = ids[slot];
        if (expert < 0 || expert >= 512) { asm("trap;"); return; }
    }
    const T* base = Batch ? weights + expert * 3 * 25600 : static_cast<const T*>(table[expert]);
    const T* a = base + projection * 25600;
    const T* b = a + 8 * I;
    const float* row = x + (Down ? e : tok[e]) * I;
    const int r = threadIdx.x / 32;
    float partial = 0;
    #pragma unroll 10
    for (int k = threadIdx.x & 31; k < I; k += 32) partial += qexo_get(a[r * I + k]) * row[k];
    for (int offset = 16; offset; offset /= 2) partial += __shfl_down_sync(0xffffffffu, partial, offset);
    if constexpr (!Batch && !Down) {
        if ((threadIdx.x & 31) == 0) gate[e * 16 + projection * 8 + r] = partial;
        return;
    }
    __shared__ float ax[8];
    if ((threadIdx.x & 31) == 0) ax[r] = partial;
    __syncthreads();
    float* y = Down ? out + slot * O : (projection ? up : gate) + e * O * (Batch ? 2 : 1);
    for (int j = threadIdx.x; j < O; j += 256) y[j] += qexo_b(b + j * 8, ax);
}

__global__ void qexo_hidden(const float* gate, const float* up, const int* starts, const int* groups,
                         float* h, block_q8_1* hq) {
    if (*groups <= 0) return;
    const int i = starts[0] * 640 + blockIdx.x * 256 + threadIdx.x;
    if (i >= starts[*groups] * 640) return;
    const int j = i + (i / 640) * 640;
    const float g = gate[j];
    const float v = __fmul_rn(g / (1.f + __expf(-g)), up[j]);
    h[i] = v;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float inv = 127.0f / amax;
    auto* block = hq + i / 32;
    block->qs[i % 32] = i8_code(v, inv, amax);
    if ((i & 31) == 0) i8_put_scale(block, amax, inv);
}

// One CTA computes 32 hidden values. Each base row retains its original
// warp reduction. The first warp consumes the rank-8 pair, applies SiLU and
// stores both views: unquantized H for the adapter and Q8_1 for the base.
template<int Gu, class T>
__global__ void __launch_bounds__(256) qexo_gu_swiglu(const unsigned long long* ptr, const int* start,
        const int* ng, const int* dst, const int* tok, const block_q8_1* xq, NativeExpertLayout layout,
        const int* ids, const void* const* table, const float* ax, float* h, block_q8_1* hq) {
    const int group = blockIdx.y;
    if (group >= *ng) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int blocks = 2560 / Fmt<Gu>::qk;
    const int row = blockIdx.x * 32;
    const auto* blob = reinterpret_cast<const uint8_t*>(ptr[group]);
    __shared__ float gu[64];
    for (int e = start[group]; e < start[group + 1]; ++e) {
        const auto* input = xq + tok[e] * 80;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = warp + 8 * j;
            const auto* w = blob + (row + k) * layout.gu_row;
            const float g = row_dot<Gu>(w, input, blocks, lane);
            const float u = row_dot<Gu>(w + layout.up_off, input, blocks, lane);
            if (lane == 0) { gu[k] = g; gu[32 + k] = u; }
        }
        __syncthreads();
        if (warp == 0) {
            const auto* b = static_cast<const T*>(table[ids[dst[e]]]) + (2560 + row + lane) * 8;
            const float gate = gu[lane] + qexo_b(b, ax + e * 16);
            const float up = gu[32 + lane] + qexo_b(b + 25600, ax + e * 16 + 8);
            const float v = __fmul_rn(gate / (1.f + __expf(-gate)), up);
            const int i = e * 640 + row + lane;
            h[i] = v;
            q8_1_store(v, hq, i);
        }
        __syncthreads();
    }
}

template<class T>
static void qexo_decode(const NativeExpertLayout& L, const unsigned long long* ptr, const int* start, const int* ng,
                        const int* dst, const int* tok, int cap, const block_q8_1* xq, float* ax, float* out,
                        cudaStream_t s, const float* x, const int* ids, const void* const* table) {
    float* h = ax + cap * 16;
    auto* hq = reinterpret_cast<block_q8_1*>(h + cap * 640);
    qexo_delta<T, false><<<dim3(cap, 2), 256, 0, s>>>(nullptr, start, ng, dst, tok, ids, x, ax, nullptr, nullptr, table);
    switch (L.gu_type) {
#define QEXO_GU(G) case G: qexo_gu_swiglu<G, T><<<dim3(20, cap), 256, 0, s>>>(ptr, start, ng, dst, tok, xq, L, ids, table, ax, h, hq); break
        QEXO_GU(18); QEXO_GU(21); QEXO_GU(22); QEXO_GU(23);
#undef QEXO_GU
        default: std::fprintf(stderr, "QEXO: unsupported gate/up format %d\n", L.gu_type); std::exit(1);
    }
    switch (L.d_type) {
#define QEXO_DOWN(D) case D: native_down_kernel<D><<<dim3(2560 / 8, cap), 256, 0, s>>>(ptr, start, ng, dst, hq, L, out); break
        QEXO_DOWN(8); QEXO_DOWN(20); QEXO_DOWN(42);
#undef QEXO_DOWN
        default: std::fprintf(stderr, "QEXO: unsupported down format %d\n", L.d_type); std::exit(1);
    }
    qexo_delta<T, true><<<cap, 256, 0, s>>>(nullptr, start, ng, dst, tok, ids, h, nullptr, nullptr, out, table);
    check("QEXO routed LoRA");
}

void qexo_grouped(const NativeExpertLayout& L, const unsigned long long* ptr, const int* start, const int* ng,
                  const int* dst, const int* tok, int cap, const void* quant, void* scratch, float* out,
                  void* stream, const float* x, const int* ids, const void* const* table, int width) {
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const block_q8_1*>(quant);
    auto* ax = static_cast<float*>(scratch);
    if (width == 4) qexo_decode<float>(L, ptr, start, ng, dst, tok, cap, xq, ax, out, s, x, ids, table);
    else qexo_decode<uint16_t>(L, ptr, start, ng, dst, tok, cap, xq, ax, out, s, x, ids, table);
}

// A group reuses the same weights across all of its token rows, even when
// the base blobs came from different tiers. The staging copy, both projections
// and the next group's upload are ordered on the prompt compute stream.
struct QexoIds { int value[QexoBatch::max_experts]; };
__global__ void qexo_stage(const uint4* mapped, uint4* stage, QexoIds ids, int words) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < words) stage[blockIdx.y * words + w] = mapped[ids.value[blockIdx.y] * words + w];
}

template<int Type>
static void qexo_raw_gu(const I8Args& a, cudaStream_t s) {
    // 32 routed rows/CTA; keep the original IQ unpacking and int8 scales.
    constexpr size_t bytes = I8Smem<Type, 2>::bytes;
    static_assert(bytes <= I8_SMEM_48K);
    i8_kernel<Type, true, 2, false, false, true><<<dim3((unsigned)a.tiles_ub, 20), I8_NT, bytes, s>>>(
        a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, nullptr, a.out, a.L, 0);
}

void qexo_prefill(const NativeExpertLayout& L, const QexoBatch& batch, const int32_t* experts,
                  const unsigned long long* blobs, const int32_t* starts, const int32_t* count,
                  const int32_t* identity, const int32_t* tokens, int groups, int rows,
                  const void* xq, float* scratch, float* output, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    QexoIds ids{};
    std::memcpy(ids.value, experts, groups * sizeof(int32_t));
    const int words = QexoBatch::elements * batch.width / sizeof(uint4);
    qexo_stage<<<dim3((words + 255) / 256, groups), 256, 0, s>>>(
        static_cast<const uint4*>(batch.weights), static_cast<uint4*>(batch.stage), ids, words);
    // The existing 1280 floats per row hold H (640), Hq (180) and tile
    // offsets. Dm holds the raw gate/up pair only until H and Hq are ready.
    float* h = scratch;
    auto* hq = reinterpret_cast<block_q8_1*>(h + rows * 640);
    auto* tiles = reinterpret_cast<int32_t*>(hq + rows * 20);
    i8_tiles_kernel<<<1, 256, 0, s>>>(starts, count, 32, tiles);
    const I8Args a{blobs, starts, count, tiles, tokens, identity, static_cast<const block_q8_1*>(xq),
                   hq, output, L, rows / 32 + groups, 0};
    switch (L.gu_type) {
        case 18: qexo_raw_gu<18>(a, s); break;
        case 21: qexo_raw_gu<21>(a, s); break;
        case 22: qexo_raw_gu<22>(a, s); break;
        case 23: qexo_raw_gu<23>(a, s); break;
        default: std::fprintf(stderr, "QEXO: invalid prompt gate/up format %d\n", L.gu_type); std::exit(1);
    }
    if (batch.width == 4)
        qexo_delta<float, false, true><<<dim3(rows, 2), 256, 0, s>>>(static_cast<const float*>(batch.stage), starts, count, nullptr, tokens, nullptr, batch.mixed, output, output + 640, nullptr);
    else
        qexo_delta<uint16_t, false, true><<<dim3(rows, 2), 256, 0, s>>>(static_cast<const uint16_t*>(batch.stage), starts, count, nullptr, tokens, nullptr, batch.mixed, output, output + 640, nullptr);
    qexo_hidden<<<(rows * 640 + 255) / 256, 256, 0, s>>>(output, output + 640, starts, count, h, hq);
    switch (L.d_type) {
        case 8: i8_launch_tm_g<8, false, 2, false>(a, s); break;
        case 20: i8_launch_tm_g<20, false, 2, false>(a, s); break;
        case 42: i8_launch_tm_g<42, false, 2, false>(a, s); break;
        default: std::fprintf(stderr, "QEXO: invalid prompt down format %d\n", L.d_type); std::exit(1);
    }
    if (batch.width == 4)
        qexo_delta<float, true, true><<<rows, 256, 0, s>>>(static_cast<const float*>(batch.stage), starts, count, nullptr, nullptr, nullptr, h, nullptr, nullptr, output);
    else
        qexo_delta<uint16_t, true, true><<<rows, 256, 0, s>>>(static_cast<const uint16_t*>(batch.stage), starts, count, nullptr, nullptr, nullptr, h, nullptr, nullptr, output);
    check("QEXO grouped prompt experts");
}
