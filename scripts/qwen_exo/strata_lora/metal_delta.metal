// Compiled alongside moe_route. plan[P_TOKENT + slot] maps the token's
// top-k order to the entry order used by both the resident and SSD kernels.
inline float qexo_weight(device const ushort* w, uint index, uint width) {
    return width == 2 ? as_type<float>(uint(w[index]) << 16)
                      : as_type<float>(uint(w[2 * index]) | (uint(w[2 * index + 1]) << 16));
}

kernel void qexo_delta(device const ushort* weights [[buffer(0)]], device const float* x [[buffer(1)]],
                       device const int* ids [[buffer(2)]], device const int* plan [[buffer(3)]],
                       device float* delta [[buffer(4)]], constant uint& width [[buffer(5)]],
                       constant uint& down [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]], ushort warp [[simdgroup_index_in_threadgroup]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    const uint slot = group.x;
    const uint entry = uint(plan[P_TOKENT + slot]);
    const uint i = down ? 640 : 2560, o = down ? 2560 : 640;
    const uint p = down ? 2 : group.y;
    const uint base = (uint(ids[slot]) * 3 + p) * 25600;
    const uint row = down ? entry : slot / 10;
    threadgroup float ax[8];
    float v = 0;
    for (uint k = lane; k < i; k += 32) v += qexo_weight(weights, base + warp * i + k, width) * x[row * i + k];
    v = simd_sum(v);
    if (!lane) ax[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < o; j += 256) {
        const uint b = base + 8 * (i + j);
        float lo = 0, hi = 0;
        for (uint k = 0; k < 4; ++k) {
            lo += qexo_weight(weights, b + k, width) * ax[k];
            hi += qexo_weight(weights, b + k + 4, width) * ax[k + 4];
        }
        delta[(down ? entry : entry * 2 + p) * o + j] = lo + hi;
    }
}
