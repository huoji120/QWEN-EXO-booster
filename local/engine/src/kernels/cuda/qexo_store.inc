// Included in strata::kernels in loop_adapter.cu. Single visible device, one
// pass. Use only the projection store and its two stream-specific scratch areas.
namespace {
struct QexoWeights {
    void* host[48]{};
    void* mapped[48]{};
    void* batch_stage = nullptr;
    const void** decode = nullptr;
    int width = 0;
    ~QexoWeights() { for (auto* p : host) if (p) cudaFreeHost(p); }
};
QexoWeights qexo_weights;
}

bool qexo_load(std::string& err) {
    try {
        qexo::Reader input;
        auto& st = current_store();
        st.device = current_dev();
        std::vector<float> dense(qexo::dense_count());
        input.dense(dense.data());
        float* base = st.upload_f32(dense, err);
        if (!base) return false;
        st.d_lora_tmp = static_cast<float*>(st.alloc_dev(kChunkTok * kMaxRank * sizeof(float), err));
        st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev(kChunkTok * kMaxRank * sizeof(float), err));
        if (!st.d_lora_tmp || !st.d_sh_lora_tmp) return false;
        qexo_weights.batch_stage = st.alloc_dev(QexoBatch::max_experts * QexoBatch::elements * input.width, err);
        if (!qexo_weights.batch_stage) return false;
        const int count = static_cast<int>(LoopTarget::kCount);
        g_pub.core_end = qexo::first;
        g_pub.coda_lora_layers = qexo::layers - qexo::first;
        st.coda_loras.resize(g_pub.coda_lora_layers * count);
        qexo_weights.width = input.width;
        for (int l = qexo::first; l < qexo::layers; ++l) {
            for (int t = 0; t < 13; ++t) if (qexo::present(l, t)) {
                const auto p = qexo::shapes[t];
                st.coda_loras[(l - qexo::first) * count + t] = {base, base + p.in * p.rank, p.in, p.out, p.rank};
                base += (p.in + p.out) * p.rank;
            }
            // Shared with the CPU pool. Graphs capture fixed mapped pointers,
            // not an expert ID. Read only the rows selected by each route.
            auto& host = qexo_weights.host[l];
            cudaError_t status = cudaHostAlloc(&host, input.route_bytes(), cudaHostAllocMapped);
            if (status == cudaSuccess) status = cudaHostGetDevicePointer(&qexo_weights.mapped[l], host, 0);
            if (status != cudaSuccess) {
                err = std::string("QEXO: cannot pin routed adapter: ") + cudaGetErrorString(status);
                return false;
            }
            input.routed(host);
            qexo::host_layer[l] = {static_cast<const unsigned char*>(host), static_cast<int>(input.width)};
        }
        st.ready = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what(); return false;
    }
}

// Keep the adapter ranking tied to the startup profile, not the base cache's
// physical slots: a lent/evicted base slot must never alias another expert's BA.
bool qexo_cache_routes(const std::vector<std::pair<int32_t, int32_t>>& profile, int mib, std::string& err) {
    auto& st = current_store();
    constexpr int experts = 512;
    constexpr int total = (qexo::layers - qexo::first) * experts;
    const size_t bytes = QexoBatch::elements * qexo_weights.width;
    const size_t limit = static_cast<size_t>(mib) * 1048576 / bytes;
    std::vector<int> hot;
    std::vector<const void*> table(total);
    for (int l = qexo::first; l < qexo::layers; ++l) {
        auto* base = static_cast<const unsigned char*>(qexo_weights.mapped[l]);
        for (int e = 0; e < experts; ++e) table[(l - qexo::first) * experts + e] = base + e * bytes;
    }
    for (const auto& [l, e] : profile) {
        if (hot.size() == limit) break;
        if (l >= qexo::first) hot.push_back((l - qexo::first) * experts + e);
    }
    // Reserve before the engine sizes its base cache. No allocations or table
    // edits while a captured verifier graph can reference these addresses.
    qexo_weights.decode = static_cast<const void**>(st.alloc_dev(table.size() * sizeof(void*), err));
    if (!qexo_weights.decode) return false;
    if (!hot.empty()) {
        auto* gpu = static_cast<unsigned char*>(st.alloc_dev(hot.size() * bytes, err));
        if (!gpu) return false;
        for (size_t i = 0; i < hot.size(); ++i) {
            const int idx = hot[i];
            const auto* src = static_cast<const unsigned char*>(qexo_weights.host[qexo::first + idx / experts]);
            if (cudaMemcpyAsync(gpu + i * bytes, src + (idx % experts) * bytes, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "uploading a hot QXL expert failed";
                return false;
            }
            table[idx] = gpu + i * bytes;
        }
    }
    if (cudaMemcpy(qexo_weights.decode, table.data(), table.size() * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = "uploading the QXL expert table failed";
        return false;
    }
    std::fprintf(stderr, "QWEN-EXO: QXL hot experts %zu/%d, %.1f MiB on device, others mapped\n",
                 hot.size(), total, hot.size() * bytes / 1048576.0);
    return true;
}

const void* const* qexo_decode_rows(int layer, int& width) {
    width = qexo_weights.width;
    return qexo_weights.decode + (layer - qexo::first) * 512;
}

void* qexo_batch_stage() { return qexo_weights.batch_stage; }

const void* qexo_route(int l, int& width) {
    width = qexo_weights.width;
    return qexo_weights.mapped[l];
}
