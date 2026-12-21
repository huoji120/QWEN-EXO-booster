// Included in strata::kernels in loop_adapter.cu. Single visible device, one
// pass. Use only the projection store and its two stream-specific scratch areas.
namespace {
struct QexoWeights {
    void* host[48]{};
    void* mapped[48]{};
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

const void* qexo_route(int l, int& width) {
    width = qexo_weights.width;
    return qexo_weights.mapped[l];
}
