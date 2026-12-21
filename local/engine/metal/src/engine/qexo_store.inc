// Included after Window::LoopA is complete. The projection lookup uses pass
// zero exclusively. No cross-pass buffers, workspace entry or extra KV slots.
bool Window::qexo_open(std::string& err) {
    try {
        qexo::Reader input;
        auto data = std::make_unique<LoopA>();
        auto& L = *data;
        L.W = cx_->alloc(qexo::dense_count() * sizeof(float));
        L.tmp = cx_->alloc(32 * MAXT * sizeof(float));
        qexo_tmp_ = cx_->alloc((size_t) MAXT * TOPK * N * sizeof(float));
        if (!L.W.ptr || !L.tmp.ptr || !qexo_tmp_.ptr) throw std::runtime_error("QEXO: Metal dense/scratch allocation failed");
        input.dense(L.W.as<float>());
        qexo_width_ = input.width;
        size_t offset = 0;
        for (int l = qexo::first; l < qexo::layers; ++l) {
            for (int t = 0; t < 13; ++t) if (qexo::present(l, t)) {
                const auto s = qexo::shapes[t];
                L.lora[LoopA::key(0, l, t)] = {offset, offset + 4 * s.in * s.rank,
                    (uint32_t)s.in, (uint32_t)s.out, (uint32_t)s.rank};
                offset += 4 * (s.in + s.out) * s.rank;
            }
            qexo_routed_[l] = cx_->alloc(input.route_bytes());
            if (!qexo_routed_[l].ptr) throw std::runtime_error("QEXO: Metal routed allocation failed");
            input.routed(qexo_routed_[l].ptr);
        }
        const auto lib = strata_metal::lib_loop(engine_msl_dir());
        L.lib = cx_->compile(lib.files, lib.prelude);
        if (L.lib < 0) throw std::runtime_error("QEXO: dense Metal kernels unavailable");
        lp_ = data.release();
        return true;
    } catch (const std::exception& ex) {
        err = ex.what(); return false;
    }
}

void Window::qexo_delta(std::vector<mtl::Dispatch>& ds, int l, int ntok, uint32_t down) {
    mtl::Dispatch d;
    d.p = P(lib_, "qexo_delta", {}, "qexo_delta");
    d.args = {mtl::Arg::B(qexo_routed_[l]), mtl::Arg::B(down ? h_ : XF_.b),
              mtl::Arg::B(ids_), mtl::Arg::B(plan_), mtl::Arg::B(qexo_tmp_),
              mtl::Arg::V(qexo_width_), mtl::Arg::V(down)};
    d.grid[0] = ntok * TOPK;
    d.grid[1] = down ? 1 : 2;
    d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
}
