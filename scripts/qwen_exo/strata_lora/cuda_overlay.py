"""Hooks for the pinned Flash-Next CUDA engine. All edits apply only to a private build tree."""


def apply(tree):
    tree.copy('qexo_cpu.hpp', 'include/strata/kernels/qexo_cpu.hpp')
    tree.copy('cuda_store.inc', 'src/kernels/cuda/qexo_store.inc')
    tree.copy('cuda_routes.inc', 'src/kernels/cuda/qexo_routes.inc')
    tree.change('cmake/strata_geometry.cmake',
                'if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")\n  set(STRATA_WITH_LOOP_BUILD ON)',
                'if(STRATA_ENABLE_CUDA AND NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "flash_next")\n  set(STRATA_WITH_LOOP_BUILD ON)')
    # iq_kernels.cu uses explicit template parameters on lambdas. CMake's
    # CXX_STANDARD alone does not select that dialect on all NVCC toolchains.
    tree.before('cmake/strata_gpu_engine.cmake', '    target_sources(strata_kernels PRIVATE src/kernels/cuda/loop_adapter.cu)',
                '    set_target_properties(strata_kernels PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)\\n')
    generate = 'src/program/generate.cpp'
    tree.before(generate, '    const int64_t mtp_drafter_mib =', '''
#ifndef STRATA_WITH_LOOP
#error Build the QEXO CUDA overlay with STRATA_GEOMETRY=flash_next and STRATA_ENABLE_CUDA=ON
#else
    if (multi_gpu || !native_pack || nib_asked || !strata::kernels::qexo_load(err)) {
        std::fprintf(stderr, "QEXO requires one native, non-nibble CUDA device: %s\\n", err.c_str());
        return 2;
    }
#endif
''')
    tree.before('include/strata/kernels/loop_adapter.hpp', 'const LoopAdapter& loop_adapter();', '''
bool qexo_load(std::string& err);
const void* qexo_route(int layer, int& width);
''')
    tree.before('include/strata/kernels/iq_kernels.hpp', 'void native_expert_grouped(const NativeExpertLayout& L,', '''
void qexo_grouped(const NativeExpertLayout&, const unsigned long long*, const int*, const int*,
                  const int*, const int*, int, const void*, void*, float*, void*,
                  const float*, const int*, const void*, int);
''')
    loop = 'src/kernels/cuda/loop_adapter.cu'
    tree.before(loop, '#include "strata/kernels/loop_adapter.hpp"',
                '#include "strata/kernels/qexo_adapter.hpp"\n#include "strata/kernels/qexo_cpu.hpp"\n')
    tree.before(loop, 'const LoopAdapter& loop_adapter() { return g_pub; }', '#include "qexo_store.inc"\n')
    # Never set loaded() for QEXO. The stock one-pass schedule/state slots
    # stay in use; only the LoRA lookup and projection hooks are activated.
    tree.change(loop, '    if (!loaded()) return nullptr;\n    const LoopAdapterStore& st = current_store();',
                '    const LoopAdapterStore& st = current_store();')
    tree.before('src/kernels/cuda/iq_kernels.cu', 'void native_expert_grouped(const NativeExpertLayout& L,',
                '#include "qexo_routes.inc"\n')
    verify = 'src/core/verify.cpp'
    # Reuse the LoRA-aware verifier's capture-safe QSA, GDN and shared expert
    # paths, not the workspace entry, recurrence, logits hook or bypass graph.
    tree.change(verify, '    const bool loop_on = loop_adapter().loaded() && !bypass_loaded_;',
                '    const bool loop_on = loop_adapter().has_sh_lora(0, 16);')
    tree.change(verify, '        if (strata::kernels::loop_adapter().loaded()) {\n            R_anchor_',
                '        if (strata::kernels::loop_adapter().has_sh_lora(0, 16)) {\n            R_anchor_')
    tree.before(verify, '            if (lay.native) {\n#if defined(STRATA_HAVE_Q4S)\n                const auto& f = lay.fmt[(size_t) l];', '''
            if (l >= 16) {
                const auto& f = lay.fmt[(size_t) l];
                int width = 0;
                const void* weights = qexo_route((int)l, width);
                if (!weights || f.had_gu || f.had_d || f.n_embd != 2560 || f.n_ff != 640 || K != 10)
                    throw std::runtime_error("QEXO: incompatible expert layout");
                auto layout = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                qexo_grouped(layout, gp, gs, gn, p_dst, p_tok, (int)cap,
                             nat_xq_ + (size_t)tb * (N / 32) * 36, hit_scratch_, dst_buf, cs,
                             mixed_ + tb * N, ids_ + tb * K, weights, width);
                return;
            }
''')
    tree.before(verify, '#include "strata/kernels/loop_adapter.hpp"', '#include <stdexcept>\n')
    _cpu_pool(tree)


def _cpu_pool(tree):
    # Not every SSD/host miss has a pinned base blob. Preserve the normal
    # host dispatcher, including its asynchronous reads and zero-copy offsets.
    header = 'include/strata/kernels/cpu/pool.hpp'
    tree.before(header, '#include "strata/kernels/cpu/expert.hpp"', '#include "strata/kernels/qexo_cpu.hpp"\n')
    tree.change(header, 'struct ExpertJobMulti {', '''struct ExpertJobMulti {
    qexo::HostWeights adapter;
    float ax[MAXT][3][8];''')
    source = 'src/core/expert_source.cpp'
    tree.before(source, '            jb.act[jb.nt] = &d.act_multi[(size_t) t];', '''
            const auto weights = d.layers >= 16 && d.layers < 48 ? qexo::host_layer[d.layers] : qexo::HostWeights{};
            jb.adapter = weights.data ? weights.expert((int)e) : qexo::HostWeights{};
            if (jb.adapter.data) {
                jb.adapter.project(x_f + t * H, 0, jb.ax[jb.nt][0]);
                jb.adapter.project(x_f + t * H, 1, jb.ax[jb.nt][1]);
            }
''')
    pool = 'src/kernels/cpu/pool.cpp'
    tree.before(pool, '#include "strata/kernels/cpu/pool.hpp"', '#include "strata/kernels/cpu/pool_quant.hpp"\n')
    tree.before(pool, '    if (mode_ == 5 && q2_native_kernels(nfmt->gu_type)) {', '''
    const auto& job = mjobs_[e];
    if (mode_ == 5 && job.adapter.data) {
        const auto dot = pq::traits(nfmt->gu_type);
        for (int r = r0; r < r1; ++r) {
            const auto* g = job.blob + (size_t)r * nfmt->gu_row;
            for (int t = 0; t < job.nt; ++t) {
                float gate = 0, up = 0;
                dot.dot(2560, &gate, g, job.nact[t]);
                dot.dot(2560, &up, g + nfmt->up_off, job.nact[t]);
                gate += job.adapter.delta(0, r, job.ax[t][0]);
                up += job.adapter.delta(1, r, job.ax[t][1]);
                sb.ff[t][r] = (gate / (1.f + std::exp(-gate))) * up;
            }
        }
        return;
    }
''')
    tree.before(pool, '\n}\n\nvoid ExpertPool::drain(int id, ExpertScratch& scratch, uint32_t epoch)', '''
    if (mode_ == 6 && job.adapter.data) {
        for (int t = 0; t < job.nt; ++t)
            for (int r = r0; r < r1; ++r) job.out[t][r] += job.adapter.delta(2, r, job.ax[t][2]);
    }''')
    # Keep the two phase barriers for a stable down A input. The alternate
    # dependency scheduler can quantize a completed expert before this point.
    tree.change(pool, 'if (dep_on_ && !static_slices_ && numa_n_ == 0 && n_ > 1 && !q2_native_kernels(f.gu_type)',
                'if (!mjobs_[0].adapter.data && dep_on_ && !static_slices_ && numa_n_ == 0 && n_ > 1 && !q2_native_kernels(f.gu_type)')
    tree.before(pool, '        for (int e = 0; e < nb; ++e)\n            for (int t = 0; t < mjobs_[e].nt; ++t)\n                if (q2_native_kernels(f.d_type))', '''
        for (int e = 0; e < nb; ++e) if (mjobs_[e].adapter.data)
            for (int t = 0; t < mjobs_[e].nt; ++t)
                mjobs_[e].adapter.project(split_multi_[(size_t)e].ff[t], 2, mjobs_[e].ax[t][2]);
''')
