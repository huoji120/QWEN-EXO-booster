"""Attach the QEXO projections to the normal Metal window and its streaming cuts."""


def _shaders(tree):
    # Specialize just the regular GGUF kernels, leaving the first 16 layers,
    # off-model utilities, and other shader users on their original buffer ABI.
    path = 'metal/kernels/moe.metal'
    text = tree.read(path)
    start = text.index('template <int F, int LPR, int NR, int NE>\nstatic inline void gu_body(')
    end = text.index('// ---- down experts in the K-quants', start)
    source = text[start:text.index('// bench probe', start)] + text[text.index('template <int F, int LPR, int NR, int SG>\nkernel void moe_gu(', start):end]
    # Add the delta before each nonlinearity and before the router weight.
    for name in ('gu_body', 'dn_body', 'moe_gu', 'moe_down'):
        source = source.replace(name, 'qexo_' + name)
    source = source.replace('threadgroup const uint* tab) {', 'threadgroup const uint* tab, device const float* delta) {')
    source = source.replace('li, a, tab);', 'li, a, tab, delta);')
    for i in reversed(range(6, 10)):
        source = source.replace(f'[[buffer({i})]]', f'[[buffer({i + 1})]]')
    source = source.replace('device const uint* smap', 'device const float* delta [[buffer(6)]], device const uint* smap')
    source = source.replace('const float gv = lane_sum<LPR>(ag[r][t]), uv = lane_sum<LPR>(au[r][t]);', '''
            const int j = (c + t) * 1280 + row0 + r;
            const float gv = lane_sum<LPR>(ag[r][t]) + delta[j];
            const float uv = lane_sum<LPR>(au[r][t]) + delta[j + 640];''')
    source = source.replace('as_type<float>(plan[P_EW + c + t]) * v;',
                            'as_type<float>(plan[P_EW + c + t]) * (v + delta[(c + t) * 2560 + row0 + r]);')
    if (source.count('delta [[buffer(6)]]') != 2 or source.count('tab, delta);') != 16 or
            source.count('delta[') != 3 or source.count('const float* delta) {') != 2):
        raise ValueError('Incompatible Metal expert templates')
    # Tile choices are the default desktop choices in Window::layer. Do not
    # depend on preprocessor stringification of the upstream numeric type IDs.
    for kind, formats, tiles in [('gu', (18, 21, 22, 23), ((32, 1),)),
                                  ('down', (8, 20, 142), ((4, 2), (8, 1)))]:
        for fmt in formats:
            for lanes, rows in tiles:
                fn = f'qexo_moe_{kind}<{fmt}, {lanes}, {rows}, 4>'
                source += (f'template [[host_name("qexo_moe_{kind}_{fmt}_{lanes}_{rows}_4")]] '
                           f'kernel decltype({fn}) {fn};\n')
    tree.before(path, '// ---- instantiations: moe_gu_', tree.asset('metal_delta.metal') + '\n' + source + '\n')


def apply(tree):
    _shaders(tree)
    window = 'metal/src/engine/window.cpp'
    loop = 'metal/src/engine/loop.inc'
    tree.copy('metal_store.inc', 'metal/src/engine/qexo_store.inc')
    tree.before(window, '#include "loop_vhead.h"', '#include "strata/kernels/qexo_adapter.hpp"\n')
    tree.before(window, '    bool loop_open(std::string& err);', '''
    bool qexo_open(std::string& err);
    mtl::Buffer qexo_routed_[48], qexo_tmp_;
    uint32_t qexo_width_ = 0;
    void qexo_delta(std::vector<mtl::Dispatch>&, int l, int ntok, uint32_t down);
''')
    tree.before(loop, 'bool Window::loop_open(std::string& err) {', '#include "qexo_store.inc"\n')
    tree.change(loop, '    if (!lp_) {\n        for (int l = 1; l < G_NL; ++l) layer(ds, l, Tn, pos0);',
                '    if (!lp_ || lp_->T == 1) {\n        for (int l = 1; l < G_NL; ++l) layer(ds, l, Tn, pos0);')
    tree.change(window, '    if (loop_adapter_wanted() && !loop_open(err)) return false;', '''    if (sx_on_ || nexp_ != 512 || kqp_metal_on_ || metal_f16()) {
        err = "QEXO needs the native Flash-Next 512-expert FP32 window"; return false;
    }
    if (!qexo_open(err)) return false;''')
    # Insert before the expert stream's hand-off to the host. Both the plan
    # and the unscaled activation plane are available by this point.
    tree.before(window, '        const std::string gun = use_gu_sg ?', '''
        const bool adapted = l >= 16;
        if (adapted) qexo_delta(ds, l, ntok, 0);
''')
    tree.change(window, '        const std::string gun = use_gu_sg ?', '        std::string gun = use_gu_sg ?')
    tree.change(window, '        const std::string dnn = use_dn_sg ?', '        std::string dnn = use_dn_sg ?')
    tree.before(window, '        const mtl::Buffer& EW = stream_ ? st_->chunk(0) : W_;\n        // function constant 23', '''
        if (adapted) { gun = "qexo_" + gun; dnn = "qexo_" + dnn; }
''')
    tree.before(window, '        if (m16) {   // x from the half plane', '        if (adapted) g.args.push_back(mtl::Arg::B(qexo_tmp_));\n')
    tree.before(window, '        if (m16) dd.args = {mtl::Arg::B(EW, ebase)', '''
        if (adapted) {
            qexo_delta(ds, l, ntok, 1);
            dd.args.push_back(mtl::Arg::B(qexo_tmp_));
        }
''')
