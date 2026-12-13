#!/usr/bin/env python3
"""depth-mix-rows.py LLAMA_SRC_DIR: ggml-cuda's depth mix (depth_mix_f32) writes the mix of several queries in
the order it is read. The kernel writes [Q, n, T]; a layer reads [n, Q, T], so a permute and a copy followed
it (cpy_scalar_transpose, 8 µs, 32 times a decode step of Inkling 2 Mini at 8 rows, 258 µs of 11.2 ms, RTX
5090, 2026-12-13). The fusion now takes the permute and the copy when they follow, and the kernel writes the
copy's memory in its order: the same sums, one kernel less. MEMDOORLLM_GGML_DEPTH_MIX_ROWS=0 in the
environment leaves the two nodes; memdoorllm_depth_mix_rows_v1, exported, tells memdoorllm the patch is in.
Idempotent."""
import pathlib, sys

MARK = "// memdoorllm: depth-mix-rows"
root = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"


def once(s, old, new, what):
    if s.count(old) != 1:
        sys.exit("depth-mix-rows: %s was not found once" % what)
    return s.replace(old, new)


p = root / "fusion.cu"
s = p.read_text()
if MARK in s:
    sys.exit(0)
OLD = '''        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }
'''
s = once(s, OLD, OLD + '''
    ''' + MARK + '''
    // several queries are read as [n, Q, T]: where a permute and a copy follow, the kernel writes the copy
    if (Q > 1 && ne != Q && i + n + 1 < cgraph->n_nodes) {
        static const bool by_rows = [] {
            const char * e = getenv("MEMDOORLLM_GGML_DEPTH_MIX_ROWS");
            return e == nullptr || e[0] != '0';
        }();
        const ggml_tensor * pm  = cgraph->nodes[i + n];
        ggml_tensor *       cp2 = cgraph->nodes[i + n + 1];
        if (by_rows && pm->op == GGML_OP_PERMUTE && pm->src[0] == mm2 && cp2->op == GGML_OP_CONT && cp2->src[0] == pm &&
            pm->ne[0] == ne && pm->ne[1] == Q && pm->ne[2] == T && pm->ne[3] == 1 && pm->nb[0] == mm2->nb[1] &&
            pm->nb[1] == mm2->nb[0] && pm->nb[2] == mm2->nb[2] && cp2->type == GGML_TYPE_F32 && ggml_is_contiguous(cp2) &&
            cp2->ne[0] == ne && cp2->ne[1] == Q && cp2->ne[2] == T) {
            ggml_op ops2[10];
            for (int k = 0; k < n; ++k) {
                ops2[k] = ops[k];
            }
            ops2[n]     = GGML_OP_PERMUTE;
            ops2[n + 1] = GGML_OP_CONT;
            const int out2 = i + n + 1;
            if (ggml_can_fuse_subgraph(cgraph, i, n + 2, ops2, &out2, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, n + 2, &out2, 1)) {
                ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f,
                        query, ggml_get_op_params_f32(sm, 0), cp2);
                return n + 1;
            }
        }
    }
''', "the depth mix's shape check")
s += "\n" + MARK + '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_depth_mix_rows_v1(void) {
    return 1;
}
'''
p.write_text(s)

p = root / "inkling2.cu"
s = p.read_text()
s = once(s, '''        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;''', '''        const bool norm_cur, const float eps, const float scale, const bool by_rows) { ''' + MARK + '''
    ggml_cuda_pdl_lc();
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;''', "the depth mix kernel's parameters")
s = once(s, '''        depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);''', '''        if (by_rows) { // dst is [n, Q, T]
            depth_mix_store(dst + ((int64_t) t*Q + q)*n + i, o, 1);
        } else {
            depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
        }''', "the depth mix kernel's store")
s = once(s, '''    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == Q && dst->ne[1] == n && dst->ne[2] == T);''',
         '''    const bool by_rows = Q != n && dst->ne[0] == n && dst->ne[1] == Q; ''' + MARK + '''
    GGML_ASSERT(ggml_is_contiguous(dst) && (by_rows || (dst->ne[0] == Q && dst->ne[1] == n)) && dst->ne[2] == T);''',
         "the depth mix's shape assert")
s = once(s, '''            (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
            norm_cur, eps, scale);''', '''            (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
            norm_cur, eps, scale, by_rows);''', "the depth mix kernel's launch")
p.write_text(s)
print("depth-mix-rows: patched", root)
