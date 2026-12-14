#!/usr/bin/env python3
"""depth-mix-weighted-norm.py LLAMA_SRC_DIR: ggml-cuda's depth mix of one query (depth_mix_f32) also takes the
weighted RMS norm that reads its result, where an RMS_NORM and a MUL by a weight row follow it (through reshapes
and views of the whole result). Inkling 2 normalizes each layer's mix before the attention and before the MLP
(InputNorm, PostNorm): a decode step of Inkling 2 Mini at 12 rows ran 96 of those norms as kernels of their own,
1.95 us each after the mix (RTX 5090, 2026-12-14, finding 311). The kernel writes the mix, sums its squares,
and writes what each thread wrote scaled by rsqrt(mean + eps) and the weight, as rms_norm then mul do, into
the MUL's result; the mix stays written for any other reader. MEMDOORLLM_GGML_DEPTH_MIX_NORM=0 in the environment leaves the norm to its kernel.
Runs after depth-mix-rows.py and
depth-mix-temp.py (fetch-ggml.sh applies the patches in name order). Idempotent."""
import pathlib, sys

MARK = "// memdoorllm: depth-mix-weighted-norm"
root = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"


def once(s, old, new, what):
    if s.count(old) != 1:
        sys.exit("depth-mix-weighted-norm: %s was not found once" % what)
    return s.replace(old, new)


p = root / "fusion.cu"
s = p.read_text()
if MARK in s:
    sys.exit(0)
OLD = '''    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1)) {
        return 0;
    }
'''
s = once(s, OLD, '''    ''' + MARK + '''
    // one query, read through reshapes and views of the whole result by RMS_NORM then MUL by a weight row:
    // the kernel writes the norm's result
    if (Q == 1) {
        static const bool with_norm = [] {
            const char * e = getenv("MEMDOORLLM_GGML_DEPTH_MIX_NORM");
            return e == nullptr || e[0] != '0';
        }();
        ggml_op             ops3[31];
        int                 outs[31];
        int                 nouts = 0;
        int                 m    = 0;
        int                 k    = i + n;
        const ggml_tensor * prev = mm2;
        for (; m < n; ++m) {
            ops3[m] = ops[m];
        }
        outs[nouts++] = i + n - 1; // the mix, and the views of it below, stay results
        while (with_norm && k < cgraph->n_nodes && m < 28 &&
               (cgraph->nodes[k]->op == GGML_OP_RESHAPE || cgraph->nodes[k]->op == GGML_OP_VIEW) &&
               cgraph->nodes[k]->src[0] == prev && cgraph->nodes[k]->view_offs == 0 &&
               ggml_is_contiguous(cgraph->nodes[k]) && ggml_nelements(cgraph->nodes[k]) == ne*T) {
            ops3[m++]     = cgraph->nodes[k]->op;
            outs[nouts++] = k;
            prev          = cgraph->nodes[k];
            ++k;
        }
        if (with_norm && k + 1 < cgraph->n_nodes) {
            const ggml_tensor * rn = cgraph->nodes[k];
            ggml_tensor *       ml = cgraph->nodes[k + 1];
            const ggml_tensor * w  = ml->src[1];
            if (rn->op == GGML_OP_RMS_NORM && rn->src[0] == prev && rn->type == GGML_TYPE_F32 && rn->ne[0] == ne &&
                ml->op == GGML_OP_MUL && ml->src[0] == rn && w != nullptr && w->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(w) && w->ne[0] == ne && ggml_nrows(w) == 1 && ml->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(ml) && ggml_nelements(ml) == ne*T) {
                ops3[m++]     = GGML_OP_RMS_NORM;
                ops3[m++]     = GGML_OP_MUL;
                outs[nouts++] = k + 1;
                if (ggml_can_fuse_subgraph(cgraph, i, m, ops3, outs, nouts) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, m, outs, nouts)) {
                    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f,
                            query, ggml_get_op_params_f32(sm, 0), mm2, w, ggml_get_op_params_f32(rn, 0), ml);
                    return m - 1;
                }
            }
        }
    }

''' + OLD, "the depth mix's fusion")
p.write_text(s)

p = root / "inkling2.cuh"
s = p.read_text()
s = once(s, '''        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst);''',
         '''        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst,
        const ggml_tensor * norm_w = nullptr, float norm_eps = 0.0f, ggml_tensor * norm_dst = nullptr); ''' + MARK, "the depth mix's declaration")
p.write_text(s)

p = root / "inkling2.cu"
s = p.read_text()
s = once(s, '''        const bool norm_cur, const float eps, const float scale, const bool by_rows) { // memdoorllm: depth-mix-rows''',
         '''        const bool norm_cur, const float eps, const float scale, const bool by_rows, // memdoorllm: depth-mix-rows
        const float * norm_w, const float norm_eps, float * norm_dst) { ''' + MARK, "the depth mix kernel's parameters")
s = once(s, '''    p_cur *= inv*sc;

    for (int i = tid*VEC; i < n; i += block_size*VEC) {''', '''    p_cur *= inv*sc;

    float ss = 0.0f; // with norm_w: the sum of squares of what this thread writes
    for (int i = tid*VEC; i < n; i += block_size*VEC) {''', "the depth mix kernel's output loop")
s = once(s, '''        // dst is [Q, n, T]
        if (by_rows) { // dst is [n, Q, T]''', '''        if (norm_w != nullptr) {
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                ss += o[j]*o[j];
            }
        }
        // dst is [Q, n, T]
        if (by_rows) { // dst is [n, Q, T]''', "the depth mix kernel's store")
s = once(s, '''            depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
        }
    }
}
''', '''            depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
        }
    }

    if (norm_w != nullptr) { ''' + MARK + '''
        // Q == 1: dst is [n, T]; each thread writes the elements it wrote, scaled as rms_norm then mul by the
        // weight do, into norm_dst [n, T]
        __shared__ float s_ss[NW];
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            s_ss[warp] = ss;
        }
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            tot += s_ss[w];
        }
        const float r = rsqrtf(tot/n + norm_eps);
        for (int i = tid*VEC; i < n; i += block_size*VEC) {
            float o[VEC];
            float wv[VEC];
            depth_mix_load(o, dst + (int64_t) t*n + i);
            depth_mix_load(wv, norm_w + i);
#pragma unroll
            for (int j = 0; j < VEC; ++j) {
                o[j] = (o[j]*r)*wv[j];
            }
            depth_mix_store(norm_dst + (int64_t) t*n + i, o, 1);
        }
    }
}
''', "the depth mix kernel's end")
s = once(s, '''        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];''', '''        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst,
        const ggml_tensor * norm_w, float norm_eps, ggml_tensor * norm_dst) { ''' + MARK + '''
    const int64_t n = cur->ne[0];''', "the depth mix's definition")
s = once(s, '''    GGML_ASSERT(ggml_is_contiguous(dst) && (by_rows || (dst->ne[0] == Q && dst->ne[1] == n)) && dst->ne[2] == T);''',
         '''    GGML_ASSERT(ggml_is_contiguous(dst) && (by_rows || (dst->ne[0] == Q && dst->ne[1] == n)) && dst->ne[2] == T);
    GGML_ASSERT(norm_w == nullptr || (Q == 1 && norm_dst != nullptr && ggml_is_contiguous(norm_dst) &&
        ggml_nelements(norm_dst) == n*T)); ''' + MARK,
         "the depth mix's shape assert")
s = once(s, '''        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data) % 16 == 0;''',
         '''        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data |
         (uintptr_t) (norm_w != nullptr ? norm_w->data : nullptr) | (uintptr_t) (norm_dst != nullptr ? norm_dst->data : nullptr)) % 16 == 0;''', "the depth mix's alignment check")
s = once(s, '''            norm_cur, eps, scale, by_rows);''', '''            norm_cur, eps, scale, by_rows,
            norm_w != nullptr ? (const float *) norm_w->data : nullptr, norm_eps,
            norm_dst != nullptr ? (float *) norm_dst->data : nullptr);''', "the depth mix kernel's launch")
p.write_text(s)
print("depth-mix-weighted-norm: patched", root)
