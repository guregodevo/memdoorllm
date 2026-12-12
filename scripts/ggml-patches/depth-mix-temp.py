#!/usr/bin/env python3
"""depth-mix-temp.py LLAMA_SRC_DIR: ggml-cuda's depth mix (depth_mix_f32, one kernel for a norm, a concat, two
matmuls, a softmax, a transpose and a copy) also runs where its result was allocated over an input: into a
buffer of the pool, then one copy. b13070 ran the nodes there. That was 1 of the 87 depth mixes of a decode step
of Inkling 2 Mini, none after an unrelated change of nodes, which moved that layer's rounding and 2 of 6 greedy
replies with it (RTX 5090, 2026-12-12). moe-reduce-temp.py does the same for the experts' sum. Switched on by
MEMDOORLLM_GGML_DEPTH_MIX_TEMP=1 in the environment; memdoorllm_depth_mix_temp_v1, exported, tells memdoorllm
the patch is in. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/fusion.cu"
s = p.read_text()
MARK = "// memdoorllm: depth-mix-temp"
if MARK in s:
    sys.exit(0)

OLD = '''    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
'''
if s.count(OLD) != 1:
    sys.exit("depth-mix-temp: the depth mix's fusion was not found once")
s = s.replace(OLD, '''    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) { ''' + MARK + '''
        static const bool via_temp = [] {
            const char * e = getenv("MEMDOORLLM_GGML_DEPTH_MIX_TEMP");
            return e != nullptr && e[0] == '1';
        }();
        if (!via_temp) {
            return 0;
        }
        // the result lies over an input: mix into the pool, then copy
        ggml_cuda_pool_alloc<char> tmp(cuda_ctx->pool(), ggml_nbytes(mm2));
        ggml_tensor                o = *mm2;
        o.data                       = tmp.get();
        ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), &o);
        CUDA_CHECK(cudaMemcpyAsync(mm2->data, tmp.get(), ggml_nbytes(mm2), cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
        return n - 1;
    }
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
''')
s += "\n" + MARK + '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_depth_mix_temp_v1(void) {
    return 1;
}
'''
p.write_text(s)
print("depth-mix-temp: patched", p)
