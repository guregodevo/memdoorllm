#!/usr/bin/env python3
"""moe-reduce-temp.py LLAMA_SRC_DIR: ggml-cuda's sum of a mixture of experts' outputs by their weights
(moe_weighted_reduction_f32, one kernel for a multiply, k views and k-1 adds) also runs where its result was
allocated over an input: into a buffer of the pool, then one copy. b13070 ran the 2k nodes there. Which layers
that was followed the allocator's free list: 7 of Inkling 2 Mini's 48 layer visits in one graph, 8 after an
unrelated change of nodes, so that change moved the rounding of a layer and a greedy reply with it (RTX 5090,
2026-12-12). Switched on by MEMDOORLLM_GGML_MOE_REDUCE_TEMP=1 in the environment; memdoorllm_moe_reduce_temp_v1,
exported, tells memdoorllm the patch is in. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/fusion.cu"
s = p.read_text()
MARK = "// memdoorllm: moe-reduce-temp"
if MARK in s:
    sys.exit(0)

OLD = '''            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
'''
if s.count(OLD) != 1:
    sys.exit("moe-reduce-temp: the fused sum's call was not found once")
s = s.replace(OLD, OLD + '''            ''' + MARK + '''
            static const bool via_temp = [] {
                const char * e = getenv("MEMDOORLLM_GGML_MOE_REDUCE_TEMP");
                return e != nullptr && e[0] == '1';
            }();
            if (via_temp) {
                // the result lies over an input: sum into the pool, then copy
                ggml_cuda_pool_alloc<char> tmp(cuda_ctx->pool(), ggml_nbytes(match.dst));
                ggml_tensor                out = *match.dst;
                out.data                       = tmp.get();
                ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, match.experts, match.expert_scale, match.weights, &out);
                CUDA_CHECK(cudaMemcpyAsync(match.dst->data, tmp.get(), ggml_nbytes(match.dst), cudaMemcpyDeviceToDevice,
                                           cuda_ctx->stream()));
                return match.node_count - 1;
            }
''')
s += "\n" + MARK + '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_moe_reduce_temp_v1(void) {
    return 1;
}
'''
p.write_text(s)
print("moe-reduce-temp: patched", p)
