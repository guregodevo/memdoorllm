#!/usr/bin/env python3
"""topk-warp.py LLAMA_SRC_DIR: ggml-cuda's TOP_K takes a row of at most 1,024 values with one warp when the
node's op_params[1] is 2: k rounds of the warp's argmax over the values its lanes hold, the largest first, ties
to the lowest index (a stable descending sort's first k, in its order). An MoE router's top 8 of 128 scores
by ggml's bitonic argsort took 6.96 us a row on an RTX 5090, 48 a decode step of Inkling 2 Mini
(2026-12-11). Applied after topk-select.py. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: topk-warp"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"topk-warp: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
// One warp a row of at most VPL*32 values: the indices of the k largest, the largest first, ties to the
// lowest index. Each round takes the warp's largest value and removes it from the lane that holds it.
template <int VPL>
static __global__ void memdoorllm_topk_warp(const float * x, int * dst, const int ncols, const int k, const int64_t nrows) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const float * xr   = x + row * ncols;
    int *         dr   = dst + row * k;
    const int     lane = threadIdx.x;

    float v[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int i = j * WARP_SIZE + lane;
        v[j]        = i < ncols ? xr[i] : -INFINITY;
    }
    for (int t = 0; t < k; ++t) {
        float bv = v[0];
        int   bi = lane;
#pragma unroll
        for (int j = 1; j < VPL; ++j) {
            if (v[j] > bv) {
                bv = v[j];
                bi = j * WARP_SIZE + lane;
            }
        }
#pragma unroll
        for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int   oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            dr[t] = bi;
        }
        if (bi % WARP_SIZE == lane) {
#pragma unroll
            for (int j = 0; j < VPL; ++j) {
                if (j == bi / WARP_SIZE) {
                    v[j] = -INFINITY;
                }
            }
        }
    }
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    if (ggml_get_op_params_i32(dst, 1) == 1 && ncols < INT32_MAX) {''', '''    if (ggml_get_op_params_i32(dst, 1) == 2 && ncols <= 32 * WARP_SIZE && k <= ncols) {
        const dim3 block(WARP_SIZE, 4, 1);
        const dim3 grid((unsigned) ((nrows + 3) / 4), 1, 1);
        if (ncols <= 4 * WARP_SIZE) {
            memdoorllm_topk_warp<4><<<grid, block, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k, nrows);
        } else if (ncols <= 8 * WARP_SIZE) {
            memdoorllm_topk_warp<8><<<grid, block, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k, nrows);
        } else if (ncols <= 16 * WARP_SIZE) {
            memdoorllm_topk_warp<16><<<grid, block, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k, nrows);
        } else {
            memdoorllm_topk_warp<32><<<grid, block, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k, nrows);
        }
        return;
    }
    if (ggml_get_op_params_i32(dst, 1) == 1 && ncols < INT32_MAX) {''')
p.write_text(s)
print("topk-warp: patched", p)
