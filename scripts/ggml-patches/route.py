#!/usr/bin/env python3
"""route.py LLAMA_SRC_DIR: ggml-cuda's TOP_K gets an MoE router's two kernels, switched on by the node's
op_params[1]. 3: src0 is the router's logits [E, rows], src1 a bias [E]; dst is the indices of the k largest of
sigmoid(logit) + bias in each row, the largest first, ties to the lowest index, by one warp a row (E at most
1,024). 4: src0 is the logits, src1 the indices [k, rows] and dst, an f32 [k, rows], the sigmoid of each chosen
logit over the sum of the row's chosen, times op_params[2] (a float). A decode step of Inkling 2 Mini ran a
sigmoid, an add, the top k, a get_rows, a sum of rows, a divide and a scale a layer, 7 kernels of about 1 us and
48 layers a step (RTX 5090, 2026-12-12). memdoorllm_route_v1, exported, tells memdoorllm the patch is in. 7: both in
one kernel (memdoorllm_route_v2): src1 the bias, dst an i32 [k, 2*rows], the indices of every row, then the weights
of every row as f32 bits, the weights computed as 4 computes them, in its order (5 and 6 are gate-tail.py's and
conv-add.py's). op_params[3] names the score of a logit in the three: 0 its sigmoid, 1 the square root of its
softplus (DeepSeek V4's router, whose step ran ten kernels a layer where llama.cpp's runs one, topk_moe_cuda:
nsys on two RTX PRO 6000, 2027-01-01); memdoorllm_route_v3 tells memdoorllm the scores are in.
Idempotent; independent of topk-warp.py."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: route"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"route: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_route_v1(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_route_v2(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_route_v3(void) {
    return 1;
}

// A logit's score: its sigmoid (kind 0), the square root of its softplus (1).
static __device__ __forceinline__ float memdoorllm_route_score(const float x, const int kind) {
    if (kind == 1) {
        return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
    }
    return 1.0f / (1.0f + expf(-x));
}

// One warp a row of at most VPL*32 logits: the indices of the k largest of sigmoid(logit) + bias, the largest
// first, ties to the lowest index.
template <int VPL>
static __global__ void memdoorllm_route_topk(const float * x, const float * bias, int * dst, const int ncols, const int k, const int64_t nrows,
                                             float * wdst, const float scale, const int kind) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows) {
        return;
    }
    const float * xr   = x + row * ncols;
    int *         dr   = dst + row * k;
    const int     lane = threadIdx.x;
    int           mine = 0;

    float v[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int i = j * 32 + lane;
        v[j]        = i < ncols ? memdoorllm_route_score(xr[i], kind) + bias[i] : -INFINITY;
    }
    for (int t = 0; t < k; ++t) {
        float bv = v[0];
        int   bi = lane;
#pragma unroll
        for (int j = 1; j < VPL; ++j) {
            if (v[j] > bv) {
                bv = v[j];
                bi = j * 32 + lane;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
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
        if (lane == t) {
            mine = bi;
        }
        if (bi % 32 == lane) {
#pragma unroll
            for (int j = 0; j < VPL; ++j) {
                if (j == bi / 32) {
                    v[j] = -INFINITY;
                }
            }
        }
    }
    if (wdst != nullptr) { // lane t holds the t-th choice (k at most 32); the sum in memdoorllm_route_weights' order
        const float sg  = lane < k ? memdoorllm_route_score(xr[mine], kind) : 0.0f;
        float       sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            sum += __shfl_sync(0xffffffff, sg, j);
        }
        if (lane < k) {
            wdst[row * k + lane] = sg / sum * scale;
        }
    }
}

// One thread a row: the sigmoid of each chosen logit over the sum of the row's chosen, times scale.
static __global__ void memdoorllm_route_weights(const float * x, const int * idx, float * dst, const int ncols, const int k, const float scale, const int64_t nrows, const int kind) {
    const int64_t row = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {
        return;
    }
    const float * xr = x + row * ncols;
    const int *   ir = idx + row * k;
    float         sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        sum += memdoorllm_route_score(xr[ir[j]], kind);
    }
    for (int j = 0; j < k; ++j) {
        dst[row * k + j] = memdoorllm_route_score(xr[ir[j]], kind) / sum * scale;
    }
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''', '''    if (const int route = ggml_get_op_params_i32(dst, 1); route == 3 || route == 4 || route == 7) {
        const ggml_tensor * src1 = dst->src[1];
        GGML_ASSERT(src0->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && src1 != nullptr && ggml_is_contiguous(src1));
        const int     ncols = (int) src0->ne[0];
        const int64_t nrows = ggml_nrows(src0);
        const int     k     = (int) dst->ne[0];
        const int     kind  = ggml_get_op_params_i32(dst, 3);
        if (route == 3 || route == 7) {
            GGML_ASSERT(route == 3 || (dst->type == GGML_TYPE_I32 && dst->ne[1] == 2 * nrows && ggml_is_contiguous(dst) && k <= 32));
            float * wd = route == 7 ? (float *) (dst_d + k * nrows) : nullptr;
            const float sc = route == 7 ? ggml_get_op_params_f32(dst, 2) : 0.0f;
            GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_nelements(src1) >= ncols && ncols <= 1024 && k <= ncols);
            const float * bias = (const float *) src1->data;
            const dim3    block(32, 4, 1);
            const dim3    grid((unsigned) ((nrows + 3) / 4), 1, 1);
            if (ncols <= 128) {
                memdoorllm_route_topk<4><<<grid, block, 0, stream>>>(src0_d, bias, dst_d, ncols, k, nrows, wd, sc, kind);
            } else if (ncols <= 256) {
                memdoorllm_route_topk<8><<<grid, block, 0, stream>>>(src0_d, bias, dst_d, ncols, k, nrows, wd, sc, kind);
            } else if (ncols <= 512) {
                memdoorllm_route_topk<16><<<grid, block, 0, stream>>>(src0_d, bias, dst_d, ncols, k, nrows, wd, sc, kind);
            } else {
                memdoorllm_route_topk<32><<<grid, block, 0, stream>>>(src0_d, bias, dst_d, ncols, k, nrows, wd, sc, kind);
            }
            return;
        }
        GGML_ASSERT(src1->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32 && ggml_nelements(src1) == (int64_t) k * nrows);
        memdoorllm_route_weights<<<(unsigned) ((nrows + 127) / 128), 128, 0, stream>>>(
            src0_d, (const int *) src1->data, (float *) dst->data, ncols, k, ggml_get_op_params_f32(dst, 2), nrows, kind);
        return;
    }
    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''')
p.write_text(s)
print("route: patched", p)
