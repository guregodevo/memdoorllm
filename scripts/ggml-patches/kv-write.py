#!/usr/bin/env python3
"""kv-write.py LLAMA_SRC_DIR: ggml-cuda's TOP_K writes a decode step's keys and values into a store of cells as one
kernel, switched on by the node's op_params[1] == 9: the keys clipped to an L2 norm (l2_norm then scale, which
ggml-cuda runs as l2_clip_f32), the values RMS-normed (rms_norm_f32), each converted to f16 and written at its row's
cell, as set_rows writes them. Inkling 2 ran the four as four kernels of one warp a layer. src0 is the keys, ne (D, G,
B), f32 with rows of D contiguous; src1 the values, the same; src2 and src3 the key and value stores, f16, ne (D,
cells, G) with rows of D contiguous; src4 the cells, I32, ne (B). op_params[2] is the clip's threshold, [3] its scale,
[4] the RMS norm's epsilon (f32). Each half is computed as the kernel it replaces computes it, for a row of at most 128
values in one warp: the same sums in the same order, the same rounding. memdoorllm_kv_write_v1, exported, tells
memdoorllm the patch is in. Idempotent; independent of the other TOP_K modes."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: kv-write"
if MARK in s:
    sys.exit(0)
ANCHOR = "void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n"
if s.count(ANCHOR) != 1:
    sys.exit("kv-write: not found once")

KERNEL = MARK + r'''
#include "convert.cuh"

extern "C" __attribute__((visibility("default"))) int memdoorllm_kv_write_v1(void) {
    return 1;
}

// grid (G, B, 2), one warp: z 0 the keys (l2_clip_f32's arithmetic), z 1 the values (rms_norm_f32's, its float4 path).
static __global__ void memdoorllm_kv_write_f32(const char * __restrict__ k, const char * __restrict__ v,
        char * __restrict__ kc, char * __restrict__ vc, const int32_t * __restrict__ cells, const int D,
        const int64_t k1, const int64_t k2, const int64_t v1, const int64_t v2,
        const int64_t kc1, const int64_t kc2, const int64_t vc1, const int64_t vc2,
        const float eps_k, const float scale_k, const float bias_k, const float eps_v) {
    const int g   = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t cell = cells[b];
    if (blockIdx.z == 0) {
        const float * xc  = (const float *) (k + g*k1 + b*k2);
        half        * out = (half *) (kc + g*kc2 + cell*kc1);
        float tmp = 0.0f;
        for (int col = tid; col < D; col += WARP_SIZE) {
            const float xi = xc[col];
            tmp += xi * xi;
        }
        tmp = warp_reduce_sum(tmp);
        const float l2 = rsqrtf(fmaxf(tmp, eps_k * eps_k));
        for (int col = tid; col < D; col += WARP_SIZE) {
            const float xi = xc[col];
            const float yi = scale_k*(l2*xi) + bias_k;
            out[col] = ggml_cuda_cast<half>(yi);
        }
    } else {
        const float4 * xc  = (const float4 *) (v + g*v1 + b*v2);
        half         * out = (half *) (vc + g*vc2 + cell*vc1);
        float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float  tmp = 0.0f;
        if (tid < D/4) {
            xs = xc[tid];
            tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
        }
        tmp = warp_reduce_sum(tmp);
        const float scale = rsqrtf(tmp / D + eps_v);
        if (tid < D/4) {
            const float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
            out[4*tid + 0] = ggml_cuda_cast<half>(r.x);
            out[4*tid + 1] = ggml_cuda_cast<half>(r.y);
            out[4*tid + 2] = ggml_cuda_cast<half>(r.z);
            out[4*tid + 3] = ggml_cuda_cast<half>(r.w);
        }
    }
}

''' + ANCHOR + '''    if (ggml_get_op_params_i32(dst, 1) == 9) { ''' + MARK + '''
        const ggml_tensor * k  = dst->src[0];
        const ggml_tensor * v  = dst->src[1];
        const ggml_tensor * kc = dst->src[2];
        const ggml_tensor * vc = dst->src[3];
        const ggml_tensor * ix = dst->src[4];
        const int D = (int) k->ne[0];
        GGML_ASSERT(k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float));
        GGML_ASSERT(kc->type == GGML_TYPE_F16 && vc->type == GGML_TYPE_F16 && ix->type == GGML_TYPE_I32);
        GGML_ASSERT(D <= 4*WARP_SIZE && D % 4 == 0 && v->ne[0] == D && kc->ne[0] == D && vc->ne[0] == D);
        GGML_ASSERT(v->ne[1] == k->ne[1] && v->ne[2] == k->ne[2] && ix->ne[0] == k->ne[2]);
        GGML_ASSERT(((uintptr_t) v->data) % 16 == 0 && v->nb[1] % 16 == 0 && v->nb[2] % 16 == 0);
        const float eps_k   = ggml_get_op_params_f32(dst, 2);
        const float scale_k = ggml_get_op_params_f32(dst, 3);
        const float eps_v   = ggml_get_op_params_f32(dst, 4);
        const dim3 grid((unsigned) k->ne[1], (unsigned) k->ne[2], 2);
        memdoorllm_kv_write_f32<<<grid, WARP_SIZE, 0, ctx.stream()>>>((const char *) k->data, (const char *) v->data,
            (char *) kc->data, (char *) vc->data, (const int32_t *) ix->data, D, k->nb[1], k->nb[2], v->nb[1], v->nb[2],
            kc->nb[1], kc->nb[2], vc->nb[1], vc->nb[2], eps_k, scale_k, 0.0f, eps_v);
        return;
    }
'''
s = s.replace(ANCHOR, KERNEL)
p.write_text(s)
print("kv-write: patched", p)
