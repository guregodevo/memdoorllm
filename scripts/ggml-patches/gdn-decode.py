#!/usr/bin/env python3
"""gdn-decode.py LLAMA_SRC_DIR: ggml-cuda's RMS_NORM gets two modes for one decode token a row of a gated delta
net layer, switched by the node's op_params[1]. A decode step of the 27B ran ~22 small kernels a layer around the
scan: 2,230 kernels a step, 1,876 of them under 5 us, 3.8 ms of a 23 ms step at 20 rows on an RTX 5090 (2026-12-02),
where vLLM runs three a layer.

JANIS_GDN_PREP: src0 the conv's output after its SiLU [C, 1, B] (q, k then v), src1 the rows of the fused projection
[>= offsets, B], read by their row stride, with the decay's and the write's inputs at op_params[2] and [3], src2
dt_bias [Hv], src3 -exp(A_log) [Hv]. dst, B*(2*Hv*D + 2*Hv) f32: q then k of each row, RMS-normalized over D
(op_params[0], eps), scaled (op_params[7], a float) and repeated to the Hv value heads; then every row's log decay
softplus(a + dt_bias) * -exp(A_log); then every row's write sigmoid(b). It replaces the cuts, the cast, add,
softplus, mul and sigmoid, the norm, the scale and the repeat. src4, when set, is an f32 [B] of the rows on (1) and
held (0): a held row's log decay and write are 0, which leave its state as the scan read it
(memdoorllm_gdn_decode_v2 tells memdoorllm the patch takes it).

JANIS_GDN_POST: src0 the scan's output [D, Hv, 1, B], src1 the fused projection's rows with the gate z at
op_params[2], src2 the norm's weight [D]. dst [D, Hv, B] = silu(z) * (rms_norm(y) * weight). It replaces the norm,
the cut, the SiLU and the mul.

The sums are block_reduce's over 256 threads, as rms_norm_f32<256>'s, and each product is formed as the ops formed
it, so the values are the ops' bits. memdoorllm_gdn_decode_v1, exported, tells memdoorllm the patch is in. op_params[1] 0,
the default, leaves the op as it was. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/norm.cu"
s = p.read_text()
MARK = "// memdoorllm: gdn-decode"
if MARK in s:
    sys.exit(0)

KERNELS = MARK + r'''
#include "unary.cuh"

#define JANIS_GDN_PREP 0x4a475050
#define JANIS_GDN_POST 0x4a47504f

// A block a head of q then of k, a row: the head's RMS norm, scaled, written to each value head it serves. The first
// block of a row also writes the row's gates.
static __global__ void memdoorllm_gdn_prep_f32(const float * conv, const int64_t conv_row, const char * x, const int64_t x_nb1,
                                          const int64_t off_a, const int64_t off_b, const float * dt_bias,
                                          const float * neg_a, const float * on, float * dst, const int B,
                                          const int Hk, const int Hv, const int D, const float eps,
                                          const float qk_scale) {
    const int head = blockIdx.x; // 0..Hk-1 a head of q, Hk..2Hk-1 a head of k
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;

    const float * xs = conv + row * conv_row + (int64_t) head * D;

    float tmp = 0.0f;
    for (int col = tid; col < D; col += 256) {
        const float xi = xs[col];
        tmp += xi * xi;
    }
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);

    const float mean  = tmp / D;
    const float scale = rsqrtf(mean + eps);
    const float bias  = 0.0f;

    const int rep = Hv / Hk;
    float *   out = dst + (int64_t) row * 2 * Hv * D + (int64_t) head * rep * D;
    for (int col = tid; col < D; col += 256) {
        const float n = scale * xs[col];
        const float v = qk_scale * n + bias;
        for (int r = 0; r < rep; r++) {
            out[(int64_t) r * D + col] = v;
        }
    }

    if (head == 0 && tid < Hv) {
        const float * xr = (const float *) (x + (int64_t) row * x_nb1);
        float *       g  = dst + (int64_t) B * 2 * Hv * D + (int64_t) row * Hv;
        float *       be = g + (int64_t) B * Hv;
        const float   a  = xr[off_a + tid] + dt_bias[tid];
        const float   sp = (a > 20.0f) ? a : logf(1.0f + expf(a));
        const bool    held = on != nullptr && on[row] == 0.0f;
        g[tid]             = held ? 0.0f : sp * neg_a[tid];
        be[tid]            = held ? 0.0f : 1.0f / (1.0f + expf(-xr[off_b + tid]));
    }
}

// A block a value head, a row: silu(z) * (rms_norm(y) * weight).
static __global__ void memdoorllm_gdn_post_f32(const float * y, const int64_t y_head, const int64_t y_row, const char * x,
                                          const int64_t x_nb1, const int64_t off_z, const float * w, float * dst,
                                          const int Hv, const int D, const float eps) {
    const int head = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;

    const float * ys = y + row * y_row + head * y_head;

    float tmp = 0.0f;
    for (int col = tid; col < D; col += 256) {
        const float xi = ys[col];
        tmp += xi * xi;
    }
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, 256>(tmp, s_sum);

    const float mean  = tmp / D;
    const float scale = rsqrtf(mean + eps);

    const float * z   = (const float *) (x + (int64_t) row * x_nb1) + off_z + (int64_t) head * D;
    float *       out = dst + ((int64_t) row * Hv + head) * D;
    for (int col = tid; col < D; col += 256) {
        const float yn = scale * ys[col] * w[col];
        out[col]       = ggml_cuda_op_silu_single(z[col]) * yn;
    }
}

static void memdoorllm_gdn_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int mode) {
    cudaStream_t stream = ctx.stream();
    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    const ggml_tensor * x = dst->src[1];
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    const int64_t B = x->ne[1];
    const dim3    threads(256, 1, 1);
    const size_t  shared = 32 * sizeof(float);
    if (mode == JANIS_GDN_PREP) {
        const ggml_tensor * conv = dst->src[0];
        const ggml_tensor * bias = dst->src[2];
        const ggml_tensor * nega = dst->src[3];
        const int64_t off_a = ggml_get_op_params_i32(dst, 2);
        const int64_t off_b = ggml_get_op_params_i32(dst, 3);
        const int     Hk    = ggml_get_op_params_i32(dst, 4);
        const int     Hv    = ggml_get_op_params_i32(dst, 5);
        const int     D     = ggml_get_op_params_i32(dst, 6);
        float qk_scale;
        memcpy(&qk_scale, (const char *) dst->op_params + 7 * sizeof(int32_t), sizeof(float));
        GGML_ASSERT(conv->type == GGML_TYPE_F32 && conv->nb[0] == sizeof(float) && conv->ne[0] >= 2 * (int64_t) Hk * D);
        GGML_ASSERT(ggml_nelements(conv) == conv->ne[0] * B && ggml_is_contiguous(conv));
        GGML_ASSERT(bias->type == GGML_TYPE_F32 && nega->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(bias) == Hv && ggml_nelements(nega) == Hv && Hv <= 256 && Hv % Hk == 0 && D <= 256);
        GGML_ASSERT(x->ne[0] >= off_a + Hv && x->ne[0] >= off_b + Hv);
        GGML_ASSERT(ggml_nelements(dst) == B * (2 * (int64_t) Hv * D + 2 * Hv) && ggml_is_contiguous(dst));
        const ggml_tensor * on = dst->src[4];
        GGML_ASSERT(on == nullptr || (on->type == GGML_TYPE_F32 && ggml_nelements(on) == B && ggml_is_contiguous(on)));
        const dim3 blocks(2 * Hk, (unsigned) B, 1);
        memdoorllm_gdn_prep_f32<<<blocks, threads, shared, stream>>>((const float *) conv->data, conv->ne[0],
            (const char *) x->data, x->nb[1], off_a, off_b, (const float *) bias->data, (const float *) nega->data,
            on ? (const float *) on->data : nullptr, (float *) dst->data, (int) B, Hk, Hv, D, eps, qk_scale);
        return;
    }
    const ggml_tensor * y = dst->src[0];
    const ggml_tensor * w = dst->src[2];
    const int64_t off_z = ggml_get_op_params_i32(dst, 2);
    const int     Hv    = ggml_get_op_params_i32(dst, 5);
    const int     D     = ggml_get_op_params_i32(dst, 6);
    GGML_ASSERT(y->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && y->nb[0] == sizeof(float) && D <= 256);
    GGML_ASSERT(y->ne[0] == D && y->ne[1] == Hv && ggml_nelements(y) == (int64_t) D * Hv * B && ggml_nelements(w) == D);
    GGML_ASSERT(x->ne[0] >= off_z + (int64_t) Hv * D);
    GGML_ASSERT(ggml_nelements(dst) == (int64_t) D * Hv * B && ggml_is_contiguous(dst));
    const int64_t y_head = y->nb[1] / sizeof(float);
    const int64_t y_row  = (y->ne[2] == B ? y->nb[2] : y->nb[3]) / sizeof(float);
    const dim3    blocks(Hv, (unsigned) B, 1);
    memdoorllm_gdn_post_f32<<<blocks, threads, shared, stream>>>((const float *) y->data, y_head, y_row,
        (const char *) x->data, x->nb[1], off_z, (const float *) w->data, (float *) dst->data, Hv, D, eps);
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_gdn_decode_v1(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_gdn_decode_v2(void) {
    return 1;
}

'''

old = "void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n"
if s.count(old) != 1:
    sys.exit("gdn-decode: ggml_cuda_op_rms_norm not found once in norm.cu")
s = s.replace(old, KERNELS + old +
              "    if (const int mode = ggml_get_op_params_i32(dst, 1); mode == JANIS_GDN_PREP || mode == JANIS_GDN_POST) {\n"
              "        memdoorllm_gdn_decode(ctx, dst, mode);\n"
              "        return;\n"
              "    }\n")
p.write_text(s)
print("gdn-decode: patched", p)
