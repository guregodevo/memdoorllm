#!/usr/bin/env python3
"""conv-update.py LLAMA_SRC_DIR: ggml-cuda's SSM_CONV gets an update mode for one decode token a row, switched on
by the node's op_params[0] (JANIS_CONV_UPDATE). src0 is a pool of conv states [C, K-1, slots], src1 the weights
[K, C], src2 the rows' new inputs [>= C + offset, B] (read by their row stride, op_params[1] elements in), src3,
when set, an int32 [B]: the slot of each row (row b's slot is b without it), a negative slot a row to skip; or an
f32 [B]: 1 for a row on, 0 for a row to skip, in slot b. A skipped row's output is 0 and its state stays, as
vLLM's kernels leave a row with no state index (memdoorllm_conv_update_v2 tells memdoorllm the skip is in). Each row's K-1 stored inputs and its
new one are convolved, the result written to dst [C, 1, B] (with a following SiLU fused, as SSM_CONV is), and the
state shifted in place: the oldest input dropped, the new one appended. A decode step of the 27B joined the state
and the input, transposed them, convolved and cut the new state out again: ~5 kernels a layer, ~1.6 ms a step at
20 rows on an RTX 5090, where vLLM's causal_conv1d_update took 0.15 ms (2026-11-30). The products are summed in the
order ssm_conv sums them, oldest first, so the outputs are its bits. memdoorllm_conv_update_v1, exported, tells memdoorllm
the patch is in: an unpatched SSM_CONV asserts on such a node. op_params[0] 0, the default, leaves the op as it
was. A src0 of K inputs a row [C, K, slots], not K-1, is a window (memdoorllm_conv_update_v3): its last K-1 inputs
and the new one are convolved, and it is shifted in place, the new input last; its channels and inputs may lie at any
stride (Inkling's windows [B, C, K], taps innermost, read through a permuted view). src4, when set, an f32 [C, B]
with channels contiguous, is added to each row's result in the same pass (memdoorllm_conv_update_v4): a residual
added after the convolution, plus + result, its bits as an ADD node's, without a kernel of its own. op_params[2], when
not 0, is a head's channels D (memdoorllm_conv_update_v5): each head's results are normalized in the same pass, the
channels below op_params[3] clipped to L2 norm op_params[4] (as ggml_l2_norm with that epsilon, then scaled by it) and
the rest RMS normalized with epsilon op_params[5] (as ggml_rms_norm): a K and V convolution's keys and values, two
kernels fewer a visit. A block is one head of one row then: D == 128, the channels a multiple of it. Idempotent."""
import pathlib, sys

root = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "// memdoorllm: conv-update"


def patch(name, edits):
    p = root / name
    s = p.read_text()
    if MARK in s:
        return
    for old, new in edits:
        if s.count(old) != 1:
            sys.exit(f"conv-update: not found once in {name}: {old[:80]!r}")
        s = s.replace(old, new)
    p.write_text(s)


patch("ssm-conv.cuh", [(
    "void ggml_cuda_op_ssm_conv(",
    MARK + '''
// op_params[0] of an SSM_CONV node in update mode (scripts/ggml-patches/conv-update.py).
#define JANIS_CONV_UPDATE 0x4a435550

void ggml_cuda_op_ssm_conv(''')])

KERNEL = MARK + r'''
// One thread a channel, one block row a decode row: the row's K-1 stored inputs and its new input, convolved in
// ssm_conv's order, then the state shifted in place. Each thread reads and writes only its own channel of its
// own slot.
template <int K>
static __global__ void memdoorllm_conv_update_f32(float * __restrict__ pool, const float * __restrict__ w,
                                             const char * __restrict__ x, const int32_t * __restrict__ slots,
                                             const float * __restrict__ on,
                                             float * __restrict__ y, const int C, const int64_t pool_nb1,
                                             const int64_t pool_nb2, const int64_t w_nb1, const int64_t x_nb1,
                                             const int64_t x_off, const int64_t y_nb2, const bool apply_silu,
                                             const int64_t pool_nb0, const bool window,
                                             const float * __restrict__ plus, const int64_t plus_nb1,
                                             const int norm_d, const int norm_split, const float clip, const float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) {
        return;
    }
    const int64_t s  = slots ? slots[b] : b;
    const float p = plus ? *(const float *) ((const char *) plus + (int64_t) b * plus_nb1 + (int64_t) c * sizeof(float)) : 0.0f;
    if (s < 0 || (on && on[b] == 0.0f)) { // a row to skip: no output, its state as it was
        ((float *) ((char *) y + (int64_t) b * y_nb2))[c] = plus ? p + 0.0f : 0.0f;
        return;
    }
    char *        st = (char *) pool + s * pool_nb2 + (int64_t) c * pool_nb0;
    const int     r  = window ? 1 : 0; // a window holds the row's last K inputs: its oldest is dropped
    const float * wc = (const float *) ((const char *) w + (int64_t) c * w_nb1);

    float v[K];
#pragma unroll
    for (int j = 0; j < K - 1; j++) {
        v[j] = *(const float *) (st + (j + r) * pool_nb1);
    }
    v[K - 1] = ((const float *) (x + (int64_t) b * x_nb1))[x_off + c];

    float sumf = 0.0f;
#pragma unroll
    for (int j = 0; j < K; j++) {
        sumf += v[j] * wc[j];
    }
    float * yr = (float *) ((char *) y + (int64_t) b * y_nb2);
    const float o = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    float val = plus ? p + o : o;
    if (norm_d > 0) { // the block is one head of this row: its sum of squares, then its norm
        __shared__ float part[32];
        float sq = val * val;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sq += __shfl_xor_sync(0xffffffff, sq, m, 32);
        }
        if (threadIdx.x % 32 == 0) {
            part[threadIdx.x / 32] = sq;
        }
        __syncthreads();
        float sum = 0.0f;
        for (int i = 0; i < (int) blockDim.x / 32; i++) {
            sum += part[i];
        }
        val *= c < norm_split ? rsqrtf(fmaxf(sum, clip * clip)) * clip : rsqrtf(sum / norm_d + eps);
    }
    yr[c]      = val;

#pragma unroll
    for (int j = 0; j < K - 1; j++) {
        *(float *) (st + j * pool_nb1) = v[j + 1 - r];
    }
    if (window) {
        *(float *) (st + (K - 1) * pool_nb1) = v[K - 1];
    }
}

static void memdoorllm_conv_update(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * silu_dst) {
    const ggml_tensor * pool  = dst->src[0];
    const ggml_tensor * w     = dst->src[1];
    const ggml_tensor * x     = dst->src[2];
    const ggml_tensor * slots = dst->src[3];
    const ggml_tensor * plus  = dst->src[4];
    const ggml_tensor * out   = silu_dst ? silu_dst : dst;
    const int   norm_d     = ggml_get_op_params_i32(dst, 2);
    const int   norm_split = ggml_get_op_params_i32(dst, 3);
    const float clip       = ggml_get_op_params_f32(dst, 4);
    const float eps        = ggml_get_op_params_f32(dst, 5);

    const int     K     = (int) w->ne[0];
    const int     C     = (int) w->ne[1];
    const int64_t B     = out->ne[2];
    const int64_t x_off = ggml_get_op_params_i32(dst, 1);

    GGML_ASSERT(pool->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32 && out->ne[0] == C && out->ne[1] == 1);
    const bool window = pool->ne[1] == K; // a window of K inputs, its taps by pool->nb[1], channels by pool->nb[0]
    GGML_ASSERT(pool->ne[0] == C && (pool->ne[1] == K - 1 || window));
    GGML_ASSERT(w->nb[0] == sizeof(float) && x->nb[0] == sizeof(float) && x->ne[0] >= x_off + C && x->ne[1] == B);
    GGML_ASSERT(plus == nullptr || (plus->type == GGML_TYPE_F32 && plus->ne[0] == C && plus->nb[0] == sizeof(float) && plus->ne[1] == B));
    const float * pl     = plus ? (const float *) plus->data : nullptr;
    const int64_t pl_nb1 = plus ? (int64_t) plus->nb[1] : 0;
    const bool by_mask = slots != nullptr && slots->type == GGML_TYPE_F32;
    GGML_ASSERT(slots == nullptr || ((slots->type == GGML_TYPE_I32 || by_mask) && ggml_nelements(slots) == B));
    GGML_ASSERT((slots != nullptr && !by_mask) || pool->ne[2] >= B);

    const int    threads = 128;
    GGML_ASSERT(norm_d == 0 || (norm_d == threads && C % threads == 0));
    const dim3   blocks((C + threads - 1) / threads, (unsigned) B, 1);
    cudaStream_t stream  = ctx.stream();
    float *      pd      = (float *) pool->data;
    const float * wd     = (const float *) w->data;
    const char *  xd     = (const char *) x->data;
    const int32_t * sd   = slots && !by_mask ? (const int32_t *) slots->data : nullptr;
    const float *   od   = by_mask ? (const float *) slots->data : nullptr;
    float *       yd     = (float *) out->data;
    const bool    silu   = silu_dst != nullptr;
    switch (K) {
        case 3:
            memdoorllm_conv_update_f32<3><<<blocks, threads, 0, stream>>>(pd, wd, xd, sd, od, yd, C, pool->nb[1], pool->nb[2],
                                                                     w->nb[1], x->nb[1], x_off, out->nb[2], silu,
                                                                     pool->nb[0], window, pl, pl_nb1, norm_d, norm_split, clip, eps);
            break;
        case 4:
            memdoorllm_conv_update_f32<4><<<blocks, threads, 0, stream>>>(pd, wd, xd, sd, od, yd, C, pool->nb[1], pool->nb[2],
                                                                     w->nb[1], x->nb[1], x_off, out->nb[2], silu,
                                                                     pool->nb[0], window, pl, pl_nb1, norm_d, norm_split, clip, eps);
            break;
        default:
            GGML_ABORT("memdoorllm conv-update: kernel size %d", K);
    }
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_conv_update_v1(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_conv_update_v2(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_conv_update_v3(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_conv_update_v4(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_conv_update_v5(void) {
    return 1;
}

'''

patch("ssm-conv.cu", [
    ("void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {\n",
     KERNEL + "void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {\n"
     "    if (ggml_get_op_params_i32(dst, 0) == JANIS_CONV_UPDATE) {\n"
     "        GGML_ASSERT(bias_add_node == nullptr);\n"
     "        memdoorllm_conv_update(ctx, dst, silu_dst);\n"
     "        return;\n"
     "    }\n"),
])

patch("ggml-cuda.cu", [(
    '''        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0''',
    '''        case GGML_OP_SSM_CONV: {
            if (ggml_get_op_params_i32(op, 0) == JANIS_CONV_UPDATE) { ''' + MARK + '''
                return true;
            }
            // assumes d_inner % threads == 0''')])
print("conv-update: patched", root)
