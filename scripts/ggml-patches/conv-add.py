#!/usr/bin/env python3
"""conv-add.py LLAMA_SRC_DIR: ggml-cuda's TOP_K gets a prompt's short convolution with what follows it as one
kernel, switched on by the node's op_params[1] == 6. src0 is the input x, ne (C, L), contiguous: L tokens of C
channels, in rows of n tokens (op_params[3]; one conversation a row). src1 is the filter, ne (K, C). src2, or
null, is the K-1 inputs before the first token, ne (C, K-1); with none they are zeros, as before each row's
first token. src3, or null, is added last, ne (C, L). dst, an f32 of ne (C, L), is
(sum_j in[t+j-(K-1)] * w[j] + x[t]) * scale (+ src3), scale an f32 in op_params[2]. Inkling 2 Mini ran a
transpose, ssm_conv, an add, a scale and an add, each a pass over L*C floats, three times a layer visit
(RTX 5090, 2026-12-12). The sum is ssm_conv's, in its order; the add, the scale and the last add are each rounded
on their own, as those kernels round them. src4, or null, is a filter each token adds to w per head, ne (K, H, L)
with C = H*D, its taps newest first (Inkling 2's dynamic convolution): then each tap's filter is w's plus it, and the
sum runs newest first with every product and add rounded on its own, the slices, products and adds the model made of
it (13 passes over L*C floats, 16 layers of Inkling 2 Mini, 2026-12-15). memdoorllm_conv_add_v1, exported, tells
memdoorllm the patch is in; memdoorllm_conv_add_v2 that it takes src4. Idempotent; independent of the other TOP_K
modes."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: conv-add"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"conv-add: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_conv_add_v1(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_conv_add_v2(void) {
    return 1;
}

// One thread a value of dst (C, L). A token's taps before its row's first token come from tail, else are zeros.
template <int K>
static __global__ void memdoorllm_conv_add_f32(const float * __restrict__ x, const float * __restrict__ w,
        const float * __restrict__ tail, const float * __restrict__ plus, const float * __restrict__ dyn,
        float * __restrict__ dst, const int C, const int H, const int64_t L, const int64_t n, const float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) C * L) {
        return;
    }
    const int     c    = (int) (i % C);
    const int64_t l    = i / C;
    const int64_t r    = l % n;
    const int64_t base = l - r;
    const float * wc   = w + (int64_t) c * K;

    float v[K];
#pragma unroll
    for (int j = 0; j < K; j++) {
        const int64_t q = r + j - (K - 1);
        v[j] = q >= 0 ? x[(base + q) * C + c] : (tail ? tail[(r + j) * C + c] : 0.0f);
    }
    float sumf = 0.0f;
    if (dyn) {
        const float * dl = dyn + (l * H + c / (C / H)) * K;
        sumf = __fmul_rn(v[K - 1], __fadd_rn(wc[K - 1], dl[0]));
#pragma unroll
        for (int j = K - 2; j >= 0; j--) {
            sumf = __fadd_rn(sumf, __fmul_rn(v[j], __fadd_rn(wc[j], dl[K - 1 - j])));
        }
    } else {
#pragma unroll
        for (int j = 0; j < K; j++) {
            sumf += v[j] * wc[j];
        }
    }
    float y = __fmul_rn(__fadd_rn(sumf, v[K - 1]), scale);
    if (plus) {
        y = __fadd_rn(plus[i], y);
    }
    dst[i] = y;
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''', '''    if (ggml_get_op_params_i32(dst, 1) == 6) { ''' + MARK + '''
        const ggml_tensor * w    = dst->src[1];
        const ggml_tensor * tail = dst->src[2];
        const ggml_tensor * plus = dst->src[3];
        const ggml_tensor * dyn  = dst->src[4];
        GGML_ASSERT(src0->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(w != nullptr && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w));
        const int     C = (int) src0->ne[0];
        const int64_t L = ggml_nelements(src0) / C;
        const int     K = (int) w->ne[0];
        const int64_t n = ggml_get_op_params_i32(dst, 3);
        GGML_ASSERT(w->ne[1] == C && ggml_nelements(dst) == (int64_t) C * L && n >= 1 && L % n == 0);
        GGML_ASSERT(tail == nullptr || (tail->type == GGML_TYPE_F32 && ggml_is_contiguous(tail) &&
                                        ggml_nelements(tail) == (int64_t) C * (K - 1) && n == L));
        GGML_ASSERT(plus == nullptr || (plus->type == GGML_TYPE_F32 && ggml_is_contiguous(plus) &&
                                        ggml_nelements(plus) == (int64_t) C * L));
        const float    scale  = ggml_get_op_params_f32(dst, 2);
        const unsigned blocks = (unsigned) (((int64_t) C * L + 255) / 256);
        const float *  td     = tail ? (const float *) tail->data : nullptr;
        const float *  pd     = plus ? (const float *) plus->data : nullptr;
        const int      H      = dyn ? (int) dyn->ne[1] : 1;
        GGML_ASSERT(dyn == nullptr || (dyn->type == GGML_TYPE_F32 && ggml_is_contiguous(dyn) && dyn->ne[0] == K &&
                                       C % H == 0 && ggml_nelements(dyn) == (int64_t) K * H * L));
        const float *  yd     = dyn ? (const float *) dyn->data : nullptr;
        switch (K) {
            case 2: memdoorllm_conv_add_f32<2><<<blocks, 256, 0, stream>>>(src0_d, (const float *) w->data, td, pd, yd, (float *) dst->data, C, H, L, n, scale); break;
            case 3: memdoorllm_conv_add_f32<3><<<blocks, 256, 0, stream>>>(src0_d, (const float *) w->data, td, pd, yd, (float *) dst->data, C, H, L, n, scale); break;
            case 4: memdoorllm_conv_add_f32<4><<<blocks, 256, 0, stream>>>(src0_d, (const float *) w->data, td, pd, yd, (float *) dst->data, C, H, L, n, scale); break;
            case 5: memdoorllm_conv_add_f32<5><<<blocks, 256, 0, stream>>>(src0_d, (const float *) w->data, td, pd, yd, (float *) dst->data, C, H, L, n, scale); break;
            case 7: memdoorllm_conv_add_f32<7><<<blocks, 256, 0, stream>>>(src0_d, (const float *) w->data, td, pd, yd, (float *) dst->data, C, H, L, n, scale); break;
            case 9: memdoorllm_conv_add_f32<9><<<blocks, 256, 0, stream>>>(src0_d, (const float *) w->data, td, pd, yd, (float *) dst->data, C, H, L, n, scale); break;
            case 15: memdoorllm_conv_add_f32<15><<<blocks, 256, 0, stream>>>(src0_d, (const float *) w->data, td, pd, yd, (float *) dst->data, C, H, L, n, scale); break;
            default: GGML_ABORT("memdoorllm conv-add: kernel sizes 2, 3, 4, 5, 7, 9, 15");
        }
        return;
    }
    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''')
p.write_text(s)
print("conv-add: patched", p)
