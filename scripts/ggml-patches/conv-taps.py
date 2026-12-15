#!/usr/bin/env python3
"""conv-taps.py LLAMA_SRC_DIR: ggml-cuda's TOP_K gets Inkling 2's dynamic convolution of a decode step as one kernel,
switched on by the node's op_params[1] == 12. src1 is the windows, f32 ne (K, C, B), contiguous: B rows of C channels,
each a window of its last K inputs, oldest first. src2 is the taps each row chose, f32, B*H*K contiguous: row j, head
h, its K taps newest first. src3 is the static taps, f32 ne (K, D, H) with C = H*D, contiguous, in the window's order.
dst, f32 ne (C, B), is scale * sum_k win[k] * (w[k] + dyn[K-1-k]), scale an f32 in op_params[2], summed from k = 0 in
order, every add and product rounded on its own: the bits of the get_rows, add, mul, row sum and scale it replaces
(16 a decode step of Inkling 2 Mini, nine kernels each: 144 launches, 0.25 ms of a 9.9 ms step at 8 rows, RTX 5090,
2026-12-15). K is at most 8 (ggml's short row sum, one thread a row, in order). memdoorllm_conv_taps_v1, exported,
tells memdoorllm the patch is in. Idempotent; independent of the other TOP_K modes. zz-pdl.py, which sorts after it,
gives its kernel the PDL sync and launch."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: conv-taps"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"conv-taps: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_conv_taps_v1(void) {
    return 1;
}

// One thread a channel of a row. The intrinsics keep each product and add rounded on its own (no contraction to an
// FMA), as the kernels this replaces round them.
template <int K>
static __global__ void memdoorllm_conv_taps_f32(const float * win, const float * dyn, const float * w, float * dst,
        const int C, const int D, const int H, const int B, const float scale) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) B*C) {
        return;
    }
    const int c = (int) (i % C);
    const int64_t j = i / C;
    const int h = c / D;
    const float * x = win + i*K;
    const float * t = w + (int64_t) c*K;
    const float * d = dyn + (j*H + h)*K;
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float p = __fmul_rn(x[k], __fadd_rn(t[k], d[K - 1 - k]));
        sum = k == 0 ? p : __fadd_rn(sum, p);
    }
    dst[i] = __fadd_rn(__fmul_rn(scale, sum), 0.0f);
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''', '''    if (ggml_get_op_params_i32(dst, 1) == 12) { ''' + MARK + '''
        const ggml_tensor * win = dst->src[1];
        const ggml_tensor * dyn = dst->src[2];
        const ggml_tensor * w   = dst->src[3];
        GGML_ASSERT(win && dyn && w && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(win->type == GGML_TYPE_F32 && dyn->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(win) && ggml_is_contiguous(dyn) && ggml_is_contiguous(w) && ggml_is_contiguous(dst));
        const int K = (int) win->ne[0];
        const int C = (int) win->ne[1];
        const int B = (int) win->ne[2];
        const int D = (int) w->ne[1];
        const int H = (int) w->ne[2];
        GGML_ASSERT(K >= 1 && K <= 8 && w->ne[0] == K && D*H == C);
        GGML_ASSERT(ggml_nelements(dyn) == (int64_t) B*H*K && ggml_nelements(dst) == (int64_t) B*C);
        const float scale = ggml_get_op_params_f32(dst, 2);
        const int64_t n = (int64_t) B*C;
        const int blocks = (int) ((n + 255) / 256);
        const float * wd = (const float *) win->data;
        const float * dd = (const float *) dyn->data;
        const float * td = (const float *) w->data;
        float * od = (float *) dst->data;
        switch (K) {
            case 1: memdoorllm_conv_taps_f32<1><<<blocks, 256, 0, ctx.stream()>>>(wd, dd, td, od, C, D, H, B, scale); break;
            case 2: memdoorllm_conv_taps_f32<2><<<blocks, 256, 0, ctx.stream()>>>(wd, dd, td, od, C, D, H, B, scale); break;
            case 3: memdoorllm_conv_taps_f32<3><<<blocks, 256, 0, ctx.stream()>>>(wd, dd, td, od, C, D, H, B, scale); break;
            case 4: memdoorllm_conv_taps_f32<4><<<blocks, 256, 0, ctx.stream()>>>(wd, dd, td, od, C, D, H, B, scale); break;
            case 5: memdoorllm_conv_taps_f32<5><<<blocks, 256, 0, ctx.stream()>>>(wd, dd, td, od, C, D, H, B, scale); break;
            case 6: memdoorllm_conv_taps_f32<6><<<blocks, 256, 0, ctx.stream()>>>(wd, dd, td, od, C, D, H, B, scale); break;
            case 7: memdoorllm_conv_taps_f32<7><<<blocks, 256, 0, ctx.stream()>>>(wd, dd, td, od, C, D, H, B, scale); break;
            default: memdoorllm_conv_taps_f32<8><<<blocks, 256, 0, ctx.stream()>>>(wd, dd, td, od, C, D, H, B, scale); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''')
p.write_text(s)
print("conv-taps: patched", p)
