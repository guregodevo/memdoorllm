#!/usr/bin/env python3
"""gate-tail.py LLAMA_SRC_DIR: ggml-cuda's TOP_K gets the end of Inkling 2's message gates as one kernel,
switched on by the node's op_params[1] == 5. src0 is the gates before their tanh, ne (2D, L, n): for gate i and
token l, D values of -forget then D of admit. src1 is h, ne (D, n, L) or (D, 1, L) for one input shared by the
n gates, src2 the messages, ne (D, n, L); both may be views. dst, an f32 of D*n*L values in the order (D, n, L),
is (tanh(-forget) * h + h) + tanh(admit) * m: a tanh, two multiplies and two adds were five kernels, 24 chains a
decode step of Inkling 2 Mini (RTX 5090, 2026-12-12). Each product and sum is rounded on its own, as the five
kernels round them. memdoorllm_gate_tail_v1, exported, tells memdoorllm the patch is in. Idempotent; independent
of route.py and topk-warp.py."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: gate-tail"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"gate-tail: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_gate_tail_v1(void) {
    return 1;
}

// One thread a value of dst (D, n, L). hs1, hs2, ms1, ms2 are h's and m's strides in floats along n and L;
// hn is 1 for one h shared by the n gates.
static __global__ void memdoorllm_gate_tail_f32(const float * x, const float * h, const float * m, float * dst,
        const int D, const int n, const int L, const int64_t hs1, const int64_t hs2, const int hn,
        const int64_t ms1, const int64_t ms2) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (int64_t) D * n * L) {
        return;
    }
    const int     d  = (int) (t % D);
    const int     i  = (int) ((t / D) % n);
    const int64_t l  = t / ((int64_t) D * n);
    const float * xr = x + (int64_t) 2 * D * (l + (int64_t) L * i);
    const float   hv = h[d + (hn == 1 ? 0 : i * hs1) + l * hs2];
    const float   mv = m[d + i * ms1 + l * ms2];
    dst[t] = __fadd_rn(__fadd_rn(__fmul_rn(tanhf(xr[d]), hv), hv), __fmul_rn(tanhf(xr[D + d]), mv));
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''', '''    if (ggml_get_op_params_i32(dst, 1) == 5) { ''' + MARK + '''
        const ggml_tensor * h = dst->src[1];
        const ggml_tensor * m = dst->src[2];
        GGML_ASSERT(src0->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(h != nullptr && m != nullptr && h->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32);
        const int D = (int) dst->ne[0];
        const int L = (int) src0->ne[1];
        const int n = (int) src0->ne[2];
        GGML_ASSERT(src0->ne[0] == 2 * D && src0->ne[3] == 1 && ggml_nelements(dst) == (int64_t) D * n * L);
        GGML_ASSERT(h->ne[0] == D && (h->ne[1] == n || h->ne[1] == 1) && h->ne[2] == L && h->nb[0] == sizeof(float));
        GGML_ASSERT(m->ne[0] == D && m->ne[1] == n && m->ne[2] == L && m->nb[0] == sizeof(float));
        const int64_t total = (int64_t) D * n * L;
        memdoorllm_gate_tail_f32<<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(
            src0_d, (const float *) h->data, (const float *) m->data, (float *) dst->data, D, n, L,
            (int64_t) (h->nb[1] / sizeof(float)), (int64_t) (h->nb[2] / sizeof(float)), (int) h->ne[1],
            (int64_t) (m->nb[1] / sizeof(float)), (int64_t) (m->nb[2] / sizeof(float)));
        return;
    }
    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''')
p.write_text(s)
print("gate-tail: patched", p)
