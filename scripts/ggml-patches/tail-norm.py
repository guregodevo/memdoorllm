#!/usr/bin/env python3
"""tail-norm.py LLAMA_SRC_DIR: gate-tail.py's kernel with the RMS norm that follows it, times its weight, in the
same kernel. A TOP_K node with op_params[1] == 5 and a src[3] is the gate tail, then each row of D values normed:
src[3] is the norm's weight, ne (D) or ne (D, n), op_params[2] the norm's eps as a float. One block a row (gate,
token), the row's values computed as gate-tail.py computes them, then summed and scaled in rms_norm_f32's vector
path (norm.cu) with its block size and values a thread, the sum of squares in the order nvcc gives that kernel:
the same products, sums and rounding, so the output is the two kernels' to the bit. The norm after the gates was 48 kernels a decode step of Inkling 2 Mini at 12 rows
(RTX 5090, 2026-12-14). memdoorllm_tail_norm_v1, exported, tells memdoorllm the patch is in. Needs
gate-tail.py, which sorts before it. Idempotent."""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: tail-norm"
if MARK in s:
    sys.exit(0)
def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"tail-norm: not found once: {old[:80]!r}")
    s = s.replace(old, new)
KERNEL = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_tail_norm_v1(void) {
    return 1;
}
// One block a row of dst (D, n, L): blockIdx.x the gate i, blockIdx.y the token l. ws is the weight's stride in
// floats along n, 0 for one weight shared by the gates. A thread holds vpt float4 of the row, as rms_norm_f32's
// vector path does for the same D.
template <int block_size, int vpt>
static __global__ void memdoorllm_tail_norm_f32(const float * x, const float * h, const float * m, const float * w,
        float * dst, const int D, const int n, const int L, const int64_t hs1, const int64_t hs2, const int hn,
        const int64_t ms1, const int64_t ms2, const int64_t ws, const float eps) {
    __shared__ float s_sum[32];
    const int     i  = blockIdx.x;
    const int64_t l  = blockIdx.y;
    const int     D4 = D / 4;
    const float * xr = x + (int64_t) 2 * D * (l + (int64_t) L * i);
    const float * hr = h + (hn == 1 ? 0 : i * hs1) + l * hs2;
    const float * mr = m + i * ms1 + l * ms2;
    const float * wr = w + i * ws;
    float *       dr = dst + ((int64_t) l * n + i) * D;
    float4 xs[vpt];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int c = threadIdx.x + k * block_size;
        if (c < D4) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int   d  = 4 * c + j;
                const float hv = hr[d];
                v[j] = __fadd_rn(__fadd_rn(__fmul_rn(tanhf(xr[d]), hv), hv), __fmul_rn(tanhf(xr[D + d]), mr[d]));
            }
            xs[k] = make_float4(v[0], v[1], v[2], v[3]);
            // rms_norm_f32's sum as nvcc compiles it (its SASS, b13070): y*y, then x, z and w by FMA.
            float q = __fmul_rn(xs[k].y, xs[k].y);
            q = __fmaf_rn(xs[k].x, xs[k].x, q);
            q = __fmaf_rn(xs[k].z, xs[k].z, q);
            q = __fmaf_rn(xs[k].w, xs[k].w, q);
            tmp = __fadd_rn(tmp, q);
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(__fadd_rn(tmp / D, eps)); // a product, then the sum, as rms_norm_f32 rounds them
    const float4 * w4 = (const float4 *) wr;
    float4 *       d4 = (float4 *) dr;
#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int c = threadIdx.x + k * block_size;
        if (c < D4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 g = w4[c];
            r.x *= g.x;
            r.y *= g.y;
            r.z *= g.z;
            r.w *= g.w;
            d4[c] = r;
        }
    }
}
'''
edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')
edit('''        const int64_t total = (int64_t) D * n * L;
        memdoorllm_gate_tail_f32<<<''', '''        if (dst->src[3] != nullptr) { ''' + MARK + '''
            const ggml_tensor * w = dst->src[3];
            GGML_ASSERT(w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == D && (w->ne[1] == 1 || w->ne[1] == n));
            GGML_ASSERT(D % 4 == 0 && D / 4 <= 4096 && (uintptr_t) dst->data % 16 == 0 && (uintptr_t) w->data % 16 == 0);
            const float eps = ggml_get_op_params_f32(dst, 2);
            const dim3    grid(n, L, 1);
            const int64_t ws = w->ne[1] == 1 ? 0 : (int64_t) (w->nb[1] / sizeof(float));
            const int     n4 = D / 4;
#define TAIL_NORM(BS, VPT) memdoorllm_tail_norm_f32<BS, VPT><<<grid, BS, 0, stream>>>(src0_d, (const float *) h->data, \\
                (const float *) m->data, (const float *) w->data, (float *) dst->data, D, n, L, \\
                (int64_t) (h->nb[1] / sizeof(float)), (int64_t) (h->nb[2] / sizeof(float)), (int) h->ne[1], \\
                (int64_t) (m->nb[1] / sizeof(float)), (int64_t) (m->nb[2] / sizeof(float)), ws, eps)
            if (n4 <= 32) {
                TAIL_NORM(32, 1);
            } else if (n4 <= 128) {
                TAIL_NORM(128, 1);
            } else if (n4 <= 256) {
                TAIL_NORM(256, 1);
            } else if (n4 <= 512) {
                TAIL_NORM(512, 1);
            } else if (n4 <= 1024) {
                TAIL_NORM(1024, 1);
            } else {
                TAIL_NORM(1024, 4);
            }
#undef TAIL_NORM
            return;
        }
        const int64_t total = (int64_t) D * n * L;
        memdoorllm_gate_tail_f32<<<''')
p.write_text(s)
print("tail-norm: patched", p)
