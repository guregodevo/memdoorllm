#!/usr/bin/env python3
"""gate-down.py LLAMA_SRC_DIR: ggml-cuda's TOP_K gets the start of Inkling 2's message gates as one kernel,
switched on by the node's op_params[1] == 11: s = Dh rms(h) + Dm rms(m), the down projection of each gate's input
and message after their norms. A norm scales a row, so each block takes one row of Dh and Dm for every token and
sums the two dot products and the two rows' squares in one pass: two norms, two matrix-vector products and an add
were five kernels, 96 a decode step of Inkling 2 Mini (RTX 5090, 2026-12-15). src1 is h, ne (D, n, L) or (D, 1, L)
for one input shared by the n gates; src2 the messages, ne (D, n, L); both may be views. src3 and src4 are Dh and
Dm, f32, rows of D: row i*R + r is gate i's row r. op_params[2] is the norms' eps. dst is f32 ne (R, L, n). The
products are summed in another order than the matrix-vector kernel's, and the norm is applied after the product.
memdoorllm_gate_down_v1, exported, tells memdoorllm the patch is in. Idempotent; the dispatch goes before
gate-tail.py's, which sorts after it."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: gate-down"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"gate-down: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_gate_down_v1(void) {
    return 1;
}

#define MEMDOORLLM_GD_WARPS 8

// grid (R, n), WARPS*32 threads: block (r, i) is gate i's row r for the L tokens, D split across its threads, four
// floats a thread a pass (D a multiple of 128); the warps' partial sums meet in shared memory. hs1, hs2, ms1, ms2
// are h's and m's strides in floats along n and L; hs1 is 0 for one h shared by the n gates.
template <int LMAX>
static __global__ void memdoorllm_gate_down_f32(const float * h, const float * m, const float * wh, const float * wm,
        float * dst, const int D, const int R, const int L, const int64_t hs1, const int64_t hs2,
        const int64_t ms1, const int64_t ms2, const float eps) {
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int r = blockIdx.x, i = blockIdx.y;
    const float4 * ph = (const float4 *) (wh + ((int64_t) i*R + r)*D);
    const float4 * pm = (const float4 *) (wm + ((int64_t) i*R + r)*D);
    const float * hi = h + i*hs1;
    const float * mi = m + i*ms1;
    float acc[4*LMAX];
#pragma unroll
    for (int k = 0; k < 4*LMAX; ++k) {
        acc[k] = 0.0f;
    }
    for (int d = tid; d < D/4; d += MEMDOORLLM_GD_WARPS*WARP_SIZE) {
        const float4 a = ph[d];
        const float4 b = pm[d];
#pragma unroll
        for (int l = 0; l < LMAX; ++l) {
            if (l < L) {
                const float4 x = ((const float4 *) (hi + l*hs2))[d];
                const float4 y = ((const float4 *) (mi + l*ms2))[d];
                acc[4*l + 0] += a.x*x.x + a.y*x.y + a.z*x.z + a.w*x.w;
                acc[4*l + 1] += b.x*y.x + b.y*y.y + b.z*y.z + b.w*y.w;
                acc[4*l + 2] += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
                acc[4*l + 3] += y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w;
            }
        }
    }
    __shared__ float red[MEMDOORLLM_GD_WARPS][4*LMAX];
#pragma unroll
    for (int k = 0; k < 4*LMAX; ++k) {
        if (k < 4*L) {
            const float v = warp_reduce_sum(acc[k]);
            if (lane == 0) {
                red[warp][k] = v;
            }
        }
    }
    __syncthreads();
    if (tid < L) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < MEMDOORLLM_GD_WARPS; ++w) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[k] += red[w][4*tid + k];
            }
        }
        dst[((int64_t) i*L + tid)*R + r] = v[0]*rsqrtf(v[2]/D + eps) + v[1]*rsqrtf(v[3]/D + eps);
    }
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''', '''    if (ggml_get_op_params_i32(dst, 1) == 11) { ''' + MARK + '''
        const ggml_tensor * h  = dst->src[1];
        const ggml_tensor * m  = dst->src[2];
        const ggml_tensor * wh = dst->src[3];
        const ggml_tensor * wm = dst->src[4];
        GGML_ASSERT(h && m && wh && wm && dst->type == GGML_TYPE_F32);
        GGML_ASSERT(h->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 && wh->type == GGML_TYPE_F32 && wm->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(wh) && ggml_is_contiguous(wm) && ggml_is_contiguous(dst));
        const int D = (int) h->ne[0];
        const int R = (int) dst->ne[0];
        const int L = (int) dst->ne[1];
        const int n = (int) dst->ne[2];
        GGML_ASSERT(D % 128 == 0 && L >= 1 && L <= 16 && wh->ne[0] == D && wm->ne[0] == D);
        GGML_ASSERT(ggml_nelements(wh) == (int64_t) D*R*n && ggml_nelements(wm) == (int64_t) D*R*n);
        GGML_ASSERT(h->nb[0] == sizeof(float) && m->nb[0] == sizeof(float));
        GGML_ASSERT((h->ne[1] == n || h->ne[1] == 1) && h->ne[2] == L && m->ne[0] == D && m->ne[1] == n && m->ne[2] == L);
        const int64_t hs1 = h->ne[1] == 1 ? 0 : (int64_t) (h->nb[1] / sizeof(float));
        const int64_t hs2 = (int64_t) (h->nb[2] / sizeof(float));
        const int64_t ms1 = (int64_t) (m->nb[1] / sizeof(float));
        const int64_t ms2 = (int64_t) (m->nb[2] / sizeof(float));
        GGML_ASSERT(hs1 % 4 == 0 && hs2 % 4 == 0 && ms1 % 4 == 0 && ms2 % 4 == 0);
        GGML_ASSERT((uintptr_t) h->data % 16 == 0 && (uintptr_t) m->data % 16 == 0);
        const float eps = ggml_get_op_params_f32(dst, 2);
        const dim3 grid(R, n);
        const float * hd = (const float *) h->data;
        const float * md = (const float *) m->data;
        const float * whd = (const float *) wh->data;
        const float * wmd = (const float *) wm->data;
        float * dd = (float *) dst->data;
        if (L <= 4) {
            memdoorllm_gate_down_f32<4><<<grid, MEMDOORLLM_GD_WARPS*WARP_SIZE, 0, ctx.stream()>>>(hd, md, whd, wmd, dd, D, R, L, hs1, hs2, ms1, ms2, eps);
        } else if (L <= 8) {
            memdoorllm_gate_down_f32<8><<<grid, MEMDOORLLM_GD_WARPS*WARP_SIZE, 0, ctx.stream()>>>(hd, md, whd, wmd, dd, D, R, L, hs1, hs2, ms1, ms2, eps);
        } else {
            memdoorllm_gate_down_f32<16><<<grid, MEMDOORLLM_GD_WARPS*WARP_SIZE, 0, ctx.stream()>>>(hd, md, whd, wmd, dd, D, R, L, hs1, hs2, ms1, ms2, eps);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);''')
p.write_text(s)
print("gate-down: patched", p)
