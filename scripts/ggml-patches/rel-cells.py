#!/usr/bin/env python3
"""rel-cells.py LLAMA_SRC_DIR: a decode step's biased attention over each row's cells in one kernel a layer, a block
a (key head, row), as vLLM's _rel_attention_kernel takes a request and a key head at decode
(vllm/models/inkling2/nvidia/ops/attention_sm90.py). ggml-cuda's vector kernel took a block a query head, so
each key head's keys and values were read once for each of its query heads, the keys split 7 ways and a
combine after: at 12 rows of Inkling 2 Mini, 2,016 blocks and 20 us, then 6 us of combine (RTX 5090,
2026-12-14).

A GGML_OP_FLASH_ATTN_EXT node with kv_rows (src[5]), an indexed bias (src[6], src[7]), an f16 mask, one query a
sequence, f16 keys and values of 128 that are read through kv_rows, and 3 query heads a key head. 8 lanes take a
key: each holds 16 of its dimensions and those of the 3 queries, the score is the sum of the 8 lanes' and each
group of 8 keeps its own running softmax; the 16 groups of the block join at the end with the sinks, as the
vector kernel joins its splits. A block reads to the last column the row's mask leaves visible. The sums are
the vector kernel's, in another order. Each row's keys are split over blocks until the blocks fill the SMs twice; the last block of a row joins
the splits, so no second kernel runs (MEMDOORLLM_GGML_REL_CELLS_SPLIT fixes the split, for tests). MEMDOORLLM_GGML_REL_CELLS=0 leaves the
vector kernel. Idempotent."""
import pathlib, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "memdoorllm_rel_cells"

KERNEL = r'''
// memdoorllm_rel_cells: decode attention over each row's cells, a block a (key head, row) (scripts/ggml-patches/rel-cells.py).
#define MRC_D   128
#define MRC_PER 3
#define MRC_U   4
#define MRC_NG  16
#define MRC_CNT 8192

struct memdoorllm_rc_args {
    const float * q; int64_t qH, qB;
    const half * k; const half * v; int64_t kS, kG, vS, vG;
    const int32_t * rows; const half * mask; int64_t mB;
    const float * bias; const int32_t * bins; const float * sinks;
    float * out; float * part; unsigned * cnt;
    int n, H, nbins;
    float scale;
};

static __device__ __forceinline__ void mrc_h8(float (&f)[8], const uint4 x) {
    const half2 * h = (const half2 *) &x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __half22float2(h[i]);
        f[2*i] = t.x; f[2*i + 1] = t.y;
    }
}

static __global__ void __launch_bounds__(128) memdoorllm_rel_cells(const memdoorllm_rc_args a) {
    ggml_cuda_pdl_lc();
    const int g = blockIdx.x, b = blockIdx.y, S = gridDim.z, sp = blockIdx.z;
    const int tid = threadIdx.x, gl = tid & 7, grp = tid >> 3;
    const int d0 = gl * 16;
    __shared__ int s_kmax;
    __shared__ bool s_last;
    __shared__ float s_o[MRC_NG][MRC_PER][MRC_D];
    __shared__ float s_m[MRC_NG][MRC_PER], s_l[MRC_NG][MRC_PER];
    if (tid == 0) s_kmax = 0;
    ggml_cuda_pdl_sync();
    __syncthreads();
    const half * mk = a.mask + (int64_t) b * a.mB;
    int kmax = 0;
    for (int i = tid; i < a.n; i += 128) {
        if (__half2float(mk[i]) != -INFINITY) kmax = i + 1;
    }
    atomicMax(&s_kmax, kmax);
    float q[MRC_PER][16];
#pragma unroll
    for (int h = 0; h < MRC_PER; ++h) {
        const float4 * qp = (const float4 *) (a.q + (int64_t) b * a.qB + (int64_t) (g * MRC_PER + h) * a.qH + d0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = qp[i];
            q[h][4*i] = t.x * a.scale; q[h][4*i + 1] = t.y * a.scale; q[h][4*i + 2] = t.z * a.scale; q[h][4*i + 3] = t.w * a.scale;
        }
    }
    __syncthreads();
    kmax = s_kmax;
    const int32_t * rows = a.rows + (int64_t) b * a.n;
    const int32_t * bins = a.bins + (int64_t) b * a.n;
    const float * bias = a.bias + ((int64_t) b * a.H + g * MRC_PER) * a.nbins;
    float m[MRC_PER], l[MRC_PER], o[MRC_PER][16];
#pragma unroll
    for (int h = 0; h < MRC_PER; ++h) {
        m[h] = -INFINITY; l[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) o[h][i] = 0.f;
    }
    const uint4 zero = make_uint4(0, 0, 0, 0);
    // the loop runs on a warp's base, the same in its 4 groups: the shuffles below take the whole warp
    const int chunk = (kmax + S - 1) / S, kbeg = sp * chunk, kend = min(kmax, kbeg + chunk);
    for (int kb = kbeg + (tid >> 5) * 4 * MRC_U; kb < kend; kb += MRC_NG * MRC_U) {
        const int k0 = kb + (grp & 3) * MRC_U;
        uint4 kr[MRC_U][2], vr[MRC_U][2];
        float mv[MRC_U];
        int bn[MRC_U];
#pragma unroll
        for (int u = 0; u < MRC_U; ++u) {
            const int key = k0 + u;
            const bool in = key < kend;
            const int64_t row = in ? max(rows[key], 0) : 0;
            mv[u] = in ? __half2float(mk[key]) : -INFINITY;
            bn[u] = in ? bins[key] : -1;
            const uint4 * kp = (const uint4 *) (a.k + row * a.kS + g * a.kG + d0);
            const uint4 * vp = (const uint4 *) (a.v + row * a.vS + g * a.vG + d0);
            kr[u][0] = in ? kp[0] : zero; kr[u][1] = in ? kp[1] : zero;
            vr[u][0] = in ? vp[0] : zero; vr[u][1] = in ? vp[1] : zero;
        }
        float s[MRC_U][MRC_PER];
#pragma unroll
        for (int u = 0; u < MRC_U; ++u) {
            float kf[16];
            mrc_h8(*(float (*)[8]) &kf[0], kr[u][0]);
            mrc_h8(*(float (*)[8]) &kf[8], kr[u][1]);
#pragma unroll
            for (int h = 0; h < MRC_PER; ++h) {
                float acc = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) acc += q[h][i] * kf[i];
                s[u][h] = acc;
            }
        }
#pragma unroll
        for (int u = 0; u < MRC_U; ++u) {
#pragma unroll
            for (int h = 0; h < MRC_PER; ++h) {
                s[u][h] += __shfl_xor_sync(0xffffffff, s[u][h], 1);
                s[u][h] += __shfl_xor_sync(0xffffffff, s[u][h], 2);
                s[u][h] += __shfl_xor_sync(0xffffffff, s[u][h], 4);
                const bool hit = bn[u] >= 0 && bn[u] < a.nbins;
                s[u][h] = mv[u] == -INFINITY ? -INFINITY : s[u][h] + mv[u] + (hit ? __ldg(bias + h * a.nbins + bn[u]) : 0.f);
            }
        }
#pragma unroll
        for (int h = 0; h < MRC_PER; ++h) {
            float mx = m[h];
#pragma unroll
            for (int u = 0; u < MRC_U; ++u) mx = fmaxf(mx, s[u][h]);
            if (mx == -INFINITY) continue;
            const float alpha = m[h] == -INFINITY ? 0.f : expf(m[h] - mx);
            float p[MRC_U];
            float ps = 0.f;
#pragma unroll
            for (int u = 0; u < MRC_U; ++u) {
                p[u] = s[u][h] == -INFINITY ? 0.f : expf(s[u][h] - mx);
                ps += p[u];
            }
            l[h] = l[h] * alpha + ps;
            m[h] = mx;
#pragma unroll
            for (int i = 0; i < 16; ++i) o[h][i] *= alpha;
#pragma unroll
            for (int u = 0; u < MRC_U; ++u) {
                float vf[16];
                mrc_h8(*(float (*)[8]) &vf[0], vr[u][0]);
                mrc_h8(*(float (*)[8]) &vf[8], vr[u][1]);
#pragma unroll
                for (int i = 0; i < 16; ++i) o[h][i] += p[u] * vf[i];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < MRC_PER; ++h) {
#pragma unroll
        for (int i = 0; i < 16; ++i) s_o[grp][h][d0 + i] = o[h][i];
        if (gl == 0) { s_m[grp][h] = m[h]; s_l[grp][h] = l[h]; }
    }
    __syncthreads();
    // this block's keys joined: an unscaled sum, its largest score and its weight
    float * mine = a.part + (((int64_t) b * gridDim.x + g) * S + sp) * (MRC_PER * (MRC_D + 2));
    for (int e = tid; e < MRC_PER * MRC_D; e += 128) {
        const int h = e / MRC_D, d = e % MRC_D;
        float M = -INFINITY;
        for (int gi = 0; gi < MRC_NG; ++gi) M = fmaxf(M, s_m[gi][h]);
        float L = 0.f, O = 0.f;
        if (M != -INFINITY) {
            for (int gi = 0; gi < MRC_NG; ++gi) {
                if (s_m[gi][h] != -INFINITY) {
                    const float w = expf(s_m[gi][h] - M);
                    L += s_l[gi][h] * w;
                    O += s_o[gi][h][d] * w;
                }
            }
        }
        if (S == 1) {
            const float sink = a.sinks ? a.sinks[g * MRC_PER + h] : -INFINITY;
            const float Mt = fmaxf(M, sink);
            float w = 0.f;
            if (Mt != -INFINITY) {
                w = M == -INFINITY ? 0.f : expf(M - Mt);
                L = L * w + (a.sinks ? expf(sink - Mt) : 0.f);
            }
            a.out[((int64_t) b * a.H + g * MRC_PER + h) * MRC_D + d] = L > 0.f ? O * w / L : 0.f;
        } else {
            mine[h * (MRC_D + 2) + d] = O;
            if (d == 0) { mine[h * (MRC_D + 2) + MRC_D] = M; mine[h * (MRC_D + 2) + MRC_D + 1] = L; }
        }
    }
    if (S == 1) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        unsigned * c = a.cnt + (int64_t) b * gridDim.x + g;
        const bool last = atomicAdd(c, 1u) == (unsigned) S - 1;
        if (last) *c = 0;
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const float * all = a.part + ((int64_t) b * gridDim.x + g) * S * (MRC_PER * (MRC_D + 2));
    for (int e = tid; e < MRC_PER * MRC_D; e += 128) {
        const int h = e / MRC_D, d = e % MRC_D;
        const float sink = a.sinks ? a.sinks[g * MRC_PER + h] : -INFINITY;
        float M = sink;
        for (int si = 0; si < S; ++si) M = fmaxf(M, __ldcg(all + si * (MRC_PER * (MRC_D + 2)) + h * (MRC_D + 2) + MRC_D));
        float L = 0.f, O = 0.f;
        if (M != -INFINITY) {
            for (int si = 0; si < S; ++si) {
                const float * ps = all + si * (MRC_PER * (MRC_D + 2)) + h * (MRC_D + 2);
                const float ms = __ldcg(ps + MRC_D);
                if (ms != -INFINITY) {
                    const float w = expf(ms - M);
                    L += __ldcg(ps + MRC_D + 1) * w;
                    O += __ldcg(ps + d) * w;
                }
            }
            if (a.sinks) L += expf(sink - M);
        }
        a.out[((int64_t) b * a.H + g * MRC_PER + h) * MRC_D + d] = L > 0.f ? O / L : 0.f;
    }
}

static bool memdoorllm_rel_cells_take(int device, const ggml_tensor * dst) {
    static const int on = [] {
        const char * e = getenv("MEMDOORLLM_GGML_REL_CELLS");
        return e == nullptr ? 1 : e[0] == '0' ? 0 : e[0] == '2' ? 2 : 1;
    }();
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4];
    const ggml_tensor * rows = dst->src[5], * bias = dst->src[6], * bins = dst->src[7];
    if (!on || !rows || !bias || !bins || !mask || !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return false;
    }
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const int64_t B = Q->ne[3], n = rows->ne[0];
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && max_bias == 0.0f && softcap == 0.0f &&
        Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && mask->type == GGML_TYPE_F16 &&
        bias->type == GGML_TYPE_F32 && bins->type == GGML_TYPE_I32 && rows->type == GGML_TYPE_I32 &&
        (!sinks || sinks->type == GGML_TYPE_F32) &&
        Q->ne[0] == MRC_D && K->ne[0] == MRC_D && V->ne[0] == MRC_D && Q->ne[1] == 1 && Q->ne[2] == MRC_PER * K->ne[2] &&
        V->ne[2] == K->ne[2] && rows->ne[1] == B && mask->ne[0] == n && mask->ne[3] == B && bins->ne[0] == n &&
        bias->ne[1] == Q->ne[2] && ggml_is_contiguous(bias) && ggml_is_contiguous(bins) && ggml_is_contiguous(rows) &&
        mask->nb[0] == sizeof(half) && Q->nb[0] == sizeof(float) && Q->nb[2] % 16 == 0 && Q->nb[3] % 16 == 0 &&
        K->nb[0] == sizeof(half) && V->nb[0] == sizeof(half) &&
        K->nb[1] % 16 == 0 && K->nb[2] % 16 == 0 && V->nb[1] % 16 == 0 && V->nb[2] % 16 == 0 &&
        (uintptr_t) K->data % 16 == 0 && (uintptr_t) V->data % 16 == 0 && (uintptr_t) Q->data % 16 == 0 &&
        ggml_is_contiguous(dst) && dst->ne[0] == MRC_D && dst->ne[1] == Q->ne[2] && K->ne[2] * B <= MRC_CNT;
}

static void memdoorllm_rel_cells_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4];
    const ggml_tensor * rows = dst->src[5], * bias = dst->src[6], * bins = dst->src[7];
    memdoorllm_rc_args a;
    a.q = (const float *) Q->data; a.qH = Q->nb[2] / sizeof(float); a.qB = Q->nb[3] / sizeof(float);
    a.k = (const half *) K->data; a.kS = K->nb[1] / sizeof(half); a.kG = K->nb[2] / sizeof(half);
    a.v = (const half *) V->data; a.vS = V->nb[1] / sizeof(half); a.vG = V->nb[2] / sizeof(half);
    a.rows = (const int32_t *) rows->data; a.mask = (const half *) mask->data; a.mB = mask->nb[3] / sizeof(half);
    a.bias = (const float *) bias->data; a.bins = (const int32_t *) bins->data; a.sinks = sinks ? (const float *) sinks->data : nullptr;
    a.out = (float *) dst->data;
    a.n = rows->ne[0]; a.H = Q->ne[2]; a.nbins = bias->ne[0];
    memcpy(&a.scale, (const float *) dst->op_params + 0, sizeof(float));
    // the key heads times the rows, times the splits of each row's keys, fill the SMs twice
    const int64_t blocks = K->ne[2] * Q->ne[3];
    static const int force = [] { const char * e = getenv("MEMDOORLLM_GGML_REL_CELLS_SPLIT"); return e ? atoi(e) : 0; }();
    const int S = force > 0 ? force : (int) std::max<int64_t>(1, std::min<int64_t>(8, (2 * ggml_cuda_info().devices[ctx.device].nsm + blocks - 1) / blocks));
    static unsigned * cnt[GGML_CUDA_MAX_DEVICES] = {};
    if (!cnt[ctx.device]) {
        CUDA_CHECK(cudaMalloc(&cnt[ctx.device], MRC_CNT * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(cnt[ctx.device], 0, MRC_CNT * sizeof(unsigned)));
    }
    ggml_cuda_pool_alloc<float> part(ctx.pool(), S > 1 ? blocks * S * MRC_PER * (MRC_D + 2) : 1);
    a.part = part.get(); a.cnt = cnt[ctx.device];
    const ggml_cuda_kernel_launch_params params(dim3(K->ne[2], Q->ne[3], S), dim3(128, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(memdoorllm_rel_cells, params, a);
    CUDA_CHECK(cudaGetLastError());
}

'''

f = src / "fattn.cu"
s = f.read_text()
if MARK in s:
    sys.exit(0)
HEAD = "void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n    ggml_cuda_set_device(ctx.device);\n"
if s.count(HEAD) != 1:
    sys.exit("rel-cells: ggml_cuda_flash_attn_ext not found once")
s = s.replace(HEAD, KERNEL + HEAD + "    if (memdoorllm_rel_cells_take(ctx.device, dst)) {\n        memdoorllm_rel_cells_run(ctx, dst);\n        return;\n    }\n")
f.write_text(s)
print("rel-cells: patched", file=sys.stderr)
