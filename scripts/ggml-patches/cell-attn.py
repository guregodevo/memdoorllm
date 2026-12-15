#!/usr/bin/env python3
"""cell-attn.py LLAMA_SRC_DIR: ggml-cuda's TOP_K runs a decode step's attention over a store of cells, switched on by
the node's op_params[1] == 10: one query a row, the query heads that share a key head read its cells once (vLLM's
_rel_attention_kernel's grouping), an optional indexed bias, the mask in f32, a sink logit of 0, and fp32 sums.

src0 the queries, f32 ne (D, 1, H, B) contiguous; src1 and src2 the key and value stores, f16 ne (D, cells, G) with
rows of D contiguous; src3 each row's cells, I32 ne (n, B) (a negative cell is read as cell 0, its mask hides it);
src4 the mask, f32 ne (n, B); src5 the bias table, f32 ne (R, H, B), or none; src6 each slot's bin, I32 ne (n), or
none (a bin outside 0..R-1 adds nothing). With src7, src5 is instead a projection, f32 ne (K, R), and a slot's bias
for head h of row b is the dot of its bin's K values with src7's (K-1 per head, f32 ne (K-1, H*B)) then src8's (1 per
head, f32 ne (1, H*B)): Inkling 2's relative logits and its sink, the table never made. op_params[2] is the scale (f32), [3] the splits of the slots. dst is f32
ne (D, 1, H, B). Two kernels: the splits' partial sums, then their merge with the sink. memdoorllm_cell_attn_v1,
exported, tells memdoorllm the patch is in. Idempotent; independent of the other TOP_K modes.

With op_params[4] == 1 (unit), src0 and src7 are the queries and relative queries as their projections gave them:
src0 ne (D, 1, H, B) with heads of D floats together and nb[3] a token's stride, src7 ne (K-1, H, B) with nb[2] a
token's stride. The kernel takes each head's L2 norm as ggml's l2_norm with eps op_params[5] (queries) and [6] (relative
queries) does, the same lanes summing the same floats, and multiplies by src9 (f32, one a row), when set: Inkling 2's
clips and the full layers' query scale, four to six kernels a layer before. memdoorllm_cell_unit_v1 tells it is in."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: cell-attn"
if MARK in s:
    sys.exit(0)
ANCHOR = "void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n"
if s.count(ANCHOR) != 1:
    sys.exit("cell-attn: not found once")

KERNEL = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_cell_attn_v1(void) {
    return 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_cell_unit_v1(void) {
    return 1;
}

#define MEMDOORLLM_CA_WARPS 4
#define MEMDOORLLM_CA_MAXK  32

// grid (S, G, B), MEMDOORLLM_CA_WARPS warps; D == 128. A row's visible slots come first (its cells are listed
// newest first, the slots it does not see last): the block finds where they end and its split takes 1/S of them.
// A warp takes 32 slots a round, a slot a lane: the lane's dot products with the GQ queries of key head g, then
// the round's softmax across the warp, then the values, a lane holding 4 of the 128. The warps' sums are merged
// in shared memory and written as the split's partial: the unnormalized sums, the max and the sum of exponentials.
template <int GQ>
static __global__ void memdoorllm_cell_attn_part(const float * __restrict__ q, const char * __restrict__ kc,
        const char * __restrict__ vc, const int32_t * __restrict__ cells, const float * __restrict__ mask,
        const float * __restrict__ bias, const int32_t * __restrict__ bins, float * __restrict__ part,
        float2 * __restrict__ meta, const int n, const int H, const int R, const float scale,
        const int64_t k1, const int64_t k2, const int64_t v1, const int64_t v2,
        const float * __restrict__ proj, const float * __restrict__ rel, const float * __restrict__ sink, const int K,
        const int64_t rel1, const int64_t sink1, const int64_t qb1, const int64_t lb1, const float qclip,
        const float lclip, const float * __restrict__ tau, const int unit) {
    constexpr int D = 128;
    const int split = blockIdx.x, g = blockIdx.y, b = blockIdx.z, S = gridDim.x;
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int32_t * rc = cells + (int64_t) b*n;
    const float   * rm = mask  + (int64_t) b*n;

    __shared__ float sq[GQ][D];
    __shared__ int   slive[MEMDOORLLM_CA_WARPS];
    __shared__ float sf[GQ][MEMDOORLLM_CA_MAXK];
    for (int i = threadIdx.x; i < GQ*D; i += blockDim.x) {
        sq[i / D][i % D] = unit ? q[(int64_t) b*qb1 + (int64_t) g*GQ*D + i] : q[((int64_t) b*H + g*GQ)*D + i];
    }
    if (proj) {
        for (int i = threadIdx.x; i < GQ*K; i += blockDim.x) {
            const int64_t hb = (int64_t) b*H + g*GQ + i / K;
            const int k = i % K;
            sf[i / K][k] = k >= K - 1 ? sink[hb*sink1] :
                unit ? rel[(int64_t) b*lb1 + (int64_t) (g*GQ + i / K)*(K - 1) + k] : rel[hb*rel1 + k];
        }
    }
    if (unit) {
        // ggml's l2_norm of a row, a warp a head: lane i sums floats i, i + 32, ..., then the warp's sum.
        __syncthreads();
        const float tb = tau ? tau[b] : 1.0f;
        for (int h = warp; h < GQ; h += MEMDOORLLM_CA_WARPS) {
            float t = 0.0f;
            for (int d = lane; d < D; d += WARP_SIZE) {
                t += sq[h][d]*sq[h][d];
            }
            t = warp_reduce_sum(t);
            const float sc = rsqrtf(fmaxf(t, qclip*qclip));
            for (int d = lane; d < D; d += WARP_SIZE) {
                sq[h][d] = tau ? (sc*sq[h][d])*tb : sc*sq[h][d];
            }
            float u = 0.0f;
            for (int k = lane; k < K - 1; k += WARP_SIZE) {
                u += sf[h][k]*sf[h][k];
            }
            u = warp_reduce_sum(u);
            const float sl = rsqrtf(fmaxf(u, lclip*lclip));
            for (int k = lane; k < K - 1; k += WARP_SIZE) {
                sf[h][k] = tau ? (sl*sf[h][k])*tb : sl*sf[h][k];
            }
        }
    }
    int live = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (rm[i] != -INFINITY) {
            live = i + 1;
        }
    }
    live = warp_reduce_max(live);
    if (lane == 0) {
        slive[warp] = live;
    }
    __syncthreads();
    live = 0;
#pragma unroll
    for (int w = 0; w < MEMDOORLLM_CA_WARPS; w++) {
        live = max(live, slive[w]);
    }
    const int per = (live + S - 1) / S;
    const int from = split*per, to = min(live, from + per);

    const float * rb = proj ? proj : bias ? bias + ((int64_t) b*H + g*GQ)*R : nullptr;
    const char  * kg = kc + g*k2;
    const char  * vg = vc + g*v2;

    // A lane's 16 values of each query, for the keys' 8 lanes a slot.
    float qr[GQ][16];
#pragma unroll
    for (int h = 0; h < GQ; h++) {
#pragma unroll
        for (int x = 0; x < 16; x++) {
            qr[h][x] = sq[h][16*(lane % 8) + x];
        }
    }

    float m[GQ], l[GQ];
    float4 acc[GQ];
#pragma unroll
    for (int h = 0; h < GQ; h++) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
        acc[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int base = from + warp*WARP_SIZE; base < to; base += MEMDOORLLM_CA_WARPS*WARP_SIZE) {
        const int i = base + lane;
        float mk = -INFINITY;
        int64_t cell = 0;
        if (i < to) {
            mk = rm[i];
            cell = max(rc[i], 0);
        }
        // The keys of the round's 32 slots, 4 at a time: 8 lanes a slot (vLLM's thread group), each lane
        // 16 of the 128 values, so a group reads its row as 256 contiguous bytes; the group's sums meet
        // in the lane that holds the slot.
        const int grp = lane / 8, sub = lane % 8;
        // A hidden slot's row is cell 0's, read and dropped, so the 8 groups' loads are all in flight.
        uint4 ku[WARP_SIZE/4][2];
#pragma unroll
        for (int r = 0; r < WARP_SIZE/4; r++) {
            const int64_t cr = __shfl_sync(0xffffffff, cell, 4*r + grp);
            const uint4 * kr = (const uint4 *) (kg + cr*k1) + 2*sub;
            ku[r][0] = kr[0];
            ku[r][1] = kr[1];
        }
        float s[GQ];
#pragma unroll
        for (int h = 0; h < GQ; h++) {
            s[h] = -INFINITY;
        }
#pragma unroll
        for (int r = 0; r < WARP_SIZE/4; r++) {
            float d[GQ];
#pragma unroll
            for (int h = 0; h < GQ; h++) {
                d[h] = 0.0f;
            }
#pragma unroll
            for (int x = 0; x < 2; x++) {
                const half2 * hk = (const half2 *) &ku[r][x];
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const float2 f = __half22float2(hk[c]);
#pragma unroll
                    for (int h = 0; h < GQ; h++) {
                        d[h] += qr[h][8*x + 2*c]*f.x + qr[h][8*x + 2*c + 1]*f.y;
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < GQ; h++) {
                d[h] += __shfl_xor_sync(0xffffffff, d[h], 4);
                d[h] += __shfl_xor_sync(0xffffffff, d[h], 2);
                d[h] += __shfl_xor_sync(0xffffffff, d[h], 1);
                const float got = __shfl_sync(0xffffffff, d[h], (lane % 4)*8);
                if (lane / 4 == r) {
                    s[h] = got;
                }
            }
        }
        if (mk != -INFINITY) {
            const int bin = rb ? bins[i] : -1;
#pragma unroll
            for (int h = 0; h < GQ; h++) {
                s[h] = s[h]*scale + mk;
            }
            if (bin >= 0 && bin < R) {
                if (proj) {
                    const float * pr = proj + (int64_t) bin*K;
#pragma unroll 4
                    for (int k = 0; k < K; k++) {
                        const float pk = pr[k];
#pragma unroll
                        for (int h = 0; h < GQ; h++) {
                            s[h] += pk*sf[h][k];
                        }
                    }
                } else {
#pragma unroll
                    for (int h = 0; h < GQ; h++) {
                        s[h] += rb[h*R + bin];
                    }
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < GQ; h++) {
                s[h] = -INFINITY;
            }
        }
        float p[GQ];
#pragma unroll
        for (int h = 0; h < GQ; h++) {
            const float cm = warp_reduce_max(s[h]);
            const float mn = fmaxf(m[h], cm);
            if (mn == -INFINITY) {
                p[h] = 0.0f;
                continue;
            }
            const float a = expf(m[h] - mn);
            p[h] = s[h] == -INFINITY ? 0.0f : expf(s[h] - mn);
            m[h] = mn;
            l[h] = l[h]*a + warp_reduce_sum(p[h]);
            acc[h].x *= a; acc[h].y *= a; acc[h].z *= a; acc[h].w *= a;
        }
        // The values of the round's slots, 8 rows in flight at a time; a hidden slot's p is 0.
        const unsigned seen = __ballot_sync(0xffffffff, mk != -INFINITY);
#pragma unroll
        for (int k0 = 0; k0 < WARP_SIZE; k0 += 8) {
            if (!((seen >> k0) & 0xffu)) {
                continue;
            }
            float2 va[8], vb[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int64_t ck = __shfl_sync(0xffffffff, cell, k0 + j);
                const half2 * vr = (const half2 *) (vg + ck*v1);
                va[j] = __half22float2(vr[2*lane]);
                vb[j] = __half22float2(vr[2*lane + 1]);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
#pragma unroll
                for (int h = 0; h < GQ; h++) {
                    const float pk = __shfl_sync(0xffffffff, p[h], k0 + j);
                    acc[h].x += pk*va[j].x; acc[h].y += pk*va[j].y; acc[h].z += pk*vb[j].x; acc[h].w += pk*vb[j].y;
                }
            }
        }
    }

    __shared__ float4 sacc[MEMDOORLLM_CA_WARPS][GQ][WARP_SIZE];
    __shared__ float  sm[MEMDOORLLM_CA_WARPS][GQ], sl[MEMDOORLLM_CA_WARPS][GQ];
#pragma unroll
    for (int h = 0; h < GQ; h++) {
        sacc[warp][h][lane] = acc[h];
        if (lane == 0) {
            sm[warp][h] = m[h];
            sl[warp][h] = l[h];
        }
    }
    __syncthreads();
    for (int h = warp; h < GQ; h += MEMDOORLLM_CA_WARPS) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < MEMDOORLLM_CA_WARPS; w++) {
            M = fmaxf(M, sm[w][h]);
        }
        float L = 0.0f;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < MEMDOORLLM_CA_WARPS; w++) {
            const float a = sm[w][h] == -INFINITY ? 0.0f : expf(sm[w][h] - M);
            L += sl[w][h]*a;
            const float4 x = sacc[w][h][lane];
            o.x += x.x*a; o.y += x.y*a; o.z += x.z*a; o.w += x.w*a;
        }
        const int64_t row = ((int64_t) b*H + g*GQ + h)*S + split;
        ((float4 *) (part + row*D))[lane] = o;
        if (lane == 0) {
            meta[row] = make_float2(M, L);
        }
    }
}

// grid (H, B), 128 threads: the splits' partials merged with a sink logit of 0.
static __global__ void memdoorllm_cell_attn_merge(const float * __restrict__ part, const float2 * __restrict__ meta,
        float * __restrict__ dst, const int S, const int H) {
    constexpr int D = 128;
    const int64_t row = (int64_t) blockIdx.y*H + blockIdx.x;
    const int d = threadIdx.x;
    float M = 0.0f; // the sink's logit
    for (int s = 0; s < S; s++) {
        M = fmaxf(M, meta[row*S + s].x);
    }
    float L = expf(0.0f - M), o = 0.0f;
    for (int s = 0; s < S; s++) {
        const float2 ml = meta[row*S + s];
        const float a = ml.x == -INFINITY ? 0.0f : expf(ml.x - M);
        L += ml.y*a;
        o += part[(row*S + s)*D + d]*a;
    }
    dst[row*D + d] = o/L;
}

''' + ANCHOR + '''    if (ggml_get_op_params_i32(dst, 1) == 10) { ''' + MARK + '''
        const ggml_tensor * q    = dst->src[0];
        const ggml_tensor * kc   = dst->src[1];
        const ggml_tensor * vc   = dst->src[2];
        const ggml_tensor * rows = dst->src[3];
        const ggml_tensor * mk   = dst->src[4];
        const ggml_tensor * bias = dst->src[5];
        const ggml_tensor * bins = dst->src[6];
        const int D = (int) q->ne[0], H = (int) q->ne[2], B = (int) q->ne[3];
        const int G = (int) kc->ne[2], n = (int) rows->ne[0];
        const bool unit = ggml_get_op_params_i32(dst, 4) == 1;
        GGML_ASSERT(D == 128 && q->type == GGML_TYPE_F32 && q->ne[1] == 1 &&
            (unit ? q->nb[0] == 4 && q->nb[2] == (size_t) D*4 && q->nb[3] % 4 == 0 : ggml_is_contiguous(q)));
        GGML_ASSERT(kc->type == GGML_TYPE_F16 && vc->type == GGML_TYPE_F16 && kc->nb[0] == 2 && vc->nb[0] == 2);
        GGML_ASSERT(rows->type == GGML_TYPE_I32 && mk->type == GGML_TYPE_F32 && rows->ne[1] == B && mk->ne[0] == n && mk->ne[1] == B);
        GGML_ASSERT(H % G == 0 && ggml_is_contiguous(rows) && ggml_is_contiguous(mk));
        const ggml_tensor * rel  = dst->src[7];
        const ggml_tensor * sk   = dst->src[8];
        const bool byproj = rel != nullptr;
        const int R = !bias ? 0 : byproj ? (int) bias->ne[1] : (int) bias->ne[0];
        const int K = byproj ? (int) bias->ne[0] : 0;
        GGML_ASSERT(!bias || (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && bins && bins->ne[0] == n));
        GGML_ASSERT(byproj || !bias || (bias->ne[1] == H && bias->ne[2] == B));
        GGML_ASSERT(!byproj || (sk && K <= MEMDOORLLM_CA_MAXK && rel->type == GGML_TYPE_F32 && sk->type == GGML_TYPE_F32 &&
            rel->ne[0] == K - 1 && sk->ne[1] == (int64_t) H*B && rel->nb[0] == 4 && sk->nb[0] == 4 &&
            (unit ? rel->ne[1] == H && rel->ne[2] == B && rel->nb[1] == (size_t) (K - 1)*4 && rel->nb[2] % 4 == 0
                  : rel->ne[1] == (int64_t) H*B)));
        GGML_ASSERT(!unit || byproj);
        const ggml_tensor * tau = dst->src[9];
        GGML_ASSERT(!tau || (unit && tau->type == GGML_TYPE_F32 && ggml_is_contiguous(tau) && ggml_nelements(tau) == B));
        const int64_t qb1 = unit ? (int64_t) (q->nb[3] / 4) : 0;
        const int64_t lb1 = unit ? (int64_t) (rel->nb[2] / 4) : 0;
        const float qclip = unit ? ggml_get_op_params_f32(dst, 5) : 0.0f;
        const float lclip = unit ? ggml_get_op_params_f32(dst, 6) : 0.0f;
        const float * tp = tau ? (const float *) tau->data : nullptr;
        const float scale = ggml_get_op_params_f32(dst, 2);
        const int S = max(1, ggml_get_op_params_i32(dst, 3));
        cudaStream_t stream = ctx.stream();
        ggml_cuda_pool_alloc<float>  part(ctx.pool(), (size_t) B*H*S*D);
        ggml_cuda_pool_alloc<float2> meta(ctx.pool(), (size_t) B*H*S);
        const dim3 grid(S, G, B);
        const float   * bp = bias && !byproj ? (const float *) bias->data : nullptr;
        const float   * pp = byproj ? (const float *) bias->data : nullptr;
        const float   * lp = byproj ? (const float *) rel->data : nullptr;
        const float   * sp = byproj ? (const float *) sk->data : nullptr;
        const int64_t   l1 = byproj ? rel->nb[1]/4 : 0, s1 = byproj ? sk->nb[1]/4 : 0;
        const int32_t * ip = bias ? (const int32_t *) bins->data : nullptr;
#define MEMDOORLLM_CA_LAUNCH(GQ) memdoorllm_cell_attn_part<GQ><<<grid, MEMDOORLLM_CA_WARPS*WARP_SIZE, 0, stream>>>( \\
            (const float *) q->data, (const char *) kc->data, (const char *) vc->data, (const int32_t *) rows->data, \\
            (const float *) mk->data, bp, ip, part.get(), meta.get(), n, H, R, scale, kc->nb[1], kc->nb[2], vc->nb[1], vc->nb[2], \\
            pp, lp, sp, K, l1, s1, qb1, lb1, qclip, lclip, tp, unit ? 1 : 0)
        switch (H / G) {
            case 1: MEMDOORLLM_CA_LAUNCH(1); break;
            case 2: MEMDOORLLM_CA_LAUNCH(2); break;
            case 3: MEMDOORLLM_CA_LAUNCH(3); break;
            case 4: MEMDOORLLM_CA_LAUNCH(4); break;
            case 8: MEMDOORLLM_CA_LAUNCH(8); break;
            default: GGML_ABORT("cell-attn: %d query heads a key head", H / G);
        }
#undef MEMDOORLLM_CA_LAUNCH
        memdoorllm_cell_attn_merge<<<dim3(H, B), D, 0, stream>>>(part.get(), meta.get(), (float *) dst->data, S, H);
        return;
    }
'''
s = s.replace(ANCHOR, KERNEL)
p.write_text(s)
print("cell-attn: patched", p)
