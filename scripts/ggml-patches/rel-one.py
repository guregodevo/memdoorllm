#!/usr/bin/env python3
"""rel-one.py LLAMA_SRC_DIR: a prompt read's biased attention in one kernel a layer, vLLM's
_rel_attention_kernel (vllm/models/inkling2/nvidia/ops/attention_sm90.py) in CUDA.

A GGML_OP_FLASH_ATTN_EXT node whose op_params[10] is MEMDOORLLM_REL_ONE carries, in op_params[11..14],
the position of its first query, the position of its first key, the window (0: none) and the extent, and
in src[6] the bias, ne (extent+1, H, queries) f32: query t's distance to key j is
d = qpos + t - (base + j), its bias is bias[min(d, extent), head, t], and it sees the key when
0 <= d (and d < window). No mask, no index: the distance is arithmetic, as in vLLM. The rows of a block
are (token, query head) pairs of one key head, so the query heads of a key head read its keys once;
S = Q K^T and O = P V on tensor cores (mma m16n8k16, f16 in, f32 out), the keys and values double
buffered (cp.async), the bias of a step loaded before its products, the softmax online, with a sink logit
of 0 when src[4] is set (the sinks memdoorllm passes are zeros). Q f32 ne (128, queries, H) and K f16
ne (128, keys, G) with any row strides; V f16 ne (128, keys, G) a view of the cache that keeps the keys
innermost (nb[1] = 2), read as it is; the result ne (128, H, queries) contiguous. The keys and values
start 16-byte aligned: the views begin at the cache's first slot, the window's start is in the kernel.

NVIDIA Ampere and later (mma.sync, cp.async). memdoorllm_rel_one_v1, exported, is 1 when the patch is in
and every device can run it. Idempotent."""
import pathlib, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "memdoorllm_rel_one"

KERNEL = r'''
// memdoorllm_rel_one: a prompt read's biased attention in one kernel a layer (scripts/ggml-patches/rel-one.py).
#define MEMDOORLLM_REL_ONE 0x72656c31
#define MDR_D     128
#define MDR_BN    64
#define MDR_WARPS 6
#define MDR_ROWS  (MDR_WARPS * 16)
#define MDR_PAD   8

struct memdoorllm_rel_args {
    const float * q; int64_t qT, qH;
    const half  * k; int64_t kS, kG;
    const half  * v; int64_t vD, vG; // keys innermost: v[g*vG + d*vD + key]
    const float * bias; int64_t bT, bH;
    float * out;
    int ql, H, G, nkeys, qpos, base, window, extent, sink;
    float scale;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
static __device__ __forceinline__ void mdr_mma(float c[4], const unsigned a[4], const unsigned b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

static __device__ __forceinline__ unsigned mdr_pack(float x, float y) {
    half2 h = __floats2half2_rn(x, y);
    return *(unsigned *) &h;
}
#endif

static __global__ void __launch_bounds__(MDR_WARPS * 32) memdoorllm_rel_attn(const memdoorllm_rel_args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    extern __shared__ __align__(16) half mdr_smem[];
    typedef half Tile[MDR_BN][MDR_D + MDR_PAD];
    Tile * Kst = (Tile *) mdr_smem;
    typedef half TileT[MDR_D][MDR_BN + MDR_PAD];
    TileT * Vst = (TileT *) ((Tile *) mdr_smem + 2);
    const int per = a.H / a.G;
    const int g = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int gr = lane >> 2, c = lane & 3;
    const int R0 = (gridDim.x - 1 - blockIdx.x) * MDR_ROWS; // the longest rows first: the causal tail is short
    int tr[2], hr[2]; bool ok[2];
    for (int i = 0; i < 2; ++i) {
        const int R = R0 + warp * 16 + gr + i * 8;
        tr[i] = R / per; hr[i] = g * per + R % per; ok[i] = tr[i] < a.ql;
    }
    unsigned qa[8][4];
    for (int ks = 0; ks < 8; ++ks) {
        for (int i = 0; i < 4; ++i) {
            const int row = i & 1, col = ks * 16 + 2 * c + (i >> 1) * 8;
            float x = 0.f, y = 0.f;
            if (ok[row]) {
                const float * p = a.q + (int64_t) tr[row] * a.qT + (int64_t) hr[row] * a.qH + col;
                x = p[0]; y = p[1];
            }
            qa[ks][i] = mdr_pack(x, y);
        }
    }
    float o[16][4];
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const float L2E = 1.4426950408889634f;

    const int tmin = R0 / per, tmax = min(a.ql - 1, (R0 + MDR_ROWS - 1) / per);
    int jlo = 0;
    if (a.window > 0) jlo = max(0, a.qpos + tmin - a.base - (a.window - 1));
    const int jhi = min(a.nkeys - 1, a.qpos + tmax - a.base);
    const int nlo = jlo / MDR_BN * MDR_BN;
    auto load = [&](int n0, int st) {
        for (int ch = threadIdx.x; ch < MDR_BN * MDR_D / 8; ch += MDR_WARPS * 32) {
            const int key = ch / (MDR_D / 8), d8 = ch % (MDR_D / 8) * 8;
            const bool in = n0 + key < a.nkeys;
            const half * gk = a.k + (int64_t) g * a.kG + (in ? n0 + key : 0) * a.kS + d8;
            const unsigned sk = (unsigned) __cvta_generic_to_shared(&Kst[st][key][d8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sk), "l"(gk), "r"(in ? 16 : 0));
            // the values: dimension d's 8 keys from key8, kept keys innermost as the cache holds them
            const int d = ch / (MDR_BN / 8), key8 = ch % (MDR_BN / 8) * 8;
            const int left = a.nkeys - (n0 + key8);
            const half * gv = a.v + (int64_t) g * a.vG + (int64_t) d * a.vD + (left > 0 ? n0 + key8 : 0);
            const unsigned sv = (unsigned) __cvta_generic_to_shared(&Vst[st][d][key8]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sv), "l"(gv), "r"(left >= 8 ? 16 : left > 0 ? 2 * left : 0));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    int st = 0;
    if (nlo <= jhi) load(nlo, 0);
    for (int n0 = nlo; n0 <= jhi; n0 += MDR_BN, st ^= 1) {
        if (n0 + MDR_BN <= jhi) {
            load(n0 + MDR_BN, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        half (*Ks)[MDR_D + MDR_PAD] = Kst[st];
        half (*Vs)[MDR_BN + MDR_PAD] = Vst[st];
        // the bias of this step's keys, loaded before the products so the loads overlap them
        float bb[8][4];
        for (int nt = 0; nt < 8; ++nt) {
            for (int e = 0; e < 4; ++e) {
                const int row = e >> 1, j = n0 + nt * 8 + 2 * c + (e & 1);
                const int d = a.qpos + tr[row] - (a.base + j);
                bb[nt][e] = (!ok[row] || j >= a.nkeys || d < 0 || (a.window > 0 && d >= a.window)) ? -INFINITY
                    : __ldg(a.bias + (int64_t) tr[row] * a.bT + (int64_t) hr[row] * a.bH + min(d, a.extent));
            }
        }
        __syncthreads();
        float s[8][4];
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            for (int ks = 0; ks < 8; ++ks) {
                unsigned b[2];
                b[0] = *(const unsigned *) &Ks[nt * 8 + gr][ks * 16 + 2 * c];
                b[1] = *(const unsigned *) &Ks[nt * 8 + gr][ks * 16 + 2 * c + 8];
                mdr_mma(s[nt], qa[ks], b);
            }
        }
        float bm[2] = {-INFINITY, -INFINITY};
        for (int nt = 0; nt < 8; ++nt) {
            for (int e = 0; e < 4; ++e) {
                s[nt][e] = (s[nt][e] * a.scale + bb[nt][e]) * L2E;
                bm[e >> 1] = fmaxf(bm[e >> 1], s[nt][e]);
            }
        }
        float alpha[2];
        for (int row = 0; row < 2; ++row) {
            bm[row] = fmaxf(bm[row], __shfl_xor_sync(0xffffffff, bm[row], 1));
            bm[row] = fmaxf(bm[row], __shfl_xor_sync(0xffffffff, bm[row], 2));
            const float mn = fmaxf(m[row], bm[row]);
            const float ms = mn == -INFINITY ? 0.f : mn;
            alpha[row] = exp2f(m[row] - ms);
            m[row] = mn;
            l[row] *= alpha[row];
            bm[row] = ms;
        }
        unsigned pa[4][4];
        for (int nt = 0; nt < 8; ++nt) {
            const float p0 = exp2f(s[nt][0] - bm[0]), p1 = exp2f(s[nt][1] - bm[0]);
            const float p2 = exp2f(s[nt][2] - bm[1]), p3 = exp2f(s[nt][3] - bm[1]);
            l[0] += p0 + p1; l[1] += p2 + p3;
            pa[nt >> 1][(nt & 1) * 2 + 0] = mdr_pack(p0, p1);
            pa[nt >> 1][(nt & 1) * 2 + 1] = mdr_pack(p2, p3);
        }
        for (int dt = 0; dt < 16; ++dt) {
            o[dt][0] *= alpha[0]; o[dt][1] *= alpha[0]; o[dt][2] *= alpha[1]; o[dt][3] *= alpha[1];
            for (int ks = 0; ks < 4; ++ks) {
                unsigned b[2];
                b[0] = *(const unsigned *) &Vs[dt * 8 + gr][ks * 16 + 2 * c];
                b[1] = *(const unsigned *) &Vs[dt * 8 + gr][ks * 16 + 2 * c + 8];
                mdr_mma(o[dt], pa[ks], b);
            }
        }
        __syncthreads();
    }
    for (int row = 0; row < 2; ++row) {
        l[row] += __shfl_xor_sync(0xffffffff, l[row], 1);
        l[row] += __shfl_xor_sync(0xffffffff, l[row], 2);
        if (a.sink) {
            l[row] += exp2f(0.f - (m[row] == -INFINITY ? 0.f : m[row])); // a sink logit of 0
        }
    }
    for (int dt = 0; dt < 16; ++dt) {
        for (int e = 0; e < 4; ++e) {
            const int row = e >> 1;
            if (!ok[row]) continue;
            const int d = dt * 8 + 2 * c + (e & 1);
            a.out[((int64_t) tr[row] * a.H + hr[row]) * MDR_D + d] = l[row] > 0.f ? o[dt][e] / l[row] : 0.f;
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif
}

static bool memdoorllm_rel_one_node(const ggml_tensor * dst) {
    return ggml_get_op_params_i32(dst, 10) == MEMDOORLLM_REL_ONE;
}

static bool memdoorllm_rel_one_supported(int device, const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * B = dst->src[6];
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE &&
        Q->type == GGML_TYPE_F32 && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && B && B->type == GGML_TYPE_F32 &&
        Q->ne[0] == MDR_D && K->ne[0] == MDR_D && V->ne[0] == MDR_D && Q->ne[3] == 1 && K->ne[3] == 1 &&
        Q->ne[2] % K->ne[2] == 0 && K->nb[0] == sizeof(half) && V->nb[1] == sizeof(half) && Q->nb[0] == sizeof(float) &&
        K->nb[1] % 16 == 0 && V->nb[0] % 16 == 0 && K->nb[2] % 16 == 0 && V->nb[2] % 16 == 0 &&
        B->nb[0] == sizeof(float) && ggml_is_contiguous(dst) && dst->src[3] == nullptr;
}

static void memdoorllm_rel_one(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * B = dst->src[6];
    GGML_ASSERT(memdoorllm_rel_one_supported(ctx.device, dst));
    GGML_ASSERT((uintptr_t) K->data % 16 == 0 && (uintptr_t) V->data % 16 == 0); // cp.async takes 16 bytes
    memdoorllm_rel_args a;
    a.q = (const float *) Q->data; a.qT = Q->nb[1] / sizeof(float); a.qH = Q->nb[2] / sizeof(float);
    a.k = (const half *) K->data;  a.kS = K->nb[1] / sizeof(half);  a.kG = K->nb[2] / sizeof(half);
    a.v = (const half *) V->data;  a.vD = V->nb[0] / sizeof(half);  a.vG = V->nb[2] / sizeof(half);
    a.bias = (const float *) B->data; a.bH = B->nb[1] / sizeof(float); a.bT = B->nb[2] / sizeof(float);
    a.out = (float *) dst->data;
    a.ql = Q->ne[1]; a.H = Q->ne[2]; a.G = K->ne[2]; a.nkeys = K->ne[1];
    a.qpos = ggml_get_op_params_i32(dst, 11); a.base = ggml_get_op_params_i32(dst, 12);
    a.window = ggml_get_op_params_i32(dst, 13); a.extent = ggml_get_op_params_i32(dst, 14);
    a.sink = dst->src[4] != nullptr;
    memcpy(&a.scale, (const float *) dst->op_params + 0, sizeof(float));
    const int smem = 2 * (MDR_BN * (MDR_D + MDR_PAD) + MDR_D * (MDR_BN + MDR_PAD)) * sizeof(half); // two stages of keys and values
    static bool attr = false;
    if (!attr) {
        CUDA_CHECK(cudaFuncSetAttribute(memdoorllm_rel_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr = true;
    }
    const dim3 grid((a.ql * (a.H / a.G) + MDR_ROWS - 1) / MDR_ROWS, a.G);
    memdoorllm_rel_attn<<<grid, MDR_WARPS * 32, smem, ctx.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// 1 when the patch is in and every device runs the kernel (NVIDIA, Ampere or later): a node it cannot
// run would go to another backend, which reads no distances.
extern "C" __attribute__((visibility("default"))) int memdoorllm_rel_one_v1(void) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    for (int d = 0; d < info.device_count; ++d) {
        const int cc = info.devices[d].cc;
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
            return 0;
        }
    }
    return info.device_count > 0;
}

'''


def patch(name, edits):
    f = src / name
    s = f.read_text()
    if MARK in s:
        return
    for old, new, count in edits:
        if s.count(old) != count:
            sys.exit(f"rel-one: found {s.count(old)} times, not {count}, in {name}: {old[:90]!r}")
        s = s.replace(old, new)
    f.write_text(s)


patch("fattn.cu", [
    ("void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n    ggml_cuda_set_device(ctx.device);\n",
     KERNEL + "void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n    ggml_cuda_set_device(ctx.device);\n"
     "    if (memdoorllm_rel_one_node(dst)) {\n        memdoorllm_rel_one(ctx, dst);\n        return;\n    }\n", 1),
    ("bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {\n",
     "bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {\n"
     "    if (memdoorllm_rel_one_node(dst)) {\n        return memdoorllm_rel_one_supported(device, dst);\n    }\n", 1),
])
print("rel-one: patched", file=sys.stderr)
