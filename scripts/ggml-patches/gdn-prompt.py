#!/usr/bin/env python3
"""gdn-prompt.py LLAMA_SRC_DIR: ggml-cuda's SSM_CONV gets a prompt mode for a gated delta net layer, switched on by
the node's op_params[0] (JANIS_GDN_PROMPT), after conv-update.py. It is vLLM's gdn_prefill_conv
(csrc/mamba/gdn_prefill_conv.cu, Apache-2.0, copyright contributors to the vLLM project): the causal conv over the
stored tail and the prompt's inputs, read by their row stride in the fused projection, SiLU, then the post-conv prep
(q and k normalized, the log decay and the write), one warp a (chunk of tokens, head), 4 channels a lane. A 27B prompt
otherwise joined the tail and the inputs (a concat), cut and cast them, and ran ~10 small ops a layer: 15.4 ms of
copies and 14.6 of elementwise kernels a 1,113-token prompt on an RTX 5090, where vLLM ran none (r69).

Changed from vLLM's: f32 in and out (memdoorllm's activations and conv tails are f32); the conv summed oldest first and
SiLU exact, as ggml's ssm_conv does; q and k RMS-normalized and scaled by op_params[6] (memdoorllm's formula, the same as
an L2 norm up to eps), then written once for each value head they serve (ggml's gated_delta_net maps a value head to
a key head by modulo, memdoorllm's model by blocks); the new tail written into a buffer of its own, the stored one read.

src0 the stored tail [C, K-1] (K = 4), src1 the conv weight [K, C], src2 the prompt's rows of the fused projection
[>= C, S] (the conv's input from element 0, the decay's input at op_params[2], the write's at op_params[3]), src3
dt_bias [Hv], src4 -exp(A_log) [Hv], src5 a buffer of its own [3, C] the new tail is written into (the last 3
inputs). op_params[4] Hk, [5] Hv, [6] the q and k scale, [7] eps; D = 128. dst, f32, S*(3*Hv*D + 2*Hv): q, k, v
[S, Hv, D] each, then the log decay and the write [S, Hv] each. memdoorllm_gdn_prompt_v1, exported, tells memdoorllm the patch
is in. Idempotent."""
import pathlib, sys

root = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "// memdoorllm: gdn-prompt"


def patch(name, edits):
    p = root / name
    s = p.read_text()
    if MARK in s:
        return
    for old, new in edits:
        if s.count(old) != 1:
            sys.exit(f"gdn-prompt: not found once in {name}: {old[:80]!r}")
        s = s.replace(old, new)
    p.write_text(s)


patch("ssm-conv.cuh", [(
    "void ggml_cuda_op_ssm_conv(",
    MARK + '''
// op_params[0] of an SSM_CONV node in prompt mode (scripts/ggml-patches/gdn-prompt.py).
#define JANIS_GDN_PROMPT 0x4a475052

void ggml_cuda_op_ssm_conv(''')])

KERNEL = MARK + r'''
#include <cstring>

// From vLLM's gdn_prefill_conv (csrc/mamba/gdn_prefill_conv.cu, Apache-2.0, copyright contributors to the vLLM
// project), in f32. One warp a (chunk of tokens, head), heads 0..2Hk-1 q then k, 2Hk..2Hk+Hv-1 v; 4 channels a lane.
namespace memdoorllm_gdn_prompt {

struct Ptrs {
    const float * x; long stride_x;          // the prompt's rows, the conv's input from element 0
    const float * tail;                      // [3, C], rows of C
    const float * w;                         // [C, 4]
    const float * dt_bias; const float * neg_a;
    float * q; float * k; float * v;         // [S, Hv, 128]
    float * g; float * beta;                 // [S, Hv]
    float * tail_out;                        // [3, C]
    long off_a, off_b;
    int S, C, H, HV;
    float eps, qk_scale;
};

template <int CHUNK>
__global__ void __launch_bounds__(32) kernel(Ptrs p) {
    constexpr int D = 128;
    const int lane  = threadIdx.x & 31;
    const int head  = blockIdx.x % (2 * p.H + p.HV);
    const int chunk = blockIdx.x / (2 * p.H + p.HV);
    const int row0  = chunk * CHUNK;
    if (row0 >= p.S) {
        return;
    }
    const int end = min(p.S, row0 + CHUNK);
    const int c0  = head * D + lane * 4;
    const int rep = p.HV / p.H;

    float wt[4][4];  // [channel][tap]
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            wt[i][j] = p.w[(long) (c0 + i) * 4 + j];
        }
    }
    // Input row pos of the prompt; before it, the stored tail.
    auto row = [&](int pos) -> float4 {
        if (pos >= 0) {
            return *reinterpret_cast<const float4 *>(p.x + (long) pos * p.stride_x + c0);
        }
        return *reinterpret_cast<const float4 *>(p.tail + (long) (3 + pos) * p.C + c0);
    };
    float4 h0 = row(row0 - 3), h1 = row(row0 - 2), h2 = row(row0 - 1);

    for (int r = row0; r < end; r++) {
        const float4 cur = row(r);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float s = 0.0f; // oldest first, as ssm_conv sums
            s += (&h0.x)[i] * wt[i][0];
            s += (&h1.x)[i] * wt[i][1];
            s += (&h2.x)[i] * wt[i][2];
            s += (&cur.x)[i] * wt[i][3];
            y[i] = ggml_cuda_op_silu_single(s);
        }
        if (head < 2 * p.H) {
            float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            }
            const float scale = rsqrtf(ss / D + p.eps);
            float4 o;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                (&o.x)[i] = p.qk_scale * (scale * y[i]);
            }
            float *    base = head < p.H ? p.q : p.k;
            const int  kh   = head < p.H ? head : head - p.H;
            for (int t = 0; t < rep; t++) {
                *reinterpret_cast<float4 *>(base + ((long) r * p.HV + kh * rep + t) * D + lane * 4) = o;
            }
        } else {
            const int hv = head - 2 * p.H;
            *reinterpret_cast<float4 *>(p.v + ((long) r * p.HV + hv) * D + lane * 4) = make_float4(y[0], y[1], y[2], y[3]);
        }
        h0 = h1; h1 = h2; h2 = cur;
    }

    if (head >= 2 * p.H) {
        const int hv = head - 2 * p.H;
        for (int r = row0 + lane; r < end; r += 32) {
            const float * xr = p.x + (long) r * p.stride_x;
            const float   a  = xr[p.off_a + hv] + p.dt_bias[hv];
            const float   sp = (a > 20.0f) ? a : logf(1.0f + expf(a));
            p.g[(long) r * p.HV + hv]    = sp * p.neg_a[hv];
            p.beta[(long) r * p.HV + hv] = 1.0f / (1.0f + expf(-xr[p.off_b + hv]));
        }
    }
    if (chunk == 0) {
        // The last 3 inputs, the stored tail's for a prompt shorter than 3.
        const float4 n0 = row(p.S - 3), n1 = row(p.S - 2), n2 = row(p.S - 1);
        *reinterpret_cast<float4 *>(p.tail_out + c0)           = n0;
        *reinterpret_cast<float4 *>(p.tail_out + p.C + c0)     = n1;
        *reinterpret_cast<float4 *>(p.tail_out + 2 * p.C + c0) = n2;
    }
}

template <int CHUNK>
static void launch(const Ptrs & p, cudaStream_t stream) {
    const int chunks = (p.S + CHUNK - 1) / CHUNK;
    kernel<CHUNK><<<(2 * p.H + p.HV) * chunks, 32, 0, stream>>>(p);
}

} // namespace memdoorllm_gdn_prompt

static void memdoorllm_gdn_prompt_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * tail = dst->src[0];
    const ggml_tensor * w    = dst->src[1];
    const ggml_tensor * x    = dst->src[2];
    const ggml_tensor * bias = dst->src[3];
    const ggml_tensor * nega = dst->src[4];
    const ggml_tensor * tout = dst->src[5];
    memdoorllm_gdn_prompt::Ptrs p{};
    p.C  = (int) w->ne[1];
    p.S  = (int) x->ne[1];
    p.H  = ggml_get_op_params_i32(dst, 4);
    p.HV = ggml_get_op_params_i32(dst, 5);
    memcpy(&p.qk_scale, (const char *) dst->op_params + 6 * sizeof(int32_t), sizeof(float));
    memcpy(&p.eps, (const char *) dst->op_params + 7 * sizeof(int32_t), sizeof(float));
    p.off_a = ggml_get_op_params_i32(dst, 2);
    p.off_b = ggml_get_op_params_i32(dst, 3);
    const int D = 128;
    GGML_ASSERT(w->ne[0] == 4 && p.C == (2 * p.H + p.HV) * D && p.HV % p.H == 0);
    GGML_ASSERT(tail->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(tail) && ggml_nelements(tail) == 3 * (int64_t) p.C && ggml_is_contiguous(w));
    GGML_ASSERT(x->nb[0] == sizeof(float) && x->ne[0] >= p.C && x->ne[0] >= p.off_a + p.HV && x->ne[0] >= p.off_b + p.HV);
    GGML_ASSERT(x->nb[1] % 16 == 0 && ((uintptr_t) x->data) % 16 == 0);
    GGML_ASSERT(ggml_nelements(bias) == p.HV && ggml_nelements(nega) == p.HV);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_nelements(dst) == (int64_t) p.S * (3 * p.HV * D + 2 * p.HV));
    GGML_ASSERT(tout != nullptr && tout->type == GGML_TYPE_F32 && ggml_is_contiguous(tout) && ggml_nelements(tout) == 3 * (int64_t) p.C);
    p.x        = (const float *) x->data;
    p.stride_x = x->nb[1] / sizeof(float);
    p.tail     = (const float *) tail->data;
    p.w        = (const float *) w->data;
    p.dt_bias  = (const float *) bias->data;
    p.neg_a    = (const float *) nega->data;
    float * o  = (float *) dst->data;
    const long n = (long) p.S * p.HV * D;
    p.q = o; p.k = o + n; p.v = o + 2 * n;
    p.g = o + 3 * n; p.beta = o + 3 * n + (long) p.S * p.HV;
    p.tail_out = (float *) tout->data;
    cudaStream_t stream = ctx.stream();
    if (p.S <= 512) {
        memdoorllm_gdn_prompt::launch<16>(p, stream);
    } else if (p.S <= 2048) {
        memdoorllm_gdn_prompt::launch<32>(p, stream);
    } else {
        memdoorllm_gdn_prompt::launch<64>(p, stream);
    }
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_gdn_prompt_v1(void) {
    return 1;
}

'''

patch("ssm-conv.cu", [
    ("void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {\n",
     KERNEL + "void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {\n"
     "    if (ggml_get_op_params_i32(dst, 0) == JANIS_GDN_PROMPT) {\n"
     "        GGML_ASSERT(bias_add_node == nullptr && silu_dst == nullptr);\n"
     "        memdoorllm_gdn_prompt_run(ctx, dst);\n"
     "        return;\n"
     "    }\n"),
])

patch("ggml-cuda.cu", [(
    '''        case GGML_OP_SSM_CONV: {''',
    '''        case GGML_OP_SSM_CONV: {
            if (ggml_get_op_params_i32(op, 0) == JANIS_GDN_PROMPT) { ''' + MARK + '''
                return true;
            }''')])
print("gdn-prompt: patched", root)
