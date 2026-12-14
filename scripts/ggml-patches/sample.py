#!/usr/bin/env python3
"""sample.py LLAMA_SRC_DIR: ggml-cuda's ARGMAX draws each row's token from its candidates when the node's
op_params[0] is 0x6a73 ("js"), as memdoorllm's host sampler draws it (qwen.sampleCandidates), so the token never
leaves the device: vLLM samples there too, and launches its next step before reading this one's. src0 the
candidates' logits [K, B] f32, src1 their token ids [K, B] i32, src2 each row's settings [8, B] i32 (seed low
and high words, the position: tokens drawn before, top-k, the repetition penalty's window, and the bits of
the temperature, top-p and the penalty as f32), src3 each row's last drawn tokens [W, B] i32, a ring by
position. A block a row: the penalty on the candidates seen in the window, the top-k by logit (ties to the
lower id), the weights at the temperature in f64, the top-p cut, then the draw at drawUniform(seed,
position) (splitmix64, the same integer steps as the host). The weights are taken by one thread a rank (each the
same exp of the same argument) and summed by one thread in rank order: the sums are those of one thread in turn,
and GeForce's FP64 at 1/64 rate made the serial exps 45 µs of a one-stream step (finding 307). dst [B] i32 the tokens; the token goes into the
ring and the position moves on, on the device. op_params[0] 0 runs ARGMAX as it was. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/argmax.cu"
s = p.read_text()
MARK = "// memdoorllm: sample"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"sample: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
#define MEMDOORLLM_SAMPLE_OP 0x6a73

static __device__ __forceinline__ double memdoorllm_draw_uniform(uint64_t seed, int64_t pos) {
    uint64_t z = seed + (uint64_t) (pos + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (double) (z >> 11) / 9007199254740992.0; // 2^53
}

// One block a row of K candidates (K <= blockDim.x).
static __global__ void memdoorllm_sample_rows(const float * __restrict__ vals, const int32_t * __restrict__ ids,
                                         int32_t * __restrict__ set, int32_t * __restrict__ ring,
                                         int32_t * __restrict__ dst, const int K, const int W) {
    const int row = blockIdx.x;
    const int t   = threadIdx.x;
    extern __shared__ char smem[];
    float * v    = (float *) smem;           // [K]
    int *   id   = (int *) (v + K);          // [K]
    int *   rank = id + K;                   // [K]: the candidate at each rank
    double * wt  = (double *) (((uintptr_t) (rank + K) + 7) & ~(uintptr_t) 7); // [K]: each rank's weight
    int *   ring_s = (int *) (wt + K);       // [W]: the row's ring, read once

    int32_t *   st      = set + (int64_t) row * 8;
    const uint64_t seed = (uint64_t) (uint32_t) st[0] | ((uint64_t) (uint32_t) st[1] << 32);
    const int64_t  pos  = st[2];
    int            topk = st[3];
    const int      lastn = st[4];
    const float    temp  = __int_as_float(st[5]);
    float          topp  = __int_as_float(st[6]);
    const float    pen   = __int_as_float(st[7]);
    int32_t *      rr    = ring + (int64_t) row * W;

    if (pen > 1.0f && pos > 0) {
        for (int j = t; j < W; j += blockDim.x) {
            ring_s[j] = rr[j];
        }
        __syncthreads();
    }
    if (t < K) {
        float x = vals[(int64_t) row * K + t];
        const int tok = ids[(int64_t) row * K + t];
        if (pen > 1.0f && pos > 0) {
            // The tokens drawn in the window: the last min(lastn, pos), each once.
            int n = lastn <= 0 ? (int) min((int64_t) W, pos) : (int) min((int64_t) min(lastn, W), pos);
            bool seen = false;
            for (int j = 0; j < n && !seen; j++) {
                seen = ring_s[(pos - 1 - j) % W] == tok; // pos - 1 - j >= 0: n <= pos
            }
            if (seen) {
                x = x > 0.0f ? x / pen : x * pen;
            }
        }
        v[t]  = x;
        id[t] = tok;
    }
    __syncthreads();
    if (t < K) {
        // This candidate's rank: logit down, then token id up.
        const float vt = v[t];
        const int   it = id[t];
        int r = 0;
#pragma unroll 8
        for (int j = 0; j < K; j++) {
            const float vj = v[j];
            r += vj > vt || (vj == vt && id[j] < it);
        }
        rank[r] = t;
    }
    __syncthreads();
    if (topk <= 0 || topk > K) {
        topk = K;
    }
    if (temp > 0.0f && t < topk) {
        // Each rank's weight at the temperature, one thread each: the same exp
        // of the same argument as one thread in turn, so the same sums below.
        wt[t] = exp(((double) v[rank[t]] - (double) v[rank[0]]) * (1.0 / (double) temp));
    }
    __syncthreads();
    if (t != 0) {
        return;
    }
    if (!(temp > 0.0f)) {
        // Greedy, and the settings of a step's first run, not written yet.
        const int tok = id[rank[0]];
        dst[row] = tok;
        rr[((pos % W) + W) % W] = tok;
        st[2] = (int32_t) (pos + 1);
        return;
    }
    if (topp <= 0.0f || topp > 1.0f) {
        topp = 1.0f;
    }
    double total = 0.0;
    for (int r = 0; r < topk; r++) {
        total += wt[r];
    }
    double cum = 0.0;
    int    cut = topk;
    for (int r = 0; r < topk; r++) {
        cum += wt[r];
        if (cum >= (double) topp * total) {
            cut = r + 1;
            break;
        }
    }
    const double x = memdoorllm_draw_uniform(seed, pos) * cum;
    double       acc = 0.0;
    int          pick = cut - 1;
    for (int r = 0; r < cut; r++) {
        acc += wt[r];
        if (x <= acc) {
            pick = r;
            break;
        }
    }
    const int tok = id[rank[pick]];
    dst[row] = tok;
    rr[((pos % W) + W) % W] = tok;
    st[2] = (int32_t) (pos + 1);
}

'''

edit('''void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);''', '''    const ggml_tensor * src0 = dst->src[0];

    if (ggml_get_op_params_i32(dst, 0) == MEMDOORLLM_SAMPLE_OP) {
        const ggml_tensor * cid  = dst->src[1];
        const ggml_tensor * set  = dst->src[2];
        const ggml_tensor * ring = dst->src[3];
        GGML_ASSERT(src0->type == GGML_TYPE_F32 && cid->type == GGML_TYPE_I32 && set->type == GGML_TYPE_I32 && ring->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(cid) && ggml_is_contiguous(set) && ggml_is_contiguous(ring));
        const int K = (int) src0->ne[0];
        const int B = (int) ggml_nrows(src0);
        const int W = (int) ring->ne[0];
        GGML_ASSERT(K <= 1024 && ggml_nelements(cid) == (int64_t) K * B && set->ne[0] == 8 && ggml_nrows(set) == B && ggml_nrows(ring) == B && W > 0);
        const int nt = ((K + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
        memdoorllm_sample_rows<<<B, nt, 3 * K * sizeof(int) + 8 + K * sizeof(double) + W * sizeof(int), ctx.stream()>>>((const float *) src0->data, (const int32_t *) cid->data,
            (int32_t *) set->data, (int32_t *) ring->data, (int32_t *) dst->data, K, W);
        return;
    }

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);''')

s += '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_sample_v1(void) { return 1; } // memdoorllm: sample
'''
p.write_text(s)
print("sample: patched", p)
