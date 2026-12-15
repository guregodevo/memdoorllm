#!/usr/bin/env python3
"""depth-mix-split.py LLAMA_SRC_DIR: ggml-cuda's depth mix (depth_mix_f32, inkling2.cu) runs one block a query
and token: at a decode step of 12 rows that is 12 blocks on a card of 170 multiprocessors, each reading up to 16
stacked rows of 2,304 floats twice (the dot products, then the weighted sum), 4.9 us a call, 88 calls a step of
Inkling 2 Mini (RTX 5090, 2026-12-15). With MEMDOORLLM_GGML_DEPTH_MIX_SPLIT=N and at most N (query, token)
blocks, each row is split in chunks of 256 values across blocks, in two kernels: each chunk's partial
dot products and sum of squares, then each chunk's block sums the partials, takes the softmax as depth_mix_f32
does and writes its chunk. The sums are in another order than depth_mix_f32's. memdoorllm_depth_mix_split_v1,
exported, tells memdoorllm the patch is in. Needs depth-mix-rows.py (by_rows), which sorts before it.
Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/inkling2.cu"
s = p.read_text()
MARK = "// memdoorllm: depth-mix-split"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"depth-mix-split: not found once in inkling2.cu: {old[:80]!r}")
    s = s.replace(old, new)

KERNELS = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_depth_mix_split_v1(void) {
    return 1;
}

#define MEMDOORLLM_DMS_BLOCK 64
#define MEMDOORLLM_DMS_CHUNK 256

// grid (Q, T, C), MEMDOORLLM_DMS_BLOCK threads: chunk c of the row's dot products with the query (the B stack rows,
// cur, then cur's sum of squares), written to part[((t*Q + q)*C + c)*(MAX + 2) + r].
template <int VEC>
static __global__ void memdoorllm_depth_mix_part(
        const float * stack, const float * cur, const float * query, float * part, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1) {
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    constexpr int NW  = MEMDOORLLM_DMS_BLOCK/WARP_SIZE;
    const int q = blockIdx.x, t = blockIdx.y, c = blockIdx.z, C = gridDim.z;
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int i0 = c*MEMDOORLLM_DMS_CHUNK, i1 = min(n, i0 + MEMDOORLLM_DMS_CHUNK);

    const float * qv = query + q*query_s1;
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }
    for (int i = i0 + tid*VEC; i < i1; i += MEMDOORLLM_DMS_BLOCK*VEC) {
        float qi[VEC];
        depth_mix_load(qi, qv + i);
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    acc[r] += si[j]*qi[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc[MAX]     += xi[j]*qi[j];
            acc[MAX + 1] += xi[j]*xi[j];
        }
    }
    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = warp_reduce_sum(acc[r]);
        if (lane == 0) {
            s_acc[warp][r] = acc[r];
        }
    }
    __syncthreads();
    if (tid < MAX + 2) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            v += s_acc[w][tid];
        }
        part[(((int64_t) t*Q + q)*C + c)*(MAX + 2) + tid] = v;
    }
}

// grid (Q, T, C), MEMDOORLLM_DMS_BLOCK threads: the C partials summed, depth_mix_f32's softmax, chunk c written.
template <int VEC>
static __global__ void memdoorllm_depth_mix_out(
        const float * stack, const float * cur, const float * part, float * dst, const int n, const int B, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1,
        const bool norm_cur, const float eps, const float scale, const bool by_rows) {
    constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
    const int q = blockIdx.x, t = blockIdx.y, c = blockIdx.z, C = gridDim.z;
    const int tid = threadIdx.x;
    const int i0 = c*MEMDOORLLM_DMS_CHUNK, i1 = min(n, i0 + MEMDOORLLM_DMS_CHUNK);

    __shared__ float s_sum[MAX + 2];
    if (tid < MAX + 2) {
        const float * pr = part + ((int64_t) t*Q + q)*C*(MAX + 2) + tid;
        float v = 0.0f;
        for (int k = 0; k < C; ++k) {
            v += pr[k*(MAX + 2)];
        }
        s_sum[tid] = v;
    }
    __syncthreads();
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = s_sum[r];
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;
    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }
    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;
    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;
    for (int i = i0 + tid*VEC; i < i1; i += MEMDOORLLM_DMS_BLOCK*VEC) {
        float o[VEC] = {0.0f};
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    o[j] += acc[r]*si[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            o[j] += p_cur*xi[j];
        }
        if (by_rows) {
            depth_mix_store(dst + ((int64_t) t*Q + q)*n + i, o, 1);
        } else {
            depth_mix_store(dst + ((int64_t) t*n + i)*Q + q, o, Q);
        }
    }
}

// the most (query, token) blocks a depth mix is split at: MEMDOORLLM_GGML_DEPTH_MIX_SPLIT, 0 (off) when unset
static int memdoorllm_depth_mix_split_max() {
    static const int max = getenv("MEMDOORLLM_GGML_DEPTH_MIX_SPLIT") ? atoi(getenv("MEMDOORLLM_GGML_DEPTH_MIX_SPLIT")) : 0;
    return max;
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,'''

edit('''void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,''', KERNELS)
edit('''    auto kernel = use_vec4 ? depth_mix_f32<block_size, 4> : depth_mix_f32<block_size, 1>;
''', '''    if (Q*T <= memdoorllm_depth_mix_split_max()) { ''' + MARK + '''
        constexpr int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS;
        const int C = (int) ((n + MEMDOORLLM_DMS_CHUNK - 1)/MEMDOORLLM_DMS_CHUNK);
        ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) Q*T*C*(MAX + 2));
        const dim3 sgrid(Q, T, C);
        const int64_t s1 = stack->nb[1]/sizeof(float), s2 = stack->nb[2]/sizeof(float);
        const int64_t c1 = cur->nb[2]/sizeof(float), q1 = query->nb[1]/sizeof(float);
        if (use_vec4) {
            memdoorllm_depth_mix_part<4><<<sgrid, MEMDOORLLM_DMS_BLOCK, 0, ctx.stream()>>>((const float *) stack->data,
                (const float *) cur->data, (const float *) query->data, part.get(), (int) n, (int) B, (int) Q, s1, s2, c1, q1);
            memdoorllm_depth_mix_out<4><<<sgrid, MEMDOORLLM_DMS_BLOCK, 0, ctx.stream()>>>((const float *) stack->data,
                (const float *) cur->data, part.get(), (float *) dst->data, (int) n, (int) B, (int) Q, s1, s2, c1,
                norm_cur, eps, scale, by_rows);
        } else {
            memdoorllm_depth_mix_part<1><<<sgrid, MEMDOORLLM_DMS_BLOCK, 0, ctx.stream()>>>((const float *) stack->data,
                (const float *) cur->data, (const float *) query->data, part.get(), (int) n, (int) B, (int) Q, s1, s2, c1, q1);
            memdoorllm_depth_mix_out<1><<<sgrid, MEMDOORLLM_DMS_BLOCK, 0, ctx.stream()>>>((const float *) stack->data,
                (const float *) cur->data, part.get(), (float *) dst->data, (int) n, (int) B, (int) Q, s1, s2, c1,
                norm_cur, eps, scale, by_rows);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto kernel = use_vec4 ? depth_mix_f32<block_size, 4> : depth_mix_f32<block_size, 1>;
''')
p.write_text(s)
print("depth-mix-split: patched", p)
