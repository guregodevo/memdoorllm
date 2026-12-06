#!/usr/bin/env python3
"""topk-select.py LLAMA_SRC_DIR: ggml-cuda's TOP_K selects each row's k largest values with a radix select
when the node's op_params[1] is 1, instead of sorting the whole row. Without CUB's DeviceTopK (CUDA 12.9's
CCCL has none), TOP_K sorted every row: 20 rows of the 27B's 248,320 logits cost 1.6 ms of a decode step on
an RTX 5090, more than the 0.9 ms of logits a step it saved reading (2026-11-30). A block a row finds the
k-th largest value's key byte by byte (four histograms of 256 bins over the row), then writes every index
whose value is larger, and as many equal to it as k needs, the lowest indices first: the set of indices the
stable descending sort's first k gives, in another order. op_params[1] 0, the default, runs TOP_K as it was.
Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/top-k.cu"
s = p.read_text()
MARK = "// memdoorllm: topk-select"
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"topk-select: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
// A float's key: the larger the float, the larger the key (unsigned order).
static __device__ __forceinline__ uint32_t memdoorllm_topk_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One block a row: the indices of the row's k largest values, ties to the lowest indices.
template <int NT>
static __global__ void __launch_bounds__(NT, 1)
memdoorllm_topk_select(const float * x, int * dst, const int ncols, const int k) {
    const float * xr = x + (int64_t) blockIdx.x * ncols;
    int *         dr = dst + (int64_t) blockIdx.x * k;
    const int     t  = threadIdx.x;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int      s_need;
    __shared__ int      s_gt, s_eq;
    __shared__ int      s_scan[NT];

    if (t == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_need   = k;
    }
    // The k-th largest key, a byte at a time from the top: s_need is how many of
    // the keys matching the prefix so far are still to be taken.
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += NT) {
            hist[i] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        for (int i = t; i < ncols; i += NT) {
            const uint32_t key = memdoorllm_topk_key(xr[i]);
            if ((key & mask) == prefix) {
                atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (t == 0) {
            int      need = s_need;
            uint32_t b    = 255;
            while (true) {
                if ((int) hist[b] >= need || b == 0) {
                    break;
                }
                need -= (int) hist[b];
                b--;
            }
            s_prefix = prefix | (b << shift);
            s_mask   = mask | (0xffu << shift);
            s_need   = need;
            s_gt     = 0;
            s_eq     = 0;
        }
        __syncthreads();
    }
    const uint32_t T     = s_prefix;  // the k-th largest key
    const int      ties  = s_need;    // how many keys equal to T are taken
    const int      above = k - ties;  // keys larger than T, all taken

    // Every key larger than T, and the count of keys equal to it.
    for (int i = t; i < ncols; i += NT) {
        const uint32_t key = memdoorllm_topk_key(xr[i]);
        if (key > T) {
            dr[atomicAdd(&s_gt, 1)] = i;
        } else if (key == T) {
            atomicAdd(&s_eq, 1);
        }
    }
    __syncthreads();
    if (s_eq == ties) {
        // Every key equal to T is taken: their order does not matter.
        for (int i = t; i < ncols; i += NT) {
            if (memdoorllm_topk_key(xr[i]) == T) {
                dr[atomicAdd(&s_gt, 1)] = i;  // s_gt counts on from above
            }
        }
        return;
    }
    // More keys equal T than k takes: the lowest indices, each thread a contiguous chunk.
    const int chunk = (ncols + NT - 1) / NT;
    const int lo    = t * chunk;
    const int hi    = min(ncols, lo + chunk);
    int       mine  = 0;
    for (int i = lo; i < hi; i++) {
        mine += memdoorllm_topk_key(xr[i]) == T;
    }
    s_scan[t] = mine;
    __syncthreads();
    if (t == 0) {
        int run = 0;
        for (int j = 0; j < NT; j++) {
            const int c = s_scan[j];
            s_scan[j]   = run;
            run += c;
        }
    }
    __syncthreads();
    int at = s_scan[t];
    for (int i = lo; i < hi && at < ties; i++) {
        if (memdoorllm_topk_key(xr[i]) == T) {
            dr[above + at] = i;
            at++;
        }
    }
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();''', '''    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();
    if (ggml_get_op_params_i32(dst, 1) == 1 && ncols < INT32_MAX) {
        memdoorllm_topk_select<1024><<<nrows, 1024, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        return;
    }''')
p.write_text(s)
print("topk-select: patched", p)
