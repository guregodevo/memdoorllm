#!/usr/bin/env python3
"""topk-select.py LLAMA_SRC_DIR: ggml-cuda's TOP_K selects each row's k largest values with a radix select
when the node's op_params[1] is 1, instead of sorting the whole row. Without CUB's DeviceTopK (CUDA 12.9's
CCCL has none), TOP_K sorted every row: 20 rows of the 27B's 248,320 logits cost 1.6 ms of a decode step on
an RTX 5090, more than the 0.9 ms of logits a step it saved reading (2026-11-30). A block a row finds the
k-th largest value's key byte by byte (four histograms of 256 bins over the row), then writes every index
whose value is larger, and as many equal to it as k needs, the lowest indices first: the set of indices the
stable descending sort's first k gives, in another order. op_params[1] 0, the default, runs TOP_K as it was.
op_params[1] 8 selects in two stages (topk-two): a block of 256 threads a chunk of 4,096 values selects the
chunk's k largest from shared memory, then one block a row selects the k largest of those candidates. One
block a row reads the row from memory five times on one SM a row; Inkling 2's 201,088 logits at k 256
went 106 -> 32 us at one row, 111 -> 41 at 12 (finding 308). Up to 64 rows, where the two are level.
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

// memdoorllm: topk-two. A row's k largest in two stages: a block a chunk of CH values selects the chunk's k
// largest (ties to the lowest indices) and writes them in index order into the chunk's k slots, the slots it
// does not fill holding key 0 (below every float); then one block a row selects the k largest of the
// candidates, which lie in index order: the set the one-block select takes from the whole row.

// An exclusive scan of one int a thread over the block (NT a multiple of 32, at most 1024); total in *sum.
template <int NT>
static __device__ __forceinline__ int memdoorllm_topk_scan(int x, int * s_warp, int * sum) {
    const int lane = threadIdx.x % 32, w = threadIdx.x / 32;
    int inc = x;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) s_warp[w] = inc;
    __syncthreads();
    if (w == 0) {
        int v = lane < NT / 32 ? s_warp[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += y;
        }
        if (lane < NT / 32) s_warp[lane] = v; // inclusive over warps
    }
    __syncthreads();
    const int before = (w > 0 ? s_warp[w - 1] : 0) + inc - x;
    *sum = s_warp[NT / 32 - 1];
    __syncthreads();
    return before;
}

// One block a row: the indices of the row's k largest values, ties to the lowest indices. With map, the
// row is candidates and map their indices (topk-two).
template <int NT>
static __global__ void __launch_bounds__(NT, 1)
memdoorllm_topk_select(const float * x, const int * map, int * dst, const int ncols, const int k) {
    const float * xr = x + (int64_t) blockIdx.x * ncols;
    const int *   mr = map ? map + (int64_t) blockIdx.x * ncols : nullptr;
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
            dr[atomicAdd(&s_gt, 1)] = mr ? mr[i] : i;
        } else if (key == T) {
            atomicAdd(&s_eq, 1);
        }
    }
    __syncthreads();
    if (s_eq == ties) {
        // Every key equal to T is taken: their order does not matter.
        for (int i = t; i < ncols; i += NT) {
            if (memdoorllm_topk_key(xr[i]) == T) {
                dr[atomicAdd(&s_gt, 1)] = mr ? mr[i] : i;  // s_gt counts on from above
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
            dr[above + at] = mr ? mr[i] : i;
            at++;
        }
    }
}

template <int NT, int CH>
static __global__ void __launch_bounds__(NT)
memdoorllm_topk_chunk(const float * x, float * cval, int * cidx, const int ncols, const int k) {
    static_assert(CH % NT == 0, "a chunk is whole runs of the block");
    constexpr int PER = CH / NT;
    const int c = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    const int nch = gridDim.x;
    const float * xr = x + (int64_t) row * ncols + (int64_t) c * CH;
    float * vr = cval + ((int64_t) row * nch + c) * k;
    int *   ir = cidx + ((int64_t) row * nch + c) * k;
    const int n = min(CH, ncols - c * CH);

    __shared__ uint32_t keys[CH];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int      s_need;
    __shared__ int      s_warp[32];

    for (int i = t; i < CH; i += NT) {
        keys[i] = i < n ? memdoorllm_topk_key(xr[i]) : 0u;
    }
    if (t == 0) {
        s_prefix = 0;
        s_mask   = 0;
        s_need   = min(k, n);
    }
    __syncthreads();
    uint32_t T = 0;
    int ties = 0;
    if (n > k) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < 256; i += NT) hist[i] = 0;
            __syncthreads();
            const uint32_t prefix = s_prefix, mask = s_mask;
            for (int i = t; i < n; i += NT) {
                const uint32_t key = keys[i];
                if ((key & mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            if (t == 0) {
                int need = s_need;
                uint32_t b = 255;
                while (true) {
                    if ((int) hist[b] >= need || b == 0) break;
                    need -= (int) hist[b];
                    b--;
                }
                s_prefix = prefix | (b << shift);
                s_mask   = mask | (0xffu << shift);
                s_need   = need;
            }
            __syncthreads();
        }
        T = s_prefix;
        ties = s_need;
    }
    // Each thread a contiguous run of PER values, written in index order.
    const int lo = t * PER;
    int gt = 0, eq = 0;
    for (int i = lo; i < lo + PER; i++) {
        if (i < n) {
            gt += n <= k || keys[i] > T;
            eq += n > k && keys[i] == T;
        }
    }
    int tot;
    const int eq_before = memdoorllm_topk_scan<NT>(eq, s_warp, &tot);
    const int eq_take   = max(0, min(eq, ties - eq_before));
    const int at0       = memdoorllm_topk_scan<NT>(gt + eq_take, s_warp, &tot);
    int at = at0, took = 0;
    for (int i = lo; i < lo + PER && i < n; i++) {
        const uint32_t key = keys[i];
        const bool tie = n > k && key == T;
        if ((n <= k || key > T) || (tie && took < eq_take)) {
            took += tie;
            vr[at] = xr[i];
            ir[at] = c * CH + i;
            at++;
        }
    }
    for (int j = tot + t; j < k; j += NT) {
        vr[j] = __uint_as_float(0xffffffffu); // key 0: below every float
        ir[j] = -1;
    }
}

'''

edit('''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''',
     KERNEL + '''void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {''')

edit('''    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();''', '''    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();
    if (ggml_get_op_params_i32(dst, 1) == 8 && ncols < INT32_MAX) {
        // topk-two: a block a chunk of the row, then a block a row over the chunks' candidates.
        constexpr int CH = 4096;
        const int64_t nch = (ncols + CH - 1) / CH;
        if (k <= 1024 && nch >= 4 && nch * k <= ncols / 2 && nrows <= 64) { // 64 rows: level with one block (finding 308)
            ggml_cuda_pool_alloc<float> cval(pool, nrows * nch * k);
            ggml_cuda_pool_alloc<int>   cidx(pool, nrows * nch * k);
            memdoorllm_topk_chunk<256, CH><<<dim3((unsigned) nch, (unsigned) nrows), 256, 0, stream>>>(src0_d, cval.get(), cidx.get(), (int) ncols, (int) k);
            memdoorllm_topk_select<1024><<<nrows, 1024, 0, stream>>>(cval.get(), cidx.get(), dst_d, (int) (nch * k), (int) k);
        } else {
            memdoorllm_topk_select<1024><<<nrows, 1024, 0, stream>>>(src0_d, nullptr, dst_d, (int) ncols, (int) k);
        }
        return;
    }
    if (ggml_get_op_params_i32(dst, 1) == 1 && ncols < INT32_MAX) {
        memdoorllm_topk_select<1024><<<nrows, 1024, 0, stream>>>(src0_d, nullptr, dst_d, (int) ncols, (int) k);
        return;
    }''')
p.write_text(s)
print("topk-select: patched", p)
