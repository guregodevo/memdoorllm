#!/usr/bin/env python3
"""mmid-warps.py LLAMA_SRC_DIR: ggml-cuda's mm_ids_helper, which sorts a mul_mat_id's (token, slot) pairs by expert
before the MMQ or MMF product, runs a block of 256 threads an expert where there are at least 1,024 pairs, not one
warp. ggml's block is a warp that walks every pair in order: Inkling 2 Mini's prompt of 1,138 tokens, 8 experts a
token, spent 23 us a call on its 9,104 pairs, twice a layer (RTX 5090, 2026-12-15). Here each thread counts a run of
consecutive pairs, a scan over the block gives each its offset, and a second walk writes them: the columns, the
inverse map and the tile specs are those ggml writes, in its order. Fewer pairs (a decode step) keep ggml's kernel.
memdoorllm_mmid_warps_v1, exported, says the patch is in. Idempotent."""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmid.cu"
s = p.read_text()
MARK = "// memdoorllm: mmid-warps"
if MARK in s:
    sys.exit(0)
def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"mmid-warps: not found once: {old[:80]!r}")
    s = s.replace(old, new)

KERNEL = MARK + r'''
extern "C" __attribute__((visibility("default"))) int memdoorllm_mmid_warps_v1(void) {
    return 1;
}

#define MEMDOORLLM_MMID_THREADS 256
#define MEMDOORLLM_MMID_MIN_PAIRS 1024

static __global__ void __launch_bounds__(MEMDOORLLM_MMID_THREADS) memdoorllm_mm_ids_helper_warps(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_tokens, const int n_expert_used, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse,
        float * __restrict__ dst, const int n_experts, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst) {
    constexpr int NT = MEMDOORLLM_MMID_THREADS;
    constexpr int NW = NT / 32;

    if (int(blockIdx.x) > n_experts) {
        const int nblocks = gridDim.x - n_experts - 1;
        for (int it = blockIdx.x - n_experts - 1; it < n_tokens; it += nblocks) {
            for (int iex = 0; iex < n_expert_used; ++iex) {
                if (ids[it*si1 + iex] >= 0) {
                    continue;
                }
                float * dst_row = dst + it*stride_col_dst + iex*stride_channel_dst;
                for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                    dst_row[i] = 0.0f;
                }
            }
        }
        return;
    }

    const int expert = int(blockIdx.x) == n_experts ? -1 : int(blockIdx.x);
    const int npairs = n_tokens*n_expert_used;
    const int per    = (npairs + NT - 1) / NT;
    const int f0     = min(npairs, int(threadIdx.x)*per);
    const int f1     = min(npairs, f0 + per);

    int below = 0;
    int cnt   = 0;
    {
        int it  = f0 / n_expert_used;
        int iex = f0 - it*n_expert_used;
        for (int f = f0; f < f1; ++f) {
            const int e = ids[it*si1 + iex];
            below += e < expert;
            cnt   += e == expert;
            if (++iex == n_expert_used) {
                iex = 0;
                ++it;
            }
        }
    }

    __shared__ int s_cnt[NW];
    __shared__ int s_below[NW];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    int inc = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xFFFFFFFF, inc, o);
        if (lane >= o) {
            inc += v;
        }
    }
    int wbelow = below;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        wbelow += __shfl_xor_sync(0xFFFFFFFF, wbelow, o);
    }
    if (lane == 31) {
        s_cnt[warp] = inc;
    }
    if (lane == 0) {
        s_below[warp] = wbelow;
    }
    __syncthreads();
    int woff     = 0;
    int nex_prev = 0;
    int n_dumped = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        woff     += w < warp ? s_cnt[w] : 0;
        n_dumped += s_cnt[w];
        nex_prev += s_below[w];
    }

    if (cnt > 0) {
        int pos = nex_prev + woff + inc - cnt;
        int it  = f0 / n_expert_used;
        int iex = f0 - it*n_expert_used;
        for (int f = f0; f < f1; ++f) {
            if (ids[it*si1 + iex] == expert) {
                ids_dst[pos] = it*n_expert_used + iex;
                if (write_inverse) {
                    ids_src1[it*n_expert_used + iex] = pos;
                } else {
                    ids_src1[pos] = it*sis1 + iex % nchannels_y;
                }
                ++pos;
            }
            if (++iex == n_expert_used) {
                iex = 0;
                ++it;
            }
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    while (col_high > fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width)]
            = {expert, col_low, expert < 0 ? col_low : col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    if (expert < 0) {
        return;
    }

    tile_spec[fastdiv(n_tokens*n_expert_used + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

template <int n_expert_used_template>
static void launch_mm_ids_helper('''

edit('''template <int n_expert_used_template>
static void launch_mm_ids_helper(''', KERNEL)

edit('''        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    switch (n_expert_used) {''', '''        float * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, cudaStream_t stream) {
    if ((int64_t) n_tokens*n_expert_used >= MEMDOORLLM_MMID_MIN_PAIRS) {
        const int id = ggml_cuda_get_device();
        const int nblocks_zero = std::min(n_tokens, ggml_cuda_info().devices[id].nsm);
        memdoorllm_mm_ids_helper_warps<<<n_experts + 1 + nblocks_zero, MEMDOORLLM_MMID_THREADS, 0, stream>>>
            (ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used, nchannels_y, init_fastdiv_values(tile_width),
             si1, sis1, write_inverse, dst, n_experts, nrows, stride_channel_dst, stride_col_dst);
        return;
    }
    switch (n_expert_used) {''')
p.write_text(s)
print("mmid-warps: patched", p)
