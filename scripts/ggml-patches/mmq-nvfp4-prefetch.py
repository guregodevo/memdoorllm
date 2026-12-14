#!/usr/bin/env python3
"""mmq-nvfp4-prefetch.py LLAMA_SRC_DIR: MMQ's native NVFP4 x FP4 tiles load the next K step's weights into
registers before the current step's products, and store them to shared memory after: the loads of one step are in
flight while the tensor cores work on the one before, as vLLM's expert GEMM pipelines its K loop (num_stages=2).
Before, a block loaded its tile, waited, then multiplied, with nothing in flight. Each thread holds its 4 rows' 36
bytes of a K step: 36 registers. The same values reach shared memory in the same places, so the products are the
same bits. A constant of ggml's kernel: no switch at run time. Idempotent."""
import pathlib, sys

root = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "memdoorllm: mmq-nvfp4-prefetch"


def patch(name, edits):
    p = root / name
    s = p.read_text()
    if MARK in s:
        return
    for old, new in edits:
        if s.count(old) != 1:
            sys.exit(f"mmq-nvfp4-prefetch: not found once in {name}: {old[:80]!r}")
        s = s.replace(old, new)
    p.write_text(s)


LOADER = "template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_nvfp4_nvfp4("

FETCH = "// " + MARK + r'''
// A thread's part of an NVFP4 tile, as ggml_cuda_mmq_load_tiles_nvfp4_nvfp4 lays it out: 4 rows, each one block of
// 8 words of values and 1 of scales. fetch reads them from the weights, store writes them where the loader would.
template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void memdoorllm_nvfp4_fetch(
        const char * __restrict__ x, const char * __restrict__ x_gate, uint32_t (&r)[4][9], const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q4) / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q4);
    constexpr int iter_k          = ggml_cuda_mmq_get_K_vram(type, J, fallback, GGML_PREC_Q4);
    constexpr int threads_per_row = iter_k / QK_NVFP4;
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    static_assert(I == 4 * rows_per_warp * nwarps, "memdoorllm_nvfp4_fetch: 4 rows a thread");
    static_assert(QK_NVFP4 / QK_NVFP4_SUB == 4, "memdoorllm_nvfp4_fetch: 8 words a block");
    const int kbx = threadIdx.x % threads_per_row;
    const int row_in_warp = threadIdx.x / threads_per_row;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        int i = t * rows_per_warp * nwarps + threadIdx.y * rows_per_warp + row_in_warp;
        if constexpr (fallback) {
            i = min(i, i_max);
        }
        const block_nvfp4 * bxi = ggml_cuda_mmq_x_row<block_nvfp4, has_fusion>(x, x_gate, kbx0, i, stride) + kbx;
        const uint32_t * src_qs = reinterpret_cast<const uint32_t *>(bxi->qs);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            r[t][s] = src_qs[s];
        }
        r[t][8] = get_int_b4(bxi->d, 0);
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void memdoorllm_nvfp4_store(
        int * __restrict__ x_tile, const uint32_t (&r)[4][9], const int i_max) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q4) / warp_size;
    constexpr int iter_k          = ggml_cuda_mmq_get_K_vram(type, J, fallback, GGML_PREC_Q4);
    constexpr int threads_per_row = iter_k / QK_NVFP4;
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    constexpr int sram_stride     = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);
    uint32_t * x_u32 = (uint32_t *) x_tile;
    const int kbx = threadIdx.x % threads_per_row;
    const int row_in_warp = threadIdx.x / threads_per_row;
    uint32_t * x_u32_scale = x_u32 + 64 + kbx;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        int i = t * rows_per_warp * nwarps + threadIdx.y * rows_per_warp + row_in_warp;
        if constexpr (fallback) {
            i = min(i, i_max);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            x_u32[i*sram_stride + 8*kbx + s] = r[t][s];
        }
        x_u32_scale[i*sram_stride] = r[t][8];
    }
}

'''

patch("mmq-load-tiles.cuh", [(LOADER, FETCH + LOADER)])

LOOP_OLD = """    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);"""
LOOP_NEW = """    // """ + MARK + """: the next K step's NVFP4 weights in registers while this one's are multiplied.
#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr bool prefetch = type == GGML_TYPE_NVFP4 && prec_src1 == GGML_PREC_Q4 && J <= 16;
#else
    constexpr bool prefetch = false;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
    uint32_t next[4][9];
    if constexpr (prefetch) {
        if (kb0_start < kb0_stop) {
            memdoorllm_nvfp4_fetch<type, J, fallback, has_fusion>(x, x_gate, next, offset_x + kb0_start, tile_x_i_max, stride_row_x);
        }
    }
    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        if constexpr (prefetch) {
            memdoorllm_nvfp4_store<type, J, fallback>(tile_x, next, tile_x_i_max);
        } else {
            load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
        }"""
FIRST_DOT_OLD = """        __syncthreads();

        vec_dot(tile_x, tile_y, sum, 0);
"""
FIRST_DOT_NEW = """        __syncthreads();

        if constexpr (prefetch) {
            if (kb0 + blocks_per_iter < kb0_stop) {
                memdoorllm_nvfp4_fetch<type, J, fallback, has_fusion>(x, x_gate, next, offset_x + kb0 + blocks_per_iter, tile_x_i_max, stride_row_x);
            }
        }

        vec_dot(tile_x, tile_y, sum, 0);
"""
patch("mmq.cuh", [(LOOP_OLD, LOOP_NEW), (FIRST_DOT_OLD, FIRST_DOT_NEW)])
print("mmq-nvfp4-prefetch: patched", root)
