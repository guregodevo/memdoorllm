#!/usr/bin/env python3
"""mmq-nvfp4-wide.py LLAMA_SRC_DIR: MMQ's native NVFP4 x FP4 tiles of 8 and 16 columns read a K step's weights as
contiguous 8-byte words: the 128 threads of a block walk each row's run of 36-byte blocks together, so a warp reads
256 contiguous bytes an instruction. Before, each thread read its own block as nine 4-byte words, a warp's loads
spread over 288-byte spans: 36 loads a thread against 18. Each word goes to the shared memory slot the old loader
wrote it to, so the products are the same bits. Rows whose offset is not a multiple of 8 bytes keep the old loader.
Idempotent."""
import pathlib, sys

root = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "memdoorllm: mmq-nvfp4-wide"

p = root / "mmq-load-tiles.cuh"
s = p.read_text()
if MARK in s:
    sys.exit(0)

HEAD = """template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_nvfp4_nvfp4(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
"""
if s.count(HEAD) != 1:
    sys.exit("mmq-nvfp4-wide: loader not found once")

WIDE = "// " + MARK + r'''
template <ggml_type type, int J, bool fallback, bool has_fusion> static __device__ __forceinline__ bool memdoorllm_nvfp4_wide(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nthreads    = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q4);
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q4);
    constexpr int blocks      = ggml_cuda_mmq_get_K_vram(type, J, fallback, GGML_PREC_Q4) / QK_NVFP4;
    constexpr int words       = sizeof(block_nvfp4) / 4;
    constexpr int row_u2      = blocks * words / 2;
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);
    static_assert(sizeof(block_nvfp4) == 36 && (blocks * words) % 2 == 0, "memdoorllm_nvfp4_wide: 8-byte words");
    static_assert((I * row_u2) % nthreads == 0, "memdoorllm_nvfp4_wide: whole rounds");

    if (((stride | kbx0) & 1) != 0 || ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(x_gate)) & 7) != 0) {
        return false;
    }
    uint32_t * x_u32 = (uint32_t *) x_tile;
    const int tid = threadIdx.y * warp_size + threadIdx.x;
#pragma unroll
    for (int n = 0; n < I * row_u2 / nthreads; ++n) {
        const int idx = n * nthreads + tid;
        int i = idx / row_u2;
        const int w2 = idx % row_u2;
        if constexpr (fallback) {
            i = min(i, i_max);
        }
        const uint2 v = reinterpret_cast<const uint2 *>(ggml_cuda_mmq_x_row<block_nvfp4, has_fusion>(x, x_gate, kbx0, i, stride))[w2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int w = 2 * w2 + h;
            const int b = w / words;
            const int q = w % words;
            x_u32[i*sram_stride + (q == 0 ? 8*blocks + b : 8*b + q - 1)] = h == 0 ? v.x : v.y;
        }
    }
    return true;
}

'''
BODY = """    if constexpr (J <= 16) {
        if (memdoorllm_nvfp4_wide<type, J, fallback, has_fusion>(x, x_gate, x_tile, kbx0, i_max, stride)) {
            return;
        }
    }
"""
s = s.replace(HEAD, WIDE + HEAD + BODY)
p.write_text(s)
print("mmq-nvfp4-wide: patched", root)
