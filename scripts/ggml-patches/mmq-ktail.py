#!/usr/bin/env python3
"""mmq-ktail.py LLAMA_SRC_DIR: ggml-cuda's mul_mat_q for NVFP4 weights and FP4 activations (Blackwell's native
FP4 tiles) stops each weight row at its end. ggml steps K by 512 values (8 NVFP4 blocks) and its last step ran
past a row that is not a multiple of 512: Inkling 2's expert rows of 2,304 values (gate/up) loaded and multiplied
4 blocks of the next row, its rows of 1,152 (down) 6, all against the activations' zero padding. Here the blocks
past the end are zeros in shared memory, not loads, and a second half that lies wholly past the end is skipped.
The terms left out were products with zero: the output is ggml's to the bit. vLLM's Triton expert GEMM masks its
K tail the same way. memdoorllm_mmq_ktail_v1, exported, tells memdoorllm the patch is in. Idempotent."""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmq.cuh"
s = p.read_text()
MARK = "// memdoorllm: mmq-ktail"
if MARK in s:
    sys.exit(0)
def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"mmq-ktail: not found once: {old[:80]!r}")
    s = s.replace(old, new)

HELPER = MARK + r'''
// ggml_cuda_mmq_load_tiles_nvfp4_nvfp4 for a K slice that ends nvalid blocks in: the blocks past it are zeros.
template <ggml_type type, int J, bool fallback, bool has_fusion>
static __device__ __forceinline__ void memdoorllm_mmq_load_nvfp4_tail(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0,
        const int i_max, const int stride, const int nvalid) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q4) / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q4);
    constexpr int iter_k          = ggml_cuda_mmq_get_K_vram(type, J, fallback, GGML_PREC_Q4);
    constexpr int threads_per_row = iter_k / QK_NVFP4;
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    constexpr int sram_stride     = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);

    uint32_t * x_u32 = (uint32_t *) x_tile;

    const int kbx         = threadIdx.x % threads_per_row;
    const int row_in_warp = threadIdx.x / threads_per_row;
    const bool valid      = kbx < nvalid;

    uint32_t * x_u32_scale = x_u32 + 64 + kbx;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += rows_per_warp * nwarps) {
        int i = i0 + threadIdx.y * rows_per_warp + row_in_warp;

        if constexpr (fallback) {
            i = min(i, i_max);
        }

        if (valid) {
            const block_nvfp4 * bxi = ggml_cuda_mmq_x_row<block_nvfp4, has_fusion>(x, x_gate, kbx0, i, stride) + kbx;
            const uint32_t * src_qs = reinterpret_cast<const uint32_t *>(bxi->qs);
#pragma unroll
            for (int sub = 0; sub < QK_NVFP4 / QK_NVFP4_SUB; ++sub) {
                x_u32[i*sram_stride + 8*kbx + 2 * sub + 0] = src_qs[2 * sub + 0];
                x_u32[i*sram_stride + 8*kbx + 2 * sub + 1] = src_qs[2 * sub + 1];
            }
            x_u32_scale[i*sram_stride] = get_int_b4(bxi->d, 0);
        } else {
#pragma unroll
            for (int w = 0; w < 2 * (QK_NVFP4 / QK_NVFP4_SUB); ++w) {
                x_u32[i*sram_stride + 8*kbx + w] = 0;
            }
            x_u32_scale[i*sram_stride] = 0;
        }
    }
}

'''

i = s.index('''static __device__ __forceinline__ void mul_mat_q_process_tile(''')
t = s.rindex("template", 0, i)
s = s[:t] + HELPER + s[t:]

edit('''    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);''',
'''#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr bool ktail = type == GGML_TYPE_NVFP4 && prec_src1 == GGML_PREC_Q4; ''' + MARK + '''
#else
    constexpr bool ktail = false;
#endif // defined(BLACKWELL_MMA_AVAILABLE)

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        bool second_half = true;
        if constexpr (ktail) {
            if (kb0 + blocks_per_iter > kb0_stop) {
                memdoorllm_mmq_load_nvfp4_tail<type, J, fallback, has_fusion>(
                    x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x, kb0_stop - kb0);
                second_half = kb0 + blocks_per_iter/2 < kb0_stop;
            } else {
                load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
            }
        } else {
            load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
        }''')

edit('''        vec_dot(tile_x, tile_y, sum, 0);

        __syncthreads();

        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);''',
'''        vec_dot(tile_x, tile_y, sum, 0);

        __syncthreads();

        if (!second_half) {
            continue;
        }

        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);''')
p.write_text(s)

c = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmq.cu"
cs = c.read_text()
if MARK not in cs:
    cs += "\n" + MARK + '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_mmq_ktail_v1(void) {
    return 1;
}
'''
    c.write_text(cs)
print("mmq-ktail: patched", p)
