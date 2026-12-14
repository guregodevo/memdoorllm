#!/usr/bin/env python3
"""mmq-fp4-prefetch.py LLAMA_SRC_DIR: the NVFP4 x NVFP4 MMQ of Blackwell loads the next K step's weight tile into
registers while it multiplies the current one, as vLLM's expert GEMM pipelines its loads (num_stages=2). The loop
loaded a tile, synchronized, multiplied and synchronized: each block waited for its loads, and only the other
blocks on the SM hid them. Inkling 2 Mini's expert products at 12 rows were 8.6% slower than vLLM's on an RTX
5090 (2026-12-14). The tile in shared memory is the same, as load_tiles_nvfp4_nvfp4 writes it. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmq.cuh"
s = p.read_text()
MARK = "// memdoorllm: fp4 prefetch"
if MARK in s:
    sys.exit(0)

OLD = """    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
        {
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, 0);

        __syncthreads();

        {
            const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);

        __syncthreads();
    }
"""
if s.count(OLD) != 1:
    sys.exit("mmq-fp4-prefetch: the MMQ K loop not found once")

NEW = MARK + """
#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr bool fp4_prefetch = type == GGML_TYPE_NVFP4 && prec_src1 == GGML_PREC_Q4 && !fallback && !has_fusion;
#else
    constexpr bool fp4_prefetch = false;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
    if constexpr (fp4_prefetch) {
        // As ggml_cuda_mmq_load_tiles_nvfp4_nvfp4: a thread a block of a row, its 8 words of values and its word
        // of scales, held in registers from one K step to the next.
        constexpr int tpr         = ITER_K / QK_NVFP4;
        constexpr int rpw         = warp_size / tpr;
        constexpr int np          = I / (rpw * nwarps);
        constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);
        static_assert(np >= 1 && I % (rpw * nwarps) == 0, "fp4 prefetch: the tile's rows");
        const int kbx = threadIdx.x % tpr;
        const int riw = threadIdx.x / tpr;
        uint32_t pq[np][8];
        uint32_t pd[np];
        uint32_t * x_u32 = (uint32_t *) tile_x;
        const auto fetch = [&](const int kb) {
#pragma unroll
            for (int p = 0; p < np; ++p) {
                const int i = p*rpw*nwarps + threadIdx.y*rpw + riw;
                const block_nvfp4 * bxi = ggml_cuda_mmq_x_row<block_nvfp4, false>(x, x_gate, kb, i, stride_row_x) + kbx;
                const uint32_t * q = reinterpret_cast<const uint32_t *>(bxi->qs);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    pq[p][k] = q[k];
                }
                pd[p] = get_int_b4(bxi->d, 0);
            }
        };
        if (kb0_start < kb0_stop) {
            fetch(offset_x + kb0_start);
        }
        for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
#pragma unroll
            for (int p = 0; p < np; ++p) {
                const int i = p*rpw*nwarps + threadIdx.y*rpw + riw;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    x_u32[i*sram_stride + 8*kbx + k] = pq[p][k];
                }
                x_u32[i*sram_stride + 64 + kbx] = pd[p];
            }
            {
                const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
                for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                    int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                    tile_y[l] = by0[l];
                }
            }

            __syncthreads();

            if (kb0 + blocks_per_iter < kb0_stop) {
                fetch(offset_x + kb0 + blocks_per_iter);
            }
            // the loads are issued here, not moved down to the stores that read them
            asm volatile("" ::: "memory");

            vec_dot(tile_x, tile_y, sum, 0);

            __syncthreads();

            {
                const int * by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
                for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                    int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                    tile_y[l] = by0[l];
                }
            }

            __syncthreads();

            vec_dot(tile_x, tile_y, sum, MMQ_TILE_NE_K);

            __syncthreads();
        }
    } else {
""" + OLD.replace("\n", "\n    ").rstrip(" ") + "    }\n"
s = s.replace(OLD, NEW)
p.write_text(s)
print(f"mmq-fp4-prefetch: patched {p}")
