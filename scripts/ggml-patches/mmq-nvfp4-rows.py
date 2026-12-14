#!/usr/bin/env python3
"""mmq-nvfp4-rows.py LLAMA_SRC_DIR: on Blackwell, MMQ's NVFP4 products of 8 and 16 src1 columns take tiles of
64 weight rows on 4 warps, not 128 rows on 8. A decode step's expert products have a few tokens an expert: at 12
streams Inkling 2 Mini's routing reads 44 distinct experts a product, 18 tiles of 128 rows each, and the products
reached 1.40 TB/s against 1.66 at 40 streams. Smaller tiles give the card twice the blocks to spread them over.
Inkling 2 Mini on an RTX 5090: 12 short prompts +0.7%, 40 short +0.5%, other cells level (finding 306).
A constant of ggml's kernel table: no switch at run time. Idempotent."""
import pathlib, sys

f = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmq-config-blackwell.cuh"
MARK = "memdoorllm_mmq_nvfp4_rows"
s = f.read_text()
if MARK in s:
    sys.exit(0)
for J in ("  8", " 16"):
    for fallback in ("true", "false"):
        old = f"CASE(GGML_TYPE_NVFP4, 256, 1, 128, {J}, GGML_CUDA_MMQ_SRAM_LAYOUT_FP4, MMQ_ITER_K_FP4, true, {fallback});"
        new = f"CASE(GGML_TYPE_NVFP4, 128, 1,  64, {J}, GGML_CUDA_MMQ_SRAM_LAYOUT_FP4, 2*MMQ_ITER_K_FP4, true, {fallback});"
        if s.count(old) != 1:
            sys.exit(f"mmq-nvfp4-rows: not found once in {f.name}: {old!r}")
        s = s.replace(old, new)
s = s.replace("static constexpr __host__ __device__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config_blackwell(",
              f"// {MARK}: NVFP4 at 8 and 16 columns on 64-row tiles (scripts/ggml-patches/mmq-nvfp4-rows.py).\n"
              "static constexpr __host__ __device__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config_blackwell(", 1)
f.write_text(s)
