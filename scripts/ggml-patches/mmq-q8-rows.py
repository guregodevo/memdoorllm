#!/usr/bin/env python3
"""mmq-q8-rows.py LLAMA_SRC_DIR: on Blackwell, MMQ's Q8_0 products of 8 and 16 src1 columns take tiles of 64 weight
rows on 4 warps, not 128 rows on 8, as mmq-nvfp4-rows.py gives NVFP4 (finding 306). Inkling 2 Mini's last four
layers keep their experts in MXFP8, read as Q8_0 (MEMDOORLLM_GGML_MXFP8=q8_0): at 12 streams a decode step's
products of those layers ran 148.6 and 75.2 us on the Ampere table's tiles, where vLLM's ran at most 102.8 and 52.4
(finding 326). The Blackwell table had no Q8_0 entry and fell through to the Ampere one; the entries added here come
first. A constant of ggml's kernel table: no switch at run time. Idempotent."""
import pathlib, sys

f = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmq-config-blackwell.cuh"
MARK = "memdoorllm_mmq_q8_rows"
s = f.read_text()
if MARK in s:
    sys.exit(0)
old = "    return ggml_cuda_mmq_get_config_ampere(type, J, fallback);\n}"
if s.count(old) != 1:
    sys.exit(f"mmq-q8-rows: not found once in {f.name}: {old!r}")
cases = "".join(
    f"    CASE(GGML_TYPE_Q8_0, 128, 1,  64, {J}, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0, MMQ_ITER_K, true, {fb});\n"
    for J in ("  8", " 16") for fb in ("true", "false"))
s = s.replace(old, f"    // {MARK}: Q8_0 at 8 and 16 columns on 64-row tiles (scripts/ggml-patches/mmq-q8-rows.py).\n" + cases + old)
f.write_text(s)
print("mmq-q8-rows: patched", f)
