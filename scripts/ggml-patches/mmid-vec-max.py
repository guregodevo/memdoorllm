#!/usr/bin/env python3
"""mmid-vec-max.py LLAMA_SRC_DIR: MEMDOORLLM_GGML_MMID_VEC_MAX=N sets the most tokens ggml-cuda gives a quantized
MUL_MAT_ID (the experts) to its vector kernel (get_mmvq_mmid_max_batch); past N they go to few-row MMQ or MMQ. Unset,
ggml's own limits (8 on Ada and Blackwell). Inkling 2 Mini at 8 rows ran its experts on the vector kernel at about 69%
of the RTX 5090's bandwidth, where MMQ ran them at 84% at 12 rows (2026-12-15). Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmvq.cu"
s = p.read_text()
MARK = "// memdoorllm: mmid-vec-max"
if MARK in s:
    sys.exit(0)
old = "int get_mmvq_mmid_max_batch(ggml_type type, int cc) {\n"
if s.count(old) != 1:
    sys.exit("mmid-vec-max: not found once")
s = s.replace(old, old + "    " + MARK + "\n" + """    static const int memdoorllm_over = getenv("MEMDOORLLM_GGML_MMID_VEC_MAX") ? atoi(getenv("MEMDOORLLM_GGML_MMID_VEC_MAX")) : -1;
    if (memdoorllm_over >= 0) {
        return memdoorllm_over < MMVQ_MAX_BATCH_SIZE ? memdoorllm_over : MMVQ_MAX_BATCH_SIZE;
    }
""")
if "#include <cstdlib>" not in s:
    s = "#include <cstdlib>\n" + s
p.write_text(s)
