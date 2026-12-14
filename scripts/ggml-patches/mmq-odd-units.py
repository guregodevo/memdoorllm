#!/usr/bin/env python3
"""mmq-odd-units.py LLAMA_SRC_DIR: the few-row MMQ takes products whose K is an odd number of 256-value units.
With 2 column groups (9 to 16 src1 columns) and 16-row tiles a ring stage is 2 units, so K must be a multiple of
512, and Inkling 2 Mini's K of 2,304 (9 units) fell to MMQ with stream-K: at 12 rows 92 products a step, 313 us of
matmul and 302 us of fixups. The 32-row tiles (upstream's nmt = 2) have a stage of one unit; such a K now takes
them. MEMDOORLLM_MMQ_FEW_ODD=0 leaves it to MMQ. Inkling 2 Mini on an RTX 5090, 12 short prompts: 833.7 -> 847.7
tok/s (finding 314). Runs after mmq-few.py (name order). Idempotent."""
import pathlib, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "memdoorllm: odd units"

f = src / "mmq-few.cu"
s = f.read_text()
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"mmq-odd-units: not found once in mmq-few.cu: {old[:80]!r}")
    s = s.replace(old, new)

edit("""static int mmq_few_nmt(const ggml_type type, const int ncg, const int64_t nrows_x, const bool fp4) {
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    return mmq_few_tall_supported(type) && !fp4 && ncg == 2 && nrows_x >= int64_t(nsm)*2*MMQ_FEW_NROWS ? 2 : 1;""",
"""static int mmq_few_nmt(const ggml_type type, const int ncg, const int64_t nrows_x, const bool fp4, const int64_t ncols_x) {
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    // """ + MARK + """: a K of an odd number of units takes the 32-row tiles, whose ring stage is one unit
    static const bool odd_on = getenv("MEMDOORLLM_MMQ_FEW_ODD") == nullptr || strcmp(getenv("MEMDOORLLM_MMQ_FEW_ODD"), "0") != 0;
    const bool odd = odd_on && (ncols_x/QK_K) % 2 != 0;
    return mmq_few_tall_supported(type) && !fp4 && ncg == 2 && (nrows_x >= int64_t(nsm)*2*MMQ_FEW_NROWS || odd) ? 2 : 1;""")
edit("        if (mmq_few_nmt(type, 2, src0->ne[1], fp4) == 2) {",
     "        if (mmq_few_nmt(type, 2, src0->ne[1], fp4, src0->ne[0]) == 2) {")
edit("    const int nmt          = ids ? 1 : mmq_few_nmt(src0->type, ncg, src0->ne[1], fp4);",
     "    const int nmt          = ids ? 1 : mmq_few_nmt(src0->type, ncg, src0->ne[1], fp4, src0->ne[0]);")
f.write_text(s)
print(f"mmq-odd-units: patched {src}")
