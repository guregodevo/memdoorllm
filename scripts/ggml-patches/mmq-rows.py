#!/usr/bin/env python3
"""mmq-rows.py LLAMA_SRC_DIR: the few-row MMQ (mmq-few.py) takes Q4_1 products of up to 40 src1 columns where
memdoorllm asks for it. Upstream stops at 3 column groups of 8 (24 columns); its kernel is a template over the
number of groups, and 4 and 5 are instantiated here. Every other type keeps upstream's 24. Q4_1 keeps 24 too until
MEMDOORLLM_MMQ_FEW_ROWS=N (8 to 40) or memdoorllm_mmq_few_rows_set(N) (defaults.go: Inkling 2 on CUDA, 40).
Inkling 2 Mini on an RTX 5090, short prompts: 28 streams 1,322 -> 1,358 tok/s, 40 streams 1,601 -> 1,647.
memdoorllm_mmq_few_rows_v1, exported, tells memdoorllm the patch is in. Idempotent. It runs after mmq-few.py (the
patches run in name order), whose mark is a prefix of this one's: run first, this patch would make mmq-few.py skip."""
import pathlib, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "memdoorllm_mmq_few_rows"

f = src / "mmq-few.cu"
s = f.read_text()
if MARK in s:
    sys.exit(0)
if "memdoorllm_mmq_few_on" not in s:
    sys.exit("mmq-rows: mmq-few.py has not patched mmq-few.cu yet: it runs first")

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"mmq-rows: not found once in mmq-few.cu: {old[:80]!r}")
    s = s.replace(old, new)

edit("static constexpr int MMQ_FEW_MAX_NCG = 3;", '''static int memdoorllm_mmq_few_rows = -1; // memdoorllm: the most src1 columns of a Q4_1 product

static int memdoorllm_mmq_few_rows_clamp(int n) { return n < 8 ? 24 : n > 40 ? 40 : n; }

static int memdoorllm_mmq_few_rows_max() {
    if (memdoorllm_mmq_few_rows < 0) {
        const char * v = getenv("MEMDOORLLM_MMQ_FEW_ROWS");
        memdoorllm_mmq_few_rows = memdoorllm_mmq_few_rows_clamp(v != nullptr ? atoi(v) : 0);
    }
    return memdoorllm_mmq_few_rows;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_mmq_few_rows_v1(void) { return 1; }
// memdoorllm_mmq_few_rows_set sets the most columns of a Q4_1 product (8 to 40, else 24) and returns what it was.
extern "C" __attribute__((visibility("default"))) int memdoorllm_mmq_few_rows_set(int n) {
    const int was = memdoorllm_mmq_few_rows_max();
    memdoorllm_mmq_few_rows = memdoorllm_mmq_few_rows_clamp(n);
    return was;
}

static constexpr int MMQ_FEW_MAX_NCG = 5;''')
edit('''        case 3:
            launch_mul_mat_q_few<type, 3, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
''', '''        case 3:
            launch_mul_mat_q_few<type, 3, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
        case 4: // memdoorllm_mmq_few_rows: up to 32 columns
            launch_mul_mat_q_few<type, 4, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
        case 5: // up to 40
            launch_mul_mat_q_few<type, 5, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
''')
edit("    if (min_ncols == 0 || ncols < min_ncols || ncols > MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS) {",
     "    const int64_t max_ncols = src0->type == GGML_TYPE_Q4_1 ? memdoorllm_mmq_few_rows_max() : 3*MMQ_FEW_NCOLS; // upstream's 24\n"
     "    if (min_ncols == 0 || ncols < min_ncols || ncols > max_ncols) {")
f.write_text(s)
print("mmq-rows: patched", src)
