#!/usr/bin/env python3
"""mmq-few.py LLAMA_SRC_DIR: upstream llama.cpp's few-row MMQ (PR #31533 and its follow-ups, MIT) gets a Q4_1 decoder:
the int8 MMA mat-mul for few src1 columns. memdoorllm's MLX 4-bit weights are Q4_1, which upstream does not decode:
mmq_few_vec_dot_q4_1 (mmq-few/q4_1.cuh) does d*sum(q*y) on the MMA plus m*sum(y), the Q4_K path's DS4 sums.
Upstream: a pass of Qwen3.8-27B Q4_K_M on an RTX 5090 1.07x faster at 18-24 columns. Upstream's own types take the
kernel as upstream decides. Q4_1 takes it from 4 columns when MEMDOORLLM_MMQ_FEW=1 (or the old JANIS_MMQ_FEW=1) or
memdoorllm turns it on (memdoorllm_mmq_few_set: defaults.go, the delta net architecture on CUDA); off otherwise.
memdoorllm_mmq_few_v1, exported, tells memdoorllm the patch is in. Idempotent."""
import pathlib, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
here = pathlib.Path(__file__).resolve().parent / "mmq-few"
MARK = "memdoorllm_mmq_few"

f = src / "mmq-few.cu"
s = f.read_text()
if MARK in s:
    sys.exit(0)

def edit(old, new):
    global s
    if s.count(old) != 1:
        sys.exit(f"mmq-few: not found once in mmq-few.cu: {old[:80]!r}")
    s = s.replace(old, new)

# The switch: -1 until read from the environment; memdoorllm_mmq_few_set changes it (a test's two arms in one process).
edit("static constexpr int MMQ_FEW_MAX_NCG", '''static int memdoorllm_mmq_few = -1; // memdoorllm: Q4_1 on or off

static bool memdoorllm_mmq_few_on() {
    if (memdoorllm_mmq_few < 0) {
        const char * v = getenv("MEMDOORLLM_MMQ_FEW");
        if (v == nullptr || v[0] == 0) v = getenv("JANIS_MMQ_FEW");
        memdoorllm_mmq_few = v != nullptr && v[0] != 0 && !(v[0] == '0' && v[1] == 0) ? 1 : 0;
    }
    return memdoorllm_mmq_few == 1;
}

extern "C" __attribute__((visibility("default"))) int memdoorllm_mmq_few_v1(void) { return 1; }
// memdoorllm_mmq_few_set turns the Q4_1 few-row MMQ on (1) or off (0) and returns what it was.
extern "C" __attribute__((visibility("default"))) int memdoorllm_mmq_few_set(int on) {
    const int was = memdoorllm_mmq_few_on() ? 1 : 0;
    memdoorllm_mmq_few = on ? 1 : 0;
    return was;
}

static constexpr int MMQ_FEW_MAX_NCG''')
edit("        case GGML_TYPE_Q8_0:    return mmq_few_unit_size_of<GGML_TYPE_Q8_0>();",
     "        case GGML_TYPE_Q4_1:    return mmq_few_unit_size_of<GGML_TYPE_Q4_1>();\n"
     "        case GGML_TYPE_Q8_0:    return mmq_few_unit_size_of<GGML_TYPE_Q8_0>();")
edit("    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? MMQ_Q8_1_DS_LAYOUT_DS4",
     "    return type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? MMQ_Q8_1_DS_LAYOUT_DS4")
edit("    return type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||\n           type == GGML_TYPE_IQ3_S",
     "    return type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||\n           type == GGML_TYPE_IQ3_S")
edit("// Q8_0 and IQ4_NL have a block with its own scale per 32 values.\n",
     (here / "q4_1.cuh").read_text() + "\n// Q8_0 and IQ4_NL have a block with its own scale per 32 values.\n")
edit("    if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL) {\n        mmq_few_vec_dot_q8_0_iq4_nl<type, ncg>(x, yf, sum);",
     "    if constexpr (type == GGML_TYPE_Q4_1) {\n        mmq_few_vec_dot_q4_1<ncg>(x, yf, sum);\n"
     "    } else if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL) {\n        mmq_few_vec_dot_q8_0_iq4_nl<type, ncg>(x, yf, sum);")
edit("        case GGML_TYPE_Q8_0:\n            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q8_0>",
     "        case GGML_TYPE_Q4_1:\n            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q4_1>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, pairs.get(), npairs_max, ncg, stream);\n            break;\n"
     "        case GGML_TYPE_Q8_0:\n            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q8_0>")
# Q4_1 only on memdoorllm's switch, dense only (its MUL_MAT_ID is not measured), from 4 columns as Q4_K.
edit("    if (has_ids && !mmq_few_id_supported(type)) {",
     "    if (type == GGML_TYPE_Q4_1 && (has_ids || !memdoorllm_mmq_few_on())) {\n        return 0;\n    }\n"
     "    if (has_ids && !mmq_few_id_supported(type)) {")
edit("        case GGML_TYPE_Q4_K:   return 4;\n        case GGML_TYPE_IQ4_NL: return 4;",
     "        case GGML_TYPE_Q4_1:   return 4; // memdoorllm: as Q4_K, not tuned yet\n        case GGML_TYPE_Q4_K:   return 4;\n        case GGML_TYPE_IQ4_NL: return 4;")
f.write_text(s)
print("mmq-few: patched", src)
