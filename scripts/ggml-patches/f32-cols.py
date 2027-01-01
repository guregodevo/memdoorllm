#!/usr/bin/env python3
"""f32-cols.py LLAMA_SRC_DIR: with MEMDOORLLM_GGML_F32_COLS=1 an f32 matrix of at most 64 rows times up to 8
columns takes ggml-cuda's own vector kernel (mul_mat_vec_f), as up to 3 columns do, not cuBLAS. memdoorllm sets
it for a model it runs without TF32 (qwen35 exactGEMM). DeepSeek V4.1 Flash's Sinkhorn mixer multiplies an f32
weight [24, 20480] by a step's rows twice a layer: at 4 rows 74 products a step went to cuBLAS, 120 us each
without TF32 (gemmSN_TN_kernel), 8.85 ms of a step's 33.9 ms of kernels (two RTX PRO 6000 Blackwell, nsys,
2027-01-01, finding 491). The kernel gives each column the sum it gives one column alone. Unset, ggml's own
rule. Idempotent."""
import pathlib, sys

MARK = "// memdoorllm: f32-cols"
OLD = """        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }"""
NEW = """        case GGML_TYPE_F32:
            if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
                if (src0_ne[1] <= 64 && src0_ne[2]*src0_ne[3] == 1) { """ + MARK + """
                    const char * on = getenv("MEMDOORLLM_GGML_F32_COLS");
                    if (on != nullptr && on[0] == '1') {
                        return ne11 <= MMVF_MAX_BATCH_SIZE;
                    }
                }
                if (ampere_mma_available(cc)) {
                    return ne11 <= 3;
                }"""

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmvf.cu"
s = p.read_text()
if MARK not in s:
    if s.count(OLD) != 1:
        sys.exit(f"f32-cols: mmvf.cu: the f32 case found {s.count(OLD)} times, not 1")
    s = s.replace(OLD, NEW)
    if "#include <cstdlib>" not in s:
        s = "#include <cstdlib>\n" + s
    p.write_text(s)
