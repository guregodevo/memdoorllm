#!/usr/bin/env python3
"""Throwaway: ZZ_NOQ=1 skips the few-row product's src1 quantize (Q8_0 path), to bound what a fused quantize saves."""
import pathlib, sys
p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/mmq-few.cu"
s = p.read_text()
if "zz-noq" in s:
    sys.exit(0)
old = "        quantize_mmq_few_q8_1_cuda(src1->data, src1->type, src1_q.get(), mmq_few_ds_layout(src0->type), src0->type == GGML_TYPE_NVFP4,"
assert s.count(old) == 1
s = s.replace(old, "        static const bool zz_noq = getenv(\"ZZ_NOQ\") != nullptr; // zz-noq\n        if (!zz_noq || src1->ne[1] > 16) quantize_mmq_few_q8_1_cuda(src1->data, src1->type, src1_q.get(), mmq_few_ds_layout(src0->type), src0->type == GGML_TYPE_NVFP4,")
p.write_text(s)
