#!/usr/bin/env python3
"""gdn-mma.py LLAMA_SRC_DIR: llama.cpp's chunked GATED_DELTA_NET kernel (gated-delta-net-mma.cu, ggml-org/llama.cpp
#29353, in ggml at b13070) also takes q and k with one head for each value head (H_k == H, as gdn-prompt.py writes
them) besides upstream's 16 key heads: the kernel maps a value head to its key head by h % H_k, which is h when
they are equal. A 27B prompt's delta net was 27.6 ms of a 1,113-token prompt on an RTX 5090 with the recurrent
kernel, vLLM's chunked one 8.5 ms (r69). Upstream runs the chunked kernel whenever the shapes allow it; op_params[9]
2 (memdoorllm with MEMDOORLLM_GGML_GDN_MMA=0) runs the recurrent kernel instead. memdoorllm_gdn_mma_v1, exported,
tells memdoorllm the patch is in. Idempotent."""
import pathlib, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "// memdoorllm: gdn-mma"

def edit(path, old, new):
    s = path.read_text()
    if MARK in s:
        return
    if s.count(old) != 1:
        sys.exit(f"gdn-mma: not found once in {path.name}: {old[:80]!r}")
    path.write_text(s.replace(old, new))

mma = src / "gated-delta-net-mma.cu"
edit(mma, "    if (!a.eligible || a.H_k != 16 || ",
     "    if (!a.eligible || (a.H_k != 16 && a.H_k != a.H) || ")
s = mma.read_text()
if MARK not in s:
    mma.write_text(s + '''
''' + MARK + '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_gdn_mma_v1(void) {
    return 1;
}
''')
edit(src / "gated_delta_net.cu",
     "        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);\n        args.state_out = state_d;\n",
     "        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);\n        args.state_out = state_d;\n"
     "        if (ggml_get_op_params_i32(dst, 9) == 2) { " + MARK + "\n            args.eligible = false;\n        }\n")
print("gdn-mma: patched", src)
