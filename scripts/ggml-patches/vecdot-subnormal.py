#!/usr/bin/env python3
"""vecdot-subnormal.py LLAMA_SRC_DIR: ggml-cuda's vector dot of an affine block (Q4_1, Q5_1, Q8_1) with the
activations' q8_1 block, the kernel of a decode step's one to eight rows (mmvq, and mmid's at as many), multiplies
the weight's scale and minimum by the activations' block scale and sum in half precision (__hmul2) on cards with
fast FP16. Where that product is below half's smallest normal number (6.1e-5) it keeps three bits or none, and it
is multiplied by the block's integer dot, up to 61,000: Trinity-Mini's (afmoe) MLP down projection, its input at
most 0.06 a value, gave one row 22% off the CPU's and MMQ's (which multiply in f32), and its replies fell into
blank lines after a dozen tokens (2026-12-17, RTX 5090). This takes such a product in f32 and leaves every other
as it was: a model whose products were all normal keeps its bits. Qwen3.5-9B's were not all normal: its one
conversation's tokens changed (hash a4a77180 -> 11a66f26), its fidelity the same or better (a step against the
prompt's next-token KL 0.00059 -> 0.00051, no top token changed); accepted (2026-12-17). Idempotent."""
import pathlib, re, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/vecdotq.cuh"
s = p.read_text()
MARK = "// memdoorllm: vecdot-subnormal"
if MARK in s:
    sys.exit(0)
pat = re.compile(r"    const float2 tmp = __half22float2\(__hmul2\((\w+), (\w+)\)\);\n")
if len(pat.findall(s)) != 3:
    sys.exit("vecdot-subnormal: expected three half products, found %d" % len(pat.findall(s)))


def repl(m):
    a, b = m.group(1), m.group(2)
    return f"""    {MARK}
    float2 tmp = __half22float2(__hmul2({a}, {b}));
    if (fabsf(tmp.x) < 6.103515625e-05f || fabsf(tmp.y) < 6.103515625e-05f) {{
        const float2 af = __half22float2({a});
        const float2 bf = __half22float2({b});
        if (fabsf(tmp.x) < 6.103515625e-05f) {{
            tmp.x = af.x * bf.x;
        }}
        if (fabsf(tmp.y) < 6.103515625e-05f) {{
            tmp.y = af.y * bf.y;
        }}
    }}
"""


s = pat.sub(repl, s)
p.write_text(s)
