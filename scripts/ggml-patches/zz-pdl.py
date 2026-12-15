#!/usr/bin/env python3
"""zz-pdl.py LLAMA_SRC_DIR: memdoorllm's own ggml-cuda kernels take part in programmatic dependent launch (PDL) as
ggml's do. Each memdoorllm_* kernel waits for the kernel before it (ggml_cuda_pdl_sync) and lets the next one launch
(ggml_cuda_pdl_lc) at its first line; its pointers lose __restrict__ (ggml: PDL and __restrict__ exclude each other;
GGML_CUDA_RESTRICT differs between nvcc's host and device passes, which a template kernel's stub does not take); and
it is launched by ggml_cuda_kernel_launch, which uses PDL on Hopper and newer unless GGML_CUDA_PDL=0. A kernel of
ours launched with <<<>>> broke the chain about 600 times a step. Inkling 2 Mini, RTX 5090: one stream +3.4%,
8 streams +1.2% (finding 355). Named to run after the patches whose kernels it converts. Idempotent."""
import pathlib, re, sys

root = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "// memdoorllm: pdl"

def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "(<[{": depth += 1
        if ch in ")>]}": depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return out

kernels = launches = 0
synced = set()
texts = {}
for p in sorted(list(root.glob("*.cu")) + list(root.glob("*.cuh"))):
    s = p.read_text()
    if "memdoorllm_" not in s or MARK in s:
        continue
    orig = s
    # kernel bodies: sync + lc first, no __restrict__ in the parameters
    out, pos = [], 0
    for m in re.finditer(r"__global__\s+void\s+(?:__launch_bounds__\s*\([^()]*(?:\([^()]*\)[^()]*)*\)\s*)?(memdoorllm_\w+)\s*\(", s):
        i = m.end(); depth = 1
        while depth:
            depth += {"(": 1, ")": -1}.get(s[i], 0); i += 1
        params = s[m.end():i].replace(" __restrict__", "")
        semi, brace = s.find(";", i), s.find("{", i)
        if semi != -1 and (brace == -1 or semi < brace):
            out.append(s[pos:m.end()] + params); pos = i
            continue
        j = brace
        out.append(s[pos:m.end()] + params + s[i:j + 1] + "\n    ggml_cuda_pdl_sync(); ggml_cuda_pdl_lc(); " + MARK + "\n")
        synced.add(m.group(1))
        pos = j + 1; kernels += 1
    out.append(s[pos:]); s = "".join(out)
    texts[p] = (orig, s)

for p, (orig, s) in texts.items():
    def rl(m):
        global launches
        if re.sub(r"<.*", "", m.group(1)) not in synced: return m.group(0)
        a = split_top(m.group(2))
        if len(a) != 4: return m.group(0)
        shm = a[2] if len(a) >= 3 else "0"
        st = a[3] if len(a) >= 4 else "0"
        launches += 1
        return "ggml_cuda_kernel_launch(%s, ggml_cuda_kernel_launch_params(dim3(%s), dim3(%s), (size_t)(%s), %s), " % (m.group(1), a[0], a[1], shm, st)
    s = re.sub(r"(memdoorllm_\w+(?:<[^<>;]*>)?)\s*<<<(.*?)>>>\s*\(", rl, s)
    if s != orig:
        p.write_text(s)
print("zz-pdl: %d kernels, %d launches" % (kernels, launches), file=sys.stderr)
