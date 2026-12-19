#!/usr/bin/env python3
"""vecdot-subnormal.py LLAMA_SRC_DIR: ggml-cuda's vector dot of an affine block (Q4_1, Q5_1) with the activations'
q8_1 block, the kernel of a decode step's one to eight rows (mmvq, and mmid's at as many), multiplies the weight's
scale and minimum by the activations' block scale and sum in half precision (__hmul2) on cards with fast FP16.
Where that product is below half's smallest normal number (6.1e-5) it keeps three bits or none, and it is
multiplied by the block's integer dot, up to 61,000: Trinity-Mini's (afmoe) MLP down projection, its input at most
0.06 a value, gave one row 22% off the CPU's and MMQ's (which multiply in f32), and its replies fell into blank
lines after a dozen tokens (2026-12-17, RTX 5090).

This adds instances of mmvq's two kernels whose Q4_1 and Q5_1 dots multiply the halves in f32, launched when
MEMDOORLLM_GGML_VECDOT_F32=1 is in the environment at the launch (the engine sets it for a model with no family);
otherwise the launches and kernels are upstream's. Always in f32, Qwen4-35B-A3B lost 1% at one stream and 6% at 8
(170.6, 176.7 against 172.2, 177.6 tok/s; 603.6, 629.8 against 638.9, 672.2); taken in f32 only where the half
product was subnormal, a branch on each product, 24% and 20%; a branch on a __constant__ flag, off, 2-4%
(171.4, 173.3 against 175.8, 180.3; 653.2, 671.1 against 668.7, 699.9). Idempotent."""
import pathlib, re, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "// memdoorllm: vecdot-subnormal"


def fail(what):
    sys.exit("vecdot-subnormal: " + what)


v = src / "vecdotq.cuh"
s = v.read_text()
if MARK not in s:
    for q in ("4", "5"):
        # The impl takes a flag: its half product in f32 when set.
        head = f"template <int vdr> static __device__ __forceinline__ float vec_dot_q{q}_1_q8_1_impl("
        if s.count(head) != 1:
            fail(f"vec_dot_q{q}_1_q8_1_impl not found once")
        s = s.replace(head, f"template <int vdr, bool f32 = false> static __device__ __forceinline__ float vec_dot_q{q}_1_q8_1_impl(")
        prod = f"    const float2 tmp = __half22float2(__hmul2(dm{q}, ds8));\n"
        if s.count(prod) != 1:
            fail(f"the half product of q{q}_1 not found once")
        s = s.replace(prod, f"""    {MARK}
    float2 tmp;
    if constexpr (f32) {{
        const float2 af_ = __half22float2(dm{q});
        const float2 bf_ = __half22float2(ds8);
        tmp = make_float2(af_.x * bf_.x, af_.y * bf_.y);
    }} else {{
        tmp = __half22float2(__hmul2(dm{q}, ds8));
    }}
""")
        # A twin of mmvq's dot that calls it with the flag set.
        m = re.search(r"static __device__ __forceinline__ float vec_dot_q%s_1_q8_1\(\n.*?\n}\n" % q, s, re.S)
        if not m:
            fail(f"vec_dot_q{q}_1_q8_1 not found")
        twin = m.group(0).replace(f"vec_dot_q{q}_1_q8_1(", f"vec_dot_q{q}_1_q8_1_f32(", 1)
        call = f"vec_dot_q{q}_1_q8_1_impl<VDR_Q{q}_1_Q8_1_MMVQ>("
        if twin.count(call) != 1:
            fail(f"vec_dot_q{q}_1_q8_1's call of its impl not found once")
        twin = twin.replace(call, f"vec_dot_q{q}_1_q8_1_impl<VDR_Q{q}_1_Q8_1_MMVQ, true>(")
        s = s[:m.end()] + f"\n{MARK}\n" + twin + s[m.end():]
    v.write_text(s)

q = src / "mmvq.cu"
s = q.read_text()
if MARK not in s:
    # The dot a kernel instance uses: the f32 twins for vf32.
    s, n = re.subn(r"static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda\(ggml_type type\)",
                   "static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type, bool vf32 = false)", s)
    if n != 1:
        fail("get_vec_dot_q_cuda not found once")
    for t in ("4", "5"):
        case = f"case GGML_TYPE_Q{t}_1:    return vec_dot_q{t}_1_q8_1;"
        if s.count(case) != 1:
            fail(f"get_vec_dot_q_cuda's Q{t}_1 not found once")
        s = s.replace(case, f"case GGML_TYPE_Q{t}_1:    return vf32 ? vec_dot_q{t}_1_q8_1_f32 : vec_dot_q{t}_1_q8_1; {MARK}")
    s, n = re.subn(r"(template <[^>]*?)>(\n(?:__launch_bounds__[^\n]*\n)?static __global__ void mul_mat_vec_q(?:_moe)?\()",
                   r"\1, bool vf32 = false>\2", s)
    if n != 2:
        fail("expected mmvq's two kernels, found %d" % n)
    s, n = re.subn(r"get_vec_dot_q_cuda\(type\)", "get_vec_dot_q_cuda(type, vf32)", s)
    if n != 2:
        fail("expected two dots picked in the kernels, found %d" % n)

    # Each launch: the f32 instance first, for Q4_1 and Q5_1 when the environment asks.
    launch = re.compile(r"( *)ggml_cuda_kernel_launch\((mul_mat_vec_q(?:_moe)?<[^>]*)>, launch_params,(.*?)\);\n", re.S)

    def f32_first(m):
        ind, kern, rest = m.group(1), m.group(2), m.group(3)
        return (f"{ind}if constexpr (type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_1) {{ {MARK}\n"
                f"{ind}    if (memdoorllm_vecdot_f32()) {{\n"
                f"{ind}        ggml_cuda_kernel_launch({kern}, true>, launch_params,{rest});\n"
                f"{ind}        return;\n"
                f"{ind}    }}\n"
                f"{ind}}}\n" + m.group(0))

    s, n = launch.subn(f32_first, s)
    if n != 4:
        fail("expected four kernel launches, found %d" % n)
    # Each launch ends its branch or its function: the return skips only upstream's launch.
    for m in re.finditer(r"memdoorllm_vecdot_f32\(\)\) \{\n.*?return;\n *\}\n *\}\n *ggml_cuda_kernel_launch\(.*?\);\n\s*(\S+)", s, re.S):
        if m.group(1) not in ("return;", "}"):
            fail("a launch is followed by " + m.group(1))

    inc = '#include "vecdotq.cuh"\n'
    if s.count(inc) != 1:
        fail("mmvq.cu's include of vecdotq.cuh not found once")
    s = s.replace(inc, inc + f"""
{MARK}: whether MEMDOORLLM_GGML_VECDOT_F32=1 asks for the Q4_1 and Q5_1 scales' products in f32.
static bool memdoorllm_vecdot_f32() {{
    const char * e = getenv("MEMDOORLLM_GGML_VECDOT_F32");
    return e != nullptr && e[0] == '1';
}}
""")
    q.write_text(s)
