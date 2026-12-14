#!/usr/bin/env python3
"""depth-mix-wide.py LLAMA_SRC_DIR: ggml-cuda's depth mix (depth_mix_f32) takes one block of 192 threads per (query,
token). A decode step of a few rows is 12 to 48 blocks on a card of many more SMs: each block walks its rows twice,
3 float4 loads a thread a pass at 2,304 floats, the block reduction between. Where the grid is smaller than the SMs
and the rows take float4 loads, the block is 576 threads: one load a thread a pass up to 2,304 floats. The same
sums, in another order across threads. MEMDOORLLM_GGML_DEPTH_MIX_WIDE=0 keeps 192. Idempotent."""
import pathlib, sys

MARK = "// memdoorllm: depth-mix-wide"
p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/inkling2.cu"
s = p.read_text()
if MARK in s:
    sys.exit(0)


def once(old, new, what):
    global s
    if s.count(old) != 1:
        sys.exit("depth-mix-wide: %s was not found once" % what)
    s = s.replace(old, new)


once('''    const int  block_size = 192;
    const dim3 grid(Q, T, 1);
''', '''    const dim3 grid(Q, T, 1);
''', "the block size")
once('''    auto kernel = use_vec4 ? depth_mix_f32<block_size, 4> : depth_mix_f32<block_size, 1>;

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());''',
'''    ''' + MARK + '''
    static const bool wide_on = [] {
        const char * e = getenv("MEMDOORLLM_GGML_DEPTH_MIX_WIDE");
        return e == nullptr || e[0] != '0';
    }();
    const bool wide = wide_on && use_vec4 && Q*T < ggml_cuda_info().devices[ctx.device].nsm;
    const int  block_size = wide ? 576 : 192;
    auto kernel = wide ? depth_mix_f32<576, 4> : use_vec4 ? depth_mix_f32<192, 4> : depth_mix_f32<192, 1>;

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());''', "the kernel choice")
p.write_text(s)
print("depth-mix-wide: patched", p)
