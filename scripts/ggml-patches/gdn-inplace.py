#!/usr/bin/env python3
"""gdn-inplace.py LLAMA_SRC_DIR: ggml-cuda's GATED_DELTA_NET writes its new state into its state input when
the node's op_params[0] is 1, instead of after the outputs in dst. A recorded decode step reads its carried
states and wrote the new ones to dst, then copied them back: 3.0 GB a step of the 27B at 20 rows on an
RTX 5090 (48 copies of 62.9 MB, 4 ms of 41). Each warp reads its column of the state before it writes it,
and no other warp reads that column, so the state can be written in place. op_params[0] 0, the default,
leaves the op as it was. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/gated_delta_net.cu"
s = p.read_text()
MARK = "// memdoorllm: gdn-inplace"
if MARK in s:
    sys.exit(0)

def edit(old, new, count=1):
    global s
    if s.count(old) < count:
        sys.exit(f"gdn-inplace: not found: {old[:80]!r}")
    s = s.replace(old, new, count)

# The kernel takes where to write the state; dst keeps the outputs.
edit('''                                     const float * curr_state,
                                     float *       dst,''', '''                                     const float * curr_state,
                                     float *       dst,
                                     float *       state_out,''')
edit('''    float *       state            = dst + attn_score_elems;''',
     '''    float *       state            = state_out ? state_out : dst + attn_score_elems; ''' + MARK)
# The launcher passes it on.
edit('''        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d,''', '''        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_out,''')
edit('''q_d, k_d, v_d, g_d, b_d, s_d, dst_d, H,''', '''q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out, H,''', count=4)
s = s.replace('''q_d, k_d, v_d, g_d, b_d, s_d, dst_d, H,''', '''q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out, H,''')
# The op: op_params[0] == 1 writes into the state input.
edit('''    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;''', '''    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;
    float *       state_out = ggml_get_op_params_i32(dst, 0) == 1 ? (float *) src_state->data : nullptr;''')
edit('''launch_gated_delta_net<true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,''', '''launch_gated_delta_net<true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out,''')
edit('''launch_gated_delta_net<false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d,''', '''launch_gated_delta_net<false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_out,''')
p.write_text(s)
print("gdn-inplace: patched", p)
