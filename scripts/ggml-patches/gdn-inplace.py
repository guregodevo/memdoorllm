#!/usr/bin/env python3
"""gdn-inplace.py LLAMA_SRC_DIR: ggml-cuda's GATED_DELTA_NET writes its new state into its state input when
the node's op_params[8] is 1, instead of after the outputs in dst. A recorded decode step reads its carried
states and wrote the new ones to dst, then copied them back: 3.0 GB a step of the 27B at 20 rows on an
RTX 5090 (48 copies of 62.9 MB, 4 ms of 41). Each thread reads its elements of the state before it writes
them, and no other thread reads them (upstream runs its chunked kernel in place the same way after a replay),
so the state can be written in place. Upstream's op params 0-2 are the snapshot count, the pending tokens and
keep; slot 8 is clear of them. op_params[8] 0, the default, leaves the op as it was. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/gated_delta_net.cu"
s = p.read_text()
MARK = "// memdoorllm: gdn-inplace"
if MARK in s:
    sys.exit(0)
old = '''    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }
'''
if s.count(old) != 1:
    sys.exit(f"gdn-inplace: not found once: {old[:80]!r}")
s = s.replace(old, old + '''    if (cache == nullptr && K == 1 && ggml_get_op_params_i32(dst, 8) == 1) { ''' + MARK + '''
        state_d = (float *) src_state->data;
    }
''')
p.write_text(s)
print("gdn-inplace: patched", p)
