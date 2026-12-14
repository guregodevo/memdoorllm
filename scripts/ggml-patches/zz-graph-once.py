#!/usr/bin/env python3
"""zz-graph-once.py LLAMA_SRC_DIR: MEMDOORLLM_GGML_GRAPH_ONCE=1 captures a graph as a CUDA graph the first time
it runs, and updates the one kept under its key when its properties changed, instead of running it a kernel at
a time until it ran twice unchanged. A trial. Idempotent."""
import pathlib, sys

f = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/ggml-cuda.cu"
s = f.read_text()
MARK = "MEMDOORLLM_GGML_GRAPH_ONCE"
if MARK in s:
    sys.exit(0)
old = """            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {"""
new = """            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);
            static const bool once = getenv("MEMDOORLLM_GGML_GRAPH_ONCE") != nullptr && getenv("MEMDOORLLM_GGML_GRAPH_ONCE")[0] == '1';

            if (once) {
                graph->warmup_complete = true;
                use_cuda_graph = true;
                cuda_graph_update_required = properties_changed || graph->instances.empty();
            } else if (!graph->warmup_complete) {"""
if s.count(old) != 1:
    sys.exit("zz-graph-once: the warm-up check not found once")
f.write_text(s.replace(old, new))
print("zz-graph-once: patched", file=sys.stderr)
