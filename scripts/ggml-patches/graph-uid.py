#!/usr/bin/env python3
"""graph-uid.py LLAMA_SRC_DIR: ggml-cuda exports memdoorllm_graph_uid_v1(cgraph), which gives a graph a uid
of its own when it has none. ggml-cuda runs a graph computed again as a CUDA graph, and before each launch
compares every node's properties with the capture's (ggml_cuda_graph_update_required: a copy and a memcmp
of each node), unless the graph has a uid and it is the capture's: llama.cpp's scheduler sets one, a graph
built with ggml_new_graph_custom and computed with ggml_backend_graph_compute has none. A recorded decode
step of Inkling 2 Mini is 8,960 to 9,672 nodes: the comparison was 0.45 ms of each step on an RTX 5090
host, 7% of a one-row step (2026-12-12). The uid is for a graph whose nodes do not change between two
computes; the caller says so by asking. uids start at 2^40, apart from ggml's own counter. Idempotent."""
import pathlib, sys

p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda/ggml-cuda.cu"
s = p.read_text()
MARK = "// memdoorllm: graph-uid"
if MARK in s:
    sys.exit(0)
if "cgraph->uid == graph->uid" not in s:
    sys.exit("graph-uid: ggml-cuda.cu does not skip the property check by uid")

p.write_text(s + "\n" + MARK + '''
extern "C" __attribute__((visibility("default"))) int memdoorllm_graph_uid_v1(struct ggml_cgraph * cgraph) {
    static std::atomic<uint64_t> next{(uint64_t) 1 << 40};
    if (cgraph != nullptr && cgraph->uid == 0) {
        cgraph->uid = next.fetch_add(1);
    }
    return 1;
}
''')
