#!/usr/bin/env python3
"""pool-log.py LLAMA_SRC_DIR: ggml-cuda's pool of temporaries (the VMM pool, a stack that maps more physical memory
with cuMemCreate when a request does not fit and never gives it back) prints, when GGML_CUDA_POOL_LOG is in the
environment, each time it grows: by how much, to what, for what request, and the node being computed then (its
op, name and shape). At 40 streams of Qwen3.8-27B on an RTX 5090 the pool held 3,969 MiB after a burst, outside
memdoorllm's buffers, and the device ran out of memory (performance.md finding 382): this says which ops grew it.
Off, the cost is one test of a cached flag a growth and one store a node. Idempotent."""
import pathlib, sys

src = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda"
MARK = "// memdoorllm: pool-log"


def fail(what):
    sys.exit("pool-log: " + what)


f = src / "ggml-cuda.cu"
s = f.read_text()
if MARK not in s:
    head = "struct ggml_cuda_pool_vmm : public ggml_cuda_pool {"
    if s.count(head) != 1:
        fail("ggml_cuda_pool_vmm not found once")
    s = s.replace(head, f"""{MARK}
static thread_local const ggml_tensor * mdl_pool_node = nullptr;
static bool mdl_pool_log() {{
    static const bool on = getenv("GGML_CUDA_POOL_LOG") != nullptr;
    return on;
}}

""" + head)
    create = "            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));\n"
    if s.count(create) != 1:
        fail("the VMM pool's cuMemCreate not found once")
    s = s.replace(create, f"""            {MARK}
            if (mdl_pool_log()) {{
                const ggml_tensor * n_ = mdl_pool_node;
                fprintf(stderr, "ggml-cuda pool grows by %.1f MiB to %.1f MiB for %.1f MiB (%.1f in use): %s %s [%lld %lld %lld %lld] src0 %s\\n",
                    reserve_size / 1048576.0, (pool_size + reserve_size) / 1048576.0, size / 1048576.0, pool_used / 1048576.0,
                    n_ ? ggml_op_desc(n_) : "-", n_ ? n_->name : "-",
                    n_ ? (long long) n_->ne[0] : 0LL, n_ ? (long long) n_->ne[1] : 0LL, n_ ? (long long) n_->ne[2] : 0LL, n_ ? (long long) n_->ne[3] : 0LL,
                    n_ && n_->src[0] ? ggml_type_name(n_->src[0]->type) : "-");
            }}
""" + create)
    fwd = "static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {\n"
    if s.count(fwd) != 1:
        fail("ggml_cuda_compute_forward not found once")
    s = s.replace(fwd, fwd + f"    mdl_pool_node = dst; {MARK}\n")
    f.write_text(s)
