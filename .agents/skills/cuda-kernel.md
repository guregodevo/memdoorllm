---
name: cuda-kernel
description: How memdoorllm adds a CUDA kernel of its own to ggml - port a design from vLLM or llama.cpp, a patch script that adds a TOP_K mode, the marker and the Go node, the tests against the old path and an f64 sum, and the latency lessons that made decode kernels fast
user-invocable: true
disable-model-invocation: false
---

# A CUDA kernel of our own in ggml

memdoorllm patches ggml-cuda with scripts in `scripts/ggml-patches/` (playbook 6.1, 6.2). A new kernel rides on a node ggml already has, switched by its `op_params`, so an unpatched library or the CPU runs the old graph. Measure it with the `perf-ab` skill.

## Before writing

| Step | How |
|---|---|
| Price it | trace a step (`scripts/bench/trace.sh`, `excl.py`): the kernels it replaces, their exclusive time a step and their launches. The gain is at most their share |
| Find a design | read vLLM's kernel for the same block (`~/Dev/vllm`), llama.cpp's graph and ggml-cuda's `fusion.cu` (playbook 6.16). Port; do not invent |
| Check upstream patches | Ollama's vendored ggml (last in v0.34.2-rc0) carried no decode kernels for this; llama.cpp's master may |
| Generality | model-specific parts are options: a template parameter (query heads a key head), a source that may be null (a bias), an op_param (splits). The 27B or the next model reuses it |

## The patch script

| Part | Rule |
|---|---|
| File | `scripts/ggml-patches/NAME.py LLAMA_SRC_DIR`: a docstring that says what it replaces, its sources and op_params, the measurement, the switch; a `MARK` comment so a second run exits; `edit(old, new)` that fails unless `old` is found once |
| Order | scripts run in name order; one that needs another's edit sorts after it (`depth-mix-split` after `depth-mix-rows`) |
| Host node | `GGML_OP_TOP_K` with `op_params[1]` = the mode, in `top-k.cu`'s `ggml_cuda_op_top_k`. Modes taken: 1–8 earlier patches, 9 `kv-write`, 10 `cell-attn`; the next is 11 |
| Sources | `dst->src[0..9]`; any may be a view: pass strides (`nb`) to the kernel and assert the layout it needs |
| Scratch | `ggml_cuda_pool_alloc<T>` in the launch, sized from the shapes |
| Marker | `extern "C" __attribute__((visibility("default"))) int memdoorllm_NAME_v1(void) { return 1; }` |
| A switch read in C | `static const bool on = getenv(...)` once, for a change inside ggml's own dispatch (`depth-mix-split`) |
| Include | what the kernel uses (`convert.cuh` for `ggml_cuda_cast`) |

## The Go side

| Part | Rule |
|---|---|
| Marker | `ggml/convupdate.go`: a C function calling `memdoorllm_conv_update_marker("memdoorllm_NAME_v1")`, a `sync.OnceValue`, and `func (b *Backend) NAMEPatched() bool { return !b.cpu && marker() }` |
| Node | `nd := C.ggml_top_k(ctx, x, k)` with `x` of the output's shape and `k` its first dim; `nd._type = C.GGML_TYPE_F32` for f32 out; `nd.op_params[1] = MODE`; floats by `*(*C.float)(unsafe.Pointer(&nd.op_params[i]))`; `nd.src[i] = ...` |
| Fallback | the builder returns nil when off, unpatched, or a shape it does not take; the caller keeps the old graph |
| Held results | a fused node removes the nodes it replaces only if nothing holds their results: keep alive what they read, not the nodes (playbook 4.97) |
| Switch | `MEMDOORLLM_GGML_NAME` read per graph build; on by default in `defaults.go` once measured |

## Tests

| Test | Rule |
|---|---|
| Against the old path | the same inputs through the switch off and on (`t.Setenv`); a tolerance taken from the old path's own error, stated in the comment |
| Against f64 | with the parts the reference cannot do set to zero (no bias): shows which path rounds. cell-attn 2e-8, flash attention 2.5e-4 |
| The path ran | an atomic counter in the fused path, asserted to move |
| Inputs | realistic shapes (Inkling: 24 query heads, 8 key heads, D 128), cells in no order, rows hiding their last slots |
| Timing in the test | `CELLATTN_TIME=1`-style: many calls in one graph, `runtime.KeepAlive` on the results, one read back. The step's trace is the measurement that counts |

## What made decode kernels fast

| Lesson | Measured |
|---|---|
| A slot loop is bound by its loads' latency: issue many slots' loads before using any. Masked slots read a valid row and drop it, so the loads need no branch | cell-attn values 8 rows in flight: 1.22 → 0.94 ms a step |
| Keys read by a group of lanes a slot (vLLM's thread group), not a lane a slot: contiguous reads; a lane holds its slice of the query in registers | 1.26 → 1.22 ms; small alone |
| Splits by measurement, with a floor | 12 rows: 4 splits 0.94 ms, 8 1.36, 16 1.92; 40 rows: 2 splits −1.1% on a burst, 3 level |
| Make a small table in the kernel from its inputs, not for every bin | the relative bias from a 17-value projection row a slot: the 0.195 ms table kernel gone |
| A grid of fewer blocks than multiprocessors is bound by one SM's bandwidth: split the row across blocks | depth mix 12 blocks: 0.601 → 0.472 ms a step in two kernels |
| A vector kernel with more columns a launch can be slower than one-column batches | f32 weights at 4 and 8 rows: −3.7%, −3.2% |
| Sums in f32 change greedy replies | read them: they must be sound, not equal |

## Landing

The `perf-ab` skill's "Landing a gain": default on, finding, playbook row, flags row, PR tables, then the comparison with vLLM.
