# How it works

memdoorllm runs open-weight AI models on your own hardware. It loads trained
weights, processes a prompt and generates a reply. It is an inference engine,
not a model or a training framework.

Use it as an **OpenAI-compatible HTTP server** for existing clients and coding
agents, or as a **Go library** that runs a model inside your application without
a separate server. No Python runtime is required.

## How does it work?

Think of a model as a pipeline of reusable components, not a separate program
for every model name:

1. **Read the model.** `config.json` gives settings such as layer sizes and
   attention types. The saved weight arrays (tensors) supply the parameters and
   help identify the components. Together they describe how data flows through
   the model: its computation graph.
2. **Assemble known components.** The [block library](../blocks/blocks.go) provides
   attention, feed-forward layers, expert routing and other operations. A new
   combination of supported blocks can run without a model-specific forward
   implementation (the computation that predicts the next token). Muse Glimmer
   30B is a measured example. Genuinely new operations still need code; unknown
   config settings that could change the computation are rejected.
3. **Run conversations together.** Batching lets a next-token step share reads
   of the same model weights across several requests.
4. **Record repeated GPU work.** A CUDA graph records GPU operations and replays
   them, reducing the CPU overhead of launching them one by one. This execution
   graph is different from the model's computation graph in step 1.
5. **Use fast kernels where they fit.** Kernels implement individual operations.
   Some use NVIDIA Tensor Cores, hardware specialized for matrix multiplication.
   For example, prompt-processing gated-delta-net kernels can use chunked BF16
   tensor-core arithmetic, with high and low terms to improve numerical accuracy.

The model code uses one tensor interface: MLX runs it on Apple silicon, ggml
provides CUDA, Metal and CPU kernels, and a pure-Go backend runs without cgo.
Some GPU kernels are compiled and tuned at runtime (JIT), so the first warm-up
can be slow. The [benchmark results](benchmarks.md) measure performance after
warm-up.

## Why this design?

The goal is reusable model support and efficient local serving, without adding
a separate execution engine for every model release.

| Problem | Design choice | Why it helps |
|---|---|---|
| New models combine many familiar operations | Describe the model from config and tensors; reuse blocks | Supported combinations need no new model-specific forward code |
| Conversations repeatedly read the same large weights | Batch next-token steps | Share weight reads and increase total tokens per second |
| Launching many small GPU operations costs CPU time | Replay CUDA graphs | Reduce repeated launch overhead |
| Matrix arithmetic can dominate GPU work | Use suitable tensor-core kernels | Run supported arithmetic on specialized hardware |
| An application needs inference without another service | Embed the Go library | Keep model execution in the application's process |

These choices target different bottlenecks: a config file alone does not make
inference faster, and not every operation runs on Tensor Cores. Choose against
your model and workload. More total tokens per second does not necessarily mean
a faster first reply; check time to first token, memory and cold-start time too.
The [measurements](benchmarks.md) show both wins and remaining gaps.

## Backends

The model code is written against one tensor interface (`engine.Backend`,
about fifty ops). A backend is an implementation of it. More: [backends.md](backends.md).

| Flavor | Backend | Where | How |
|---|---|---|---|
| memdoorllm | MLX | Apple Silicon | the default build (`make build`) |
| memdoorllm-cuda | ggml, llama.cpp's tensor library: CUDA, Metal or CPU kernels | Linux with an NVIDIA GPU; also Metal and CPU on a Mac | `-tags ggml` (`MEMDOORLLM_BACKEND=ggml` on a Mac; the default on Linux), `MEMDOORLLM_GGML_DEVICE=gpu` |
| memdoorllm-cpu | pure Go | anywhere | `CGO_ENABLED=0`, or `MEMDOORLLM_BACKEND=cpu` |
