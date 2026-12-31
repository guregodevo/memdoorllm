<div align="center">
  <h1>memdoorllm</h1>
  <p><strong>Local inference for open-weight models, in Go.</strong><br>An OpenAI-compatible server and a library: MLX on Apple silicon, ggml on Linux and NVIDIA GPUs, pure Go anywhere. One binary, no Python.</p>
  <p>
    <a href="https://github.com/guregodevo/memdoorllm/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/tag/guregodevo/memdoorllm?sort=semver&label=release"></a>
    <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
    <a href="https://github.com/guregodevo/memdoorllm/actions/workflows/release.yml"><img alt="Release build" src="https://github.com/guregodevo/memdoorllm/actions/workflows/release.yml/badge.svg"></a>
    <img alt="Go" src="https://img.shields.io/github/go-mod/go-version/guregodevo/memdoorllm">
    <img alt="Platforms" src="https://img.shields.io/badge/macOS%20(Apple%20silicon)%20%C2%B7%20Linux%20amd64%20%C2%B7%20arm64-lightgrey">
  </p>
</div>

## What is memdoorllm?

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
2. **Assemble known components.** The [block library](blocks/blocks.go) provides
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
can be slow. The benchmark results below measure performance after warm-up.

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
The measurements below show both wins and remaining gaps.

## Quick start

Linux (amd64, arm64) and macOS (Apple silicon), into `~/.local/bin`, sha256
checked. On a Mac the MLX libraries go to `~/.local/lib/memdoorllm`.

```bash
curl -fsSL https://github.com/guregodevo/memdoorllm/releases/latest/download/install.sh | sh
memdoorllm pull      # the mlx-community model that fits this machine's RAM and disk
memdoorllm serve     # http://127.0.0.1:8090/v1
```

```bash
curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3-8B-4bit", "messages": [{"role": "user", "content": "2+3?"}]}'
```

Linux amd64 with an NVIDIA GPU: `MEMDOORLLM_CUDA=1` takes the build with ggml's
CUDA kernels, so nothing is compiled on the host. The ggml libraries go to
`~/.local/lib/memdoorllm`.

```bash
curl -fsSL https://github.com/guregodevo/memdoorllm/releases/latest/download/install.sh | MEMDOORLLM_CUDA=1 sh
memdoorllm serve
```

memdoorllm takes the GPU when the CUDA library finds one (`MEMDOORLLM_GGML_DEVICE=cpu`
keeps the CPU), and works out the rest when the model opens: the streams from
the memory left beside the weights, the fast paths from the model's
architecture. It prints what it chose.

More: the CUDA build, `start`, `stop`, `status`, `upgrade` in [docs/install.md](docs/install.md).

## Where it is good

- **Coding agents on one GPU.** On an RTX 5090 it led vLLM on one stream and
  on a burst of 40 for all three models measured, and on every load measured
  for Muse Glimmer 30B.
- **A team on one system prompt.** Conversations that begin alike hold one copy
  of that beginning in GPU memory. 7 agents on a 9,000-word prompt went from
  147 to 206 tokens a second on an RTX 3090
  ([how](docs/serve.md#agents-that-share-a-prompt)).
- **Large models on small machines.** N-gram tables are read from the host
  and MoE experts from RAM or disk when the GPU cannot hold them: Qwen4-35B-A3B
  runs on a 32 GB card, Inkling 2 Mini on a host with less memory than the model.
- **New models without new code.** The block library reads a model's layers
  from its config and tensors: Muse Glimmer 30B runs with no code of its own.
- **One binary, anywhere.** MLX on a Mac, ggml (CUDA, Metal, CPU) on Linux,
  pure Go anywhere; a Go module in your process; installs without root.
- **Decisions.** `POST /v1/systemone` answers yes/no, choice and score questions
  from one prefill ([docs/decisions.md](docs/decisions.md)).

Where it is behind: many short requests at once and steady arrivals. With 64
prompts in flight vLLM produced 2.3× more tokens a second (Inkling 2 Mini,
RTX 5090); on 40 short prompts and arrivals one a second memdoorllm was at
89–94% of vLLM.

## Measured

4-bit weights, one host, one server at a time. Versions, commands and every
other row: [docs/benchmarks.md](docs/benchmarks.md).

| | memdoorllm | Next to |
|---|---|---|
| Muse Glimmer 30B, RTX 5090: one stream | 78.0 tok/s | vLLM 0.34.0: 63.4 |
| Muse Glimmer 30B, RTX 5090: a burst of 40 | 903.7 tok/s | vLLM 0.34.0: 706.8 |
| Muse Glimmer 30B, RTX 5090: 8 agents | 424.1 tok/s | vLLM 0.34.0: 413.1 |
| Qwen3.8-27B, RTX 5090: 8 coding agents, calls in 300 s | 144–149 | vLLM 0.34.0: 80–83 |
| Inkling 2 Mini, RTX 5090: one stream | 199.0 tok/s | vLLM 0.34.1rc0: 171.2 |
| Inkling 2 Mini, RTX 5090: 64 short prompts at once | 1,083.9 tok/s | vLLM 0.34.1rc0: 2,453.3 |
| Qwen4-35B-A3B, RTX 3090: 7 agents on one 9,000-word prompt | 206 tok/s | memdoorllm with a copy each: 147 |
| Qwen3.8-27B, A100: one stream | 55.2 tok/s | llama.cpp: 51.2 |
| Qwen3-8B, M4 Mac 16 GB: decode | 22.8 tok/s | llama.cpp: 19.9, Ollama: 20.3 |

Where llama.cpp, Ollama or vLLM is the better choice: [docs/benchmarks.md](docs/benchmarks.md#when-to-use-something-else).

## Where it is going

Open models are moving to large sparse MoE "flash" models: hundreds of
billions of parameters, about 10–20B active a token, a new release every few
weeks. memdoorllm's aim is to run them for a team on one machine.

| Next | Why |
|---|---|
| Flash models on one GPU, with lookup tables and cold experts in host RAM | a few sessions read few experts a step, so RAM holds the rest at little cost |
| One model across several GPUs in one machine ([#448](https://github.com/guregodevo/memdoorllm/issues/448)) | the same models at 4-bit for many sessions |
| A new model on the day it ships ([#447](https://github.com/guregodevo/memdoorllm/issues/447)) | one GGUF in, an engine for this GPU out |
| Many short requests at once | close the gap with vLLM |

## Models

Weights are MLX safetensors from `huggingface.co/mlx-community`, kept in
`~/.cache/huggingface/hub` (`$HF_HOME/hub`, or `HF_HUB_CACHE` when set).
`memdoorllm pull` checks the free space first: a model the disk cannot hold is
refused before the download, and with no name it takes the largest RAM tier
that fits the disk. `memdoorllm list` shows the installed models and whether each
fits.

| Family | Package |
|---|---|
| Qwen2.5, Qwen3, Llama; Qwen3 MoE | `qwen` |
| Qwen3.5 hybrid (0.8B, 9B, Qwen3.8-27B); its finetunes, any publisher (Marlin-4B) | `qwen35` |
| Qwen4-35B-A3B, on a 32 GB card | `qwen4` |
| Gemma 2 | `blocks`, run by `qwen35` |
| Muse Glimmer 30B, from its config | `blocks`, run by `qwen35` |
| Inkling 2 Mini, text and images | `inkling2` |
| Whisper, BGE embeddings, a reranker (from Go) | `whisper`, `bge`, `reranker` |

## Docs

| Page | What is in it |
|---|---|
| [Install and run](docs/install.md) | the installer, the CUDA build, `start`, `stop`, `restart`, `status`, `upgrade`, how a server stops |
| [Serve](docs/serve.md) | the OpenAI endpoints, tools, thinking, many requests on one GPU, `/metrics` |
| [Decisions](docs/decisions.md) | `POST /v1/systemone`: yes/no, choice and score questions answered from one prefill |
| [Grants](docs/grants.md) | memdoorllm behind an endpoint that holds the API keys, and usage reports |
| [Weight edits and evals](docs/weight-edits.md) | `serve --edit`, `memdoorllm eval`, `memdoorllm weights` |
| [As a library](docs/library.md) | `llm.Open`, `Chat`, the packages |
| [Backends](docs/backends.md) | MLX, ggml and pure Go; how ggml is built and how it repacks MLX's 4-bit weights |
| [Build from source](docs/build.md) | macOS with MLX, Linux with ggml, pure Go |
| [Benchmarks](docs/benchmarks.md) | every comparison with Ollama, llama.cpp and vLLM |
| [Flags](docs/flags.md) | every `MEMDOORLLM_*` setting, its default and what it measured |
| [Performance findings](docs/performance.md) | the numbered findings behind the defaults |
| [Playbook](docs/playbook/README.md) | what the experiments taught, as principles |
| [Architecture notes](docs/architecture) | large models on small RAM, the accelerator abstraction, MoE offload |
| [Model editing](docs/edit/README.md) | the protocol, cases and ledger of weight-edit runs |

## Backends

The model code is written against one tensor interface (`engine.Backend`,
about fifty ops). A backend is an implementation of it.

| Flavor | Backend | Where | How |
|---|---|---|---|
| memdoorllm | MLX | Apple Silicon | the default build (`make build`) |
| memdoorllm-cuda | ggml, llama.cpp's tensor library: CUDA, Metal or CPU kernels | Linux with an NVIDIA GPU; also Metal and CPU on a Mac | `-tags ggml` (`MEMDOORLLM_BACKEND=ggml` on a Mac; the default on Linux), `MEMDOORLLM_GGML_DEVICE=gpu` |
| memdoorllm-cpu | pure Go | anywhere | `CGO_ENABLED=0`, or `MEMDOORLLM_BACKEND=cpu` |

## Used by

[Memdoor](https://memdoor.ai), the terminal coding agent, connects to a running
`memdoorllm serve` with `memdoor connect local --base http://localhost:8090/v1`,
as chat provider and as decision model. A Go program that imports memdoorllm as a library
builds as described in [docs/build.md](docs/build.md).

## License

[Apache 2.0](LICENSE).
