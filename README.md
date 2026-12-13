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

## Measured

Each row is one host, one server at a time, 4-bit weights. Every row, the versions and the commands are in [docs/benchmarks.md](docs/benchmarks.md).

| | memdoorllm | Next to |
|---|---:|---:|
| Qwen3-8B, M4 Mac 16 GB: decode | 22.8 tok/s | llama.cpp 19.9, Ollama 20.3 tok/s |
| Qwen3-8B, M4 Mac 16 GB: prefill 9,000 tokens | 195.0 tok/s | llama.cpp 174.4, Ollama 154.5 tok/s |
| Qwen3.8-27B, NVIDIA A100: decode | 55.2 tok/s | llama.cpp 51.2 tok/s |
| Qwen3.8-27B, RTX 5090: 20 streams, 1,024 tokens out | 644.9 / 648.6 tok/s | llama.cpp 508.1 / 506.3 tok/s |
| Qwen3.8-27B, RTX 5090: 8 coding agents, 300 s, calls (v0.1.30) | 144, 149, 149 | vLLM 0.34.0: 80, 80, 83 |
| Qwen3.8-27B, RTX 5090: 20 streams, 1,024 tokens out (v0.1.30) | 707.0 tok/s | vLLM 0.34.0: 776.4 tok/s |
| Qwen3.8-27B, RTX 5090: one stream (v0.1.30) | 78.0 tok/s | vLLM 0.34.0: 75.7 tok/s |
| Inkling 2 Mini, RTX 5090: one stream, 1,100 in, 512 out (main 2e56383) | 163.8 / 164.4 tok/s | vLLM 0.34.1rc0: 171.1 / 171.2 tok/s |
| Inkling 2 Mini, RTX 5090: 4 streams (main 2e56383) | 402.9 / 403.7 tok/s | vLLM 0.34.1rc0: 342.6 / 442.1 tok/s |
| Inkling 2 Mini, RTX 5090: a burst of 40, 1,100 in, 512 out (main 2e56383) | **1,159.4 / 1,156.4 tok/s**, first token median 5.20 / 5.20 s, last 5.21 / 5.21 s | vLLM 0.34.1rc0: 1,151.6 / 1,153.2 tok/s, 1.49 / 1.48 s, last 12.22 / 12.30 s |
| Inkling 2 Mini, RTX 5090: 20 requests one a second (main 2e56383) | 406.6 / 406.5 tok/s | vLLM 0.34.1rc0: 445.1 / 445.2 tok/s |
| Inkling 2 Mini, RTX 5090: 8 agents, 6 turns of 96 tokens (main 2e56383) | 525.9 / 517.3 tok/s | vLLM 0.34.1rc0: 739.0 / 742.3 tok/s |
| Inkling 2 Mini, RTX 5090: 64 prompts of 100 tokens, 500 out, `MEMDOORLLM_PARALLEL=64` (main b59e18d) | 1,083.9 / 1,021.2 tok/s | vLLM 0.34.1rc0: 2,453.3 tok/s |

The Inkling 2 rows are main 2e56383 next to vLLM on one host, alternated, on 2026-12-13 (two rounds each, vLLM's compile cache warm); the 64-prompt row is main b59e18d on 2026-12-10 ([benchmarks](docs/benchmarks.md), findings 198, 293). The burst of 40 is ahead in both rounds, by 0.3 to 0.7%, inside the range of vLLM's runs that day, at its top. memdoorllm is at 96% of vLLM on one stream, 91% on 4 streams (vLLM's second round; its first read 342.6), 91% on arrivals one a second, 78–81% on a burst of 8, 77–79% on 12 short prompts, 78–79% on 40 short prompts and 70–71% with 8 agents. Earlier that day (main 8277d1d, before a conversation that goes on was read where its keys and values are) it was at 55–56% with 8 agents. memdoorllm draws from the 40 most likely tokens by default and vLLM from the whole vocabulary. Both keep keys and values in blocks a conversation takes as it grows; vLLM reads prompt chunks inside its decode steps, memdoorllm between steps. The burst row is the same prompts as vLLM's.

Where llama.cpp, Ollama or vLLM is the better choice: [docs/benchmarks.md](docs/benchmarks.md#when-to-use-something-else).

## What is different

- **MLX on a Mac.** The Apple-silicon build runs on MLX, Apple's array
  framework, with the `mlx-community` weights as published. No GGUF
  conversion. The same weights run on ggml and pure Go, repacked on load.
- **A Go module.** `import "github.com/guregodevo/memdoorllm"` loads a model in
  your process: no server beside your program, no Python.
- **`memdoorllm pull` picks the model.** With no name it takes the largest model
  this machine's RAM runs well and its disk can hold. A model that does not
  fit is refused before the download.
- **Typed decisions.** `POST /v1/systemone` answers yes/no, choice and score
  questions with a probability read from one prefill, in tens of
  milliseconds ([docs/decisions.md](docs/decisions.md)). No decoding, nothing to
  parse.
- **Installs without root.** One file on Linux, into `~/.local/bin`, sha256
  checked. `memdoorllm serve --detach` returns once the model has answered, so a
  CI job can start it and use it on the next line.

## Models

Weights are MLX safetensors from `huggingface.co/mlx-community`, kept in
`~/.cache/huggingface/hub` (`$HF_HOME/hub`, or `HF_HUB_CACHE` when set).
`memdoorllm pull` checks the free space first: a model the disk cannot hold is
refused before the download, and with no name it takes the largest RAM tier
that fits the disk. `memdoorllm list` shows the installed models and whether each
fits.

| Family | Package |
|---|---|
| Qwen2.5, Qwen3 and Llama, dense; Qwen3 MoE (Qwen3-Coder-30B-A3B) | `qwen` |
| Qwen3.5 hybrid, Gated DeltaNet and attention (0.8B, 9B, Qwen3.8-27B) | `qwen35` |
| Gemma 2 | `gemma` |
| Inkling 2 Mini, text and images (`Inkling-2-Mini-4bit`, `netprojects/Inkling-2-Mini-MLX-2.5bit`): looped decoder, on MLX and on CUDA (`Inkling-2-Mini-4bit`, text, 24 GB of GPU memory; images were not tried there); on a host with less memory than the model the experts are read from disk | `inkling2` |
| Whisper (speech to text), BGE (embeddings), a reranker | `whisper`, `bge`, `reranker`, from Go only |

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
