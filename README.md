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

## Where it is good

- **Coding agents on one GPU.** On an RTX 5090 it led vLLM on one stream and
  on a burst of 40 for all three models measured, and on every load measured
  for Muse Glimmer 30B.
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
| Qwen3.5 hybrid (0.8B, 9B, Qwen3.8-27B) | `qwen35` |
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
