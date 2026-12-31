<h1 align="center">memdoorllm</h1>

<h3 align="center">Faster than vLLM for coding agents, on one GPU.</h3>
<p align="center">8 coding agents on one RTX 5090 finish 1.8× the calls they finish on vLLM.<br>One Go binary. No Python.</p>

<p align="center">
  <a href="#why-memdoorllm">Why</a> · <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a>
</p>

<p align="center">
  <a href="https://github.com/guregodevo/memdoorllm/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/tag/guregodevo/memdoorllm?sort=semver&label=release"></a>
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
  <a href="https://github.com/guregodevo/memdoorllm/actions/workflows/release.yml"><img alt="Release build" src="https://github.com/guregodevo/memdoorllm/actions/workflows/release.yml/badge.svg"></a>
  <img alt="Go" src="https://img.shields.io/github/go-mod/go-version/guregodevo/memdoorllm">
  <img alt="Platforms" src="https://img.shields.io/badge/macOS%20(Apple%20silicon)%20%C2%B7%20Linux%20amd64%20%C2%B7%20arm64-lightgrey">
</p>

**Open source, Apache 2.0, and yours to run.** An OpenAI-compatible server for your coding agents, and a Go library that runs a model inside your program.

<a id="what-is-memdoorllm"></a>
<a id="where-it-is-good"></a>
<a id="measured"></a>

## Why memdoorllm

| | Measured |
| --- | --- |
| **1.8× the agent work of vLLM** | Qwen3.8-27B, 8 coding agents on an RTX 5090: 144–149 calls in 300 s against 80–83, a median call of 13.8–15.2 s against 29.6–29.9 s |
| **Ahead of vLLM on every load measured** | Muse Glimmer 30B on an RTX 5090: 78.0 tok/s on one stream against 63.4 (+23%), 903.7 against 706.8 in a burst of 40 (+28%) |
| **Ahead on one stream on all three models** | Inkling 2 Mini on an RTX 5090: 199.0 tok/s against vLLM's 171.2 (+16%) |
| **A team costs one prompt** | Agents that start alike hold one copy of the prompt on the GPU: 7 agents on a 9,000-word prompt went from 147 to 206 tok/s on an RTX 3090 (+40%) |
| **Large models on small cards** | Qwen4-35B-A3B runs on a 32 GB card, Inkling 2 Mini on a host with less memory than the model |
| **New models without new code** | The engine reads a model's layers from its config and tensors: Muse Glimmer 30B runs, and leads vLLM, with no code of its own |
| **Ahead of llama.cpp and Ollama on a Mac** | Qwen3-8B on a 16 GB M4: 22.8 tok/s against 19.9 and 20.3 |
| **One binary, anywhere** | MLX on a Mac, CUDA on NVIDIA, pure Go everywhere else; installs without root |

Every number and the commands behind it: [Benchmarks](docs/benchmarks.md).

<a id="where-it-is-going"></a>

Open models are moving to large sparse MoE "flash" models, with a new release every few weeks. memdoorllm's aim is to run them for a team on one machine: [Roadmap](docs/roadmap.md).

## Models

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| | |
| --- | --- |
| **Runs on** | a 32 GB card; also measured on one RTX 3090 and on two |
| **Good for** | a team of agents on one system prompt, which they share on the GPU |
| **Package** | `qwen4` |

[Agents that share a prompt](docs/serve.md#agents-that-share-a-prompt)

</details>

<details>
<summary><b>Qwen3.8-27B · Qwen3.5</b></summary>

| | |
| --- | --- |
| **Weights** | `mlx-community/Qwen3.8-27B-4bit`, and the 0.8B and 9B |
| **Runs on** | NVIDIA from an A100 to an RTX 5090, 20 streams on a 32 GB card; Apple silicon |
| **Good for** | coding agents: 1.8× the calls of vLLM with 8 agents on an RTX 5090, ahead in tok/s in every load measured |
| **Package** | `qwen35` |

[Next to vLLM](docs/benchmarks.md#next-to-vllm) · [Many requests on one GPU](docs/serve.md#many-requests-on-one-gpu)

</details>

<details>
<summary><b>Muse Glimmer 30B</b></summary>

| | |
| --- | --- |
| **Weights** | `RadixArk/Muse-Glimmer-q4-MLX` |
| **Runs on** | an RTX 5090, ahead of vLLM on every load measured |
| **Good for** | proof of the design: the model runs from its config and tensors, with no code of its own |
| **Package** | `blocks`, run by `qwen35` |

[Next to vLLM](docs/benchmarks.md#next-to-vllm) · [How it works](docs/how-it-works.md)

</details>

<details>
<summary><b>Inkling 2 Mini</b></summary>

| | |
| --- | --- |
| **Weights** | `mlx-community/Inkling-2-Mini-4bit`, text and images |
| **Runs on** | a 32 GB card at 40 streams; a host with less memory than the model |
| **Good for** | the fastest single stream here: ahead of vLLM and Ollama |
| **Package** | `inkling2` |

[Next to vLLM](docs/benchmarks.md#next-to-vllm)

</details>

<details>
<summary><b>Qwen3 · Qwen2.5 · Llama · Gemma 2</b></summary>

| | |
| --- | --- |
| **Weights** | MLX safetensors from `huggingface.co/mlx-community` |
| **Runs on** | a 16 GB Mac, an NVIDIA card, a CPU |
| **Good for** | a laptop: ahead of llama.cpp and Ollama on an M4 Mac |
| **Package** | `qwen`; Gemma 2 from `blocks` |

[One request at a time](docs/benchmarks.md#one-request-at-a-time)

</details>

<details>
<summary><b>Whisper · BGE embeddings · a reranker</b></summary>

From Go, in your process: packages `whisper`, `bge`, `reranker`. [As a library](docs/library.md)

</details>

`memdoorllm pull` with no name takes the model that fits this machine's RAM and disk. A model the disk cannot hold is refused before the download. `memdoorllm list` shows the installed models and whether each fits. Weights are kept in `~/.cache/huggingface/hub` (`$HF_HOME/hub`, or `HF_HUB_CACHE` when set).

<a id="quick-start"></a>

## Install

**Linux (amd64, arm64) and macOS (Apple silicon)**, into `~/.local/bin`, sha256 checked:

```bash
curl -fsSL https://github.com/guregodevo/memdoorllm/releases/latest/download/install.sh | sh
memdoorllm pull      # the mlx-community model that fits this machine's RAM and disk
memdoorllm serve     # http://127.0.0.1:8090/v1
```

```bash
curl -s localhost:8090/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3-8B-4bit", "messages": [{"role": "user", "content": "2+3?"}]}'
```

**Linux amd64 with an NVIDIA GPU**, nothing compiled on the host:

```bash
curl -fsSL https://github.com/guregodevo/memdoorllm/releases/latest/download/install.sh | MEMDOORLLM_CUDA=1 sh
memdoorllm serve
```

memdoorllm takes the GPU when it finds one and works out the rest when the model opens: the streams from the memory left beside the weights, the fast paths from the model's architecture. It prints what it chose.

[Full install guide](docs/install.md) · [Build from source](docs/build.md) · [As a Go library](docs/library.md)

<a id="backends"></a>

## Hardware

| Supported hardware | Backend | Guide |
| --- | --- | --- |
| **Apple silicon** · macOS | MLX, the default build | [Install](docs/install.md) |
| **NVIDIA A100, H100, RTX 30 / 40 / 50, A6000, Ada, L40S** · Linux amd64 | ggml with CUDA kernels | [The CUDA build](docs/install.md) |
| **CPU** · Linux amd64 and arm64 | ggml | [Backends](docs/backends.md) |
| **Anywhere Go builds** | pure Go, no cgo | [Build from source](docs/build.md) |

<a id="used-by"></a>

## Tools

**[Memdoor](https://memdoor.ai)**, the terminal coding agent, and any client of the OpenAI API: `GET /v1/models` and `POST /v1/chat/completions`, streamed or not, with tools.

```bash
memdoor connect local --base http://localhost:8090/v1
```

Memdoor uses it as chat provider and as decision model: `POST /v1/systemone` answers yes/no, choice and score questions from one prefill. [Serve](docs/serve.md) · [Decisions](docs/decisions.md)

<a id="docs"></a>
<a id="how-does-it-work"></a>
<a id="why-this-design"></a>

## Help

[All docs](docs/README.md) · [How it works](docs/how-it-works.md) · [Benchmarks](docs/benchmarks.md) · [Roadmap](docs/roadmap.md) ·
[Flags](docs/flags.md) · [Performance findings](docs/performance.md) · [Playbook](docs/playbook/README.md) · [Report a bug](https://github.com/guregodevo/memdoorllm/issues/new)

<a id="license"></a>

[Apache 2.0 license](LICENSE)

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a>.</sub>
