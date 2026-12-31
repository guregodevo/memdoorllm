<h1 align="center">memdoorllm</h1>

<h3 align="center">Faster than vLLM for coding agents.</h3>
<p align="center"><b>The inference engine for agentic development.</b><br>A team of 8 coding agents gets 1.8× as much done as on vLLM, on the same GPU.</p>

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

**Open source, Apache 2.0, and yours to run.** Point your coding agents at it as an OpenAI-compatible server. One Go binary, no Python.

memdoorllm runs the model behind your coding agents, on the GPUs (graphics processors) you own or rent: one GPU, or several in one machine. An agent does not chat: it sends many requests for one task, each with a long prompt that starts like the last one, and it works beside other agents on the same GPUs. memdoorllm is built for that load. The more requests a GPU finishes, the less each agent costs.

**Scale out, not up.** MapReduce let many ordinary servers do the work of one large machine. memdoorllm applies the same idea to inference: it splits one model over the commodity GPUs of a machine, so a second consumer GPU adds capacity where the usual answer is a larger datacenter GPU.

vLLM is a widely used open-source engine for serving models. The comparisons with it below were run on the same GPU, an NVIDIA RTX 5090, one engine at a time. Speed is in tokens a second: how fast the reply is written.

<a id="what-is-memdoorllm"></a>
<a id="where-it-is-good"></a>
<a id="measured"></a>

## Why memdoorllm

| For coding agents | What it means | Measured |
| --- | --- | --- |
| **More agent work from the same GPU** | A team of 8 coding agents gets 1.8× as much done as on vLLM, and each request comes back in half the time | Qwen3.8-27B: 144–149 requests finished in 5 minutes against 80–83; a median request of 13.8–15.2 s against 29.6–29.9 s |
| **A team shares one prompt** | Agents that work from the same instructions keep one copy in GPU memory, not one each: 40% more output from the same GPU | 7 agents on a 9,000-word prompt, RTX 3090: 147 to 206 tokens a second |
| **Scales out on commodity GPUs** | One model is split over the consumer GPUs of a machine and they work at once: a second GPU gives nearly twice the work, and serves long prompts that one GPU refuses | Qwen4-35B-A3B on two RTX 3090s against one, on the same machine: 40 short requests at 1,023–1,029 tokens a second against 536–549 (1.9×); prompts of 15,000 and 30,000 tokens served ([finding 432](docs/performance.md), `MEMDOORLLM_GGML_DEVICES=2`) |
| **Faster turns** | Each agent gets its reply 13% to 23% faster than on vLLM, on all three models measured | Qwen3.8-27B 84.0 tokens a second against 74.6, Muse Glimmer 30B 78.0 against 63.4, Inkling 2 Mini 199.0 against 171.2 |
| **Tool calls that parse** | A grammar keeps every tool call well-formed, so an agent's turn is not lost to a broken call | Returned as OpenAI `tool_calls` ([Serve](docs/serve.md)) |
| **Decisions from one read** | An agent's yes/no, choice and score questions are answered without writing a reply | `POST /v1/systemone` ([Decisions](docs/decisions.md)) |
| **The same quality** | The speed does not come from a weaker model: both engines predict four test texts equally well | Muse Glimmer 30B, perplexity (lower is better): 7.14, 2.01, 4.63, 1.14 against vLLM's 7.25, 2.02, 4.53, 1.13 |
| **Large coding models on small GPUs** | A model larger than the GPU's memory still runs | Qwen4-35B-A3B on a 32 GB GPU; Inkling 2 Mini on a host with less memory than the model |
| **The newest model, without new code** | The engine reads how a model is built from the model's own files, so a new release can run with no engineering work | Muse Glimmer 30B runs with no code of its own, and is ahead of vLLM on every load measured |
| **From a laptop to a multi-GPU box** | One binary, no Python, no root, for a Mac and for NVIDIA GPUs from an RTX 3090 to an H100; ahead of llama.cpp and Ollama on a Mac | Qwen3-8B on a 16 GB M4: 22.8 tokens a second against 19.9 and 20.3 |

Every number and the commands behind it: [Benchmarks](docs/benchmarks.md).

<a id="where-it-is-going"></a>

**Where it is going.** Open models are getting much larger while using a small part of themselves for each token ("flash" models), and a new one ships every few weeks. memdoorllm's aim is to run them for a whole team of agents on one machine, on the day they ship: [Roadmap](docs/roadmap.md).

## Models

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

| | |
| --- | --- |
| **Runs on** | a 32 GB GPU, one RTX 3090, or two RTX 3090s with the model split over both |
| **Good for** | a team of agents on one system prompt, which they share on the GPU |
| **Package** | `qwen4` |

[Agents that share a prompt](docs/serve.md#agents-that-share-a-prompt)

</details>

<details>
<summary><b>Qwen3.8-27B · Qwen3.5</b></summary>

| | |
| --- | --- |
| **Weights** | `mlx-community/Qwen3.8-27B-4bit`, and the 0.8B and 9B |
| **Runs on** | NVIDIA from an A100 to an RTX 5090, 20 streams on a 32 GB GPU; Apple silicon |
| **Good for** | a team of coding agents: 1.8× the work of vLLM with 8 agents on an RTX 5090 |
| **Package** | `qwen35` |

[Next to vLLM](docs/benchmarks.md#next-to-vllm) · [Many requests on one GPU](docs/serve.md#many-requests-on-one-gpu)

</details>

<details>
<summary><b>Muse Glimmer 30B</b></summary>

| | |
| --- | --- |
| **Weights** | `RadixArk/Muse-Glimmer-q4-MLX` |
| **Runs on** | an RTX 5090 |
| **Good for** | proof of the design: it runs from its own files with no code written for it, and is ahead of vLLM on every load measured |
| **Package** | `blocks`, run by `qwen35` |

[Next to vLLM](docs/benchmarks.md#next-to-vllm) · [How it works](docs/how-it-works.md)

</details>

<details>
<summary><b>Inkling 2 Mini</b></summary>

| | |
| --- | --- |
| **Weights** | `mlx-community/Inkling-2-Mini-4bit`, text and images |
| **Runs on** | a 32 GB GPU at 40 streams; a host with less memory than the model |
| **Good for** | the fastest replies of the models here: ahead of vLLM and Ollama |
| **Package** | `inkling2` |

[Next to vLLM](docs/benchmarks.md#next-to-vllm)

</details>

<details>
<summary><b>Qwen3 · Qwen2.5 · Llama · Gemma 2</b></summary>

| | |
| --- | --- |
| **Weights** | MLX safetensors from `huggingface.co/mlx-community` |
| **Runs on** | a 16 GB Mac, an NVIDIA GPU, a CPU |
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
| **Two NVIDIA GPUs or more in one machine** · Linux amd64 | ggml with CUDA kernels, the model split over the GPUs | [Flags](docs/flags.md) |
| **CPU** · Linux amd64 and arm64 | ggml | [Backends](docs/backends.md) |
| **Anywhere Go builds** | pure Go, no cgo | [Build from source](docs/build.md) |

<a id="used-by"></a>

## Tools

**[Memdoor](https://memdoor.ai)**, the terminal coding agent, and any coding agent that speaks the OpenAI API: `GET /v1/models` and `POST /v1/chat/completions`, streamed or not, with tools.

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
