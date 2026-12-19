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
| Qwen3.8-27B, RTX 5090: one stream, 1,100 in, 512 out, both warmed (d1adcb0) | **84.0 / 84.0 tok/s** | vLLM 0.34.0: 74.6 / 74.6 tok/s |
| Qwen3.8-27B, RTX 5090: a burst of 40, both warmed (d1adcb0) | **677.9 / 676.7 tok/s**, first token median 21.1 s | vLLM 0.34.0: 638.9 / 638.9 tok/s, 6.7 s |
| Qwen3.8-27B, RTX 5090: 8 agents, 6 turns of 96 tokens (d1adcb0) | **416.1 / 404.8 tok/s** | vLLM 0.34.0: 312.4 / 322.6 tok/s |
| Muse Glimmer 30B, RTX 5090: one stream, 1,100 in, 512 out (f102dd6) | **78.0 / 77.7 tok/s** | vLLM 0.34.0: 63.4 / 63.3 tok/s |
| Muse Glimmer 30B, RTX 5090: a burst of 40 (f102dd6) | **903.7 / 903.9 tok/s**, first token median 6.10 / 6.08 s | vLLM 0.34.0: 706.8 / 706.8 tok/s, 6.74 / 6.74 s |
| Muse Glimmer 30B, RTX 5090: 12 short prompts (f102dd6) | **818.4 / 816.9 tok/s** | vLLM 0.34.0: 713.0 / 713.2 tok/s |
| Muse Glimmer 30B, RTX 5090: 8 agents, 6 turns of 96 tokens (f102dd6) | **424.1 / 418.6 tok/s** | vLLM 0.34.0: 413.1 / 412.8 tok/s |
| Inkling 2 Mini, RTX 5090: one stream, 1,100 in, 512 out (main 64b5fb3) | **199.0 / 198.9 tok/s** | vLLM 0.34.1rc0: 171.2 / 171.3 tok/s |
| Inkling 2 Mini, RTX 5090: 4 streams (main 64b5fb3) | **474.1 / 467.8 tok/s** | vLLM 0.34.1rc0: 448.3 / 443.4 tok/s |
| Inkling 2 Mini, RTX 5090: a burst of 40, 1,100 in, 512 out (main 64b5fb3) | **1,328.1 / 1,329.6 tok/s**, first token median 3.92 / 3.93 s, last 3.93 / 3.93 s | vLLM 0.34.1rc0: 1,150.6 / 1,158.0 tok/s, 1.49 / 1.49 s, last 12.23 / 12.23 s |
| Inkling 2 Mini, RTX 5090: 20 requests one a second (main 64b5fb3) | 418.9 / 418.5 tok/s | vLLM 0.34.1rc0: 445.5 / 444.7 tok/s |
| Inkling 2 Mini, RTX 5090: 8 agents, 6 turns of 96 tokens (main 64b5fb3) | 631.8 / 624.4 tok/s | vLLM 0.34.1rc0: 597.1 / 749.7 tok/s |
| Inkling 2 Mini, RTX 5090: 64 prompts of 100 tokens, 500 out, `MEMDOORLLM_PARALLEL=64` (main b59e18d) | 1,083.9 / 1,021.2 tok/s | vLLM 0.34.1rc0: 2,453.3 tok/s |

The Inkling 2 rows are main 64b5fb3 next to vLLM on one host, alternated, on 2026-12-15 (two rounds each, vLLM's compile cache warm); the 64-prompt row is main b59e18d on 2026-12-10 ([benchmarks](docs/benchmarks.md), findings 198, 304, 332, 345, 346, 348, 353, 355, 358, 359, 361, 362). Ahead in both rounds: one stream, by 16.1–16.2% (its first token 0.13 s against 0.08), the burst of 40, by 14.8–15.4%, and 4 streams, by 5.5–5.8%. memdoorllm is at 94.0–94.1% of vLLM on arrivals one a second, 91.2–93.0% on a burst of 8, 89.3–90.8% on 12 short prompts and 88.8–89.2% on 40 short prompts. With 8 agents it was 105.8% and 83.3%: vLLM's first round had a turn of 2.54 s. memdoorllm draws from the 40 most likely tokens by default and vLLM from the whole vocabulary. Both keep keys and values in blocks a conversation takes as it grows; vLLM reads prompt chunks inside its decode steps, memdoorllm between steps. The burst row is the same prompts as vLLM's. The two servers load different checkpoints: memdoorllm's (`mlx-community/Inkling-2-Mini-4bit`) keeps the attention projections in 4 bits, vLLM's (`thinkingmachines/Inkling-2-Mini`) in BF16. Most of the lead at one and four streams is that (finding 368).

The Muse Glimmer rows are this branch (f102dd6, PR #450, no flag set) next to vLLM 0.34.0 on one host, alternated, on 2026-12-18 (two rounds each, both timed once warm). memdoorllm runs a model no code of it names: it reads Muse Glimmer's layers from its config and tensors, and its self-check finds what neither states (finding 396). memdoorllm leads all eight loads in both rounds: one stream by 23%, 4 streams by 15%, a burst of 8 by 21–22%, a burst of 40 by 28%, 40 short prompts by 12–13%, 12 short by 14–15%, arrivals one a second by 7% and 8 agents by 1–3%. Its first token is as early or earlier in every load (12 short prompts 0.38–0.40 s against 0.58). The two servers load different 4-bit checkpoints: memdoorllm `RadixArk/Muse-Glimmer-q4-MLX` (MLX, groups of 64), vLLM `cyankiwi/Muse-Glimmer-30B-AWQ-INT4` (AWQ, groups of 32, Marlin kernels). Their perplexities on four texts are within −1.5% to +2.3% of each other ([benchmarks](docs/benchmarks.md#next-to-vllm), finding 397).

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
| Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-4bit-text`): Gated DeltaNet and indexed attention through hyper-connections, an n-gram embedding read from disk on the host, 256 routed experts; on MLX and on CUDA (19.8 GB of GPU memory for the weights, a 32 GB card) | `qwen4` |
| Gemma 2 | `blocks`, run by `qwen35` |
| Muse Glimmer 30B (`RadixArk/Muse-Glimmer-q4-MLX`), text: gated attention, three sliding layers then one global without RoPE, sandwich norms; read from its config and tensors by the block library, with no code of its own, on CUDA (15.7 GB of GPU memory for the weights) | `blocks`, run by `qwen35` |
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
