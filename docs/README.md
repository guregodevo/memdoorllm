# Docs

| Page | What is in it |
|---|---|
| [Install and run](install.md) | the installer, the CUDA build, `start`, `stop`, `restart`, `status`, `upgrade`, how a server stops |
| [Serve](serve.md) | the OpenAI endpoints, tools, thinking, many requests on one GPU, `/metrics` |
| [Decisions](decisions.md) | `POST /v1/systemone`: yes/no, choice and score questions answered from one prefill |
| [Grants](grants.md) | memdoorllm behind an endpoint that holds the API keys, and usage reports |
| [Weight edits and evals](weight-edits.md) | `serve --edit`, `memdoorllm eval`, `memdoorllm weights` |
| [As a library](library.md) | `llm.Open`, `Chat`, the packages |
| [How it works](how-it-works.md) | a model read from its config and tensors, batching, CUDA graphs, kernels, and why |
| [Backends](backends.md) | MLX, ggml and pure Go; how ggml is built and how it repacks MLX's 4-bit weights |
| [Build from source](build.md) | macOS with MLX, Linux with ggml, pure Go |
| [Benchmarks](benchmarks.md) | every comparison with Ollama, llama.cpp and vLLM |
| [Flags](flags.md) | every `MEMDOORLLM_*` setting, its default and what it measured |
| [Performance findings](performance.md) | the numbered findings behind the defaults |
| [Playbook](playbook/README.md) | what the experiments taught, as principles |
| [Roadmap](roadmap.md) | what is next, and why |
| [Model editing](edit/README.md) | the protocol, cases and ledger of weight-edit runs |
