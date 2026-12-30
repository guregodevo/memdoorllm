# As a library

```go
import (
	llm "github.com/guregodevo/memdoorllm"
	"github.com/guregodevo/memdoorllm/hostfit"
)

models, _ := hostfit.ListInstalled()          // the snapshots in the Hugging Face cache
e, err := llm.Open(models[0].Path)
if err != nil {
	return err
}
defer e.Close()
reply := e.Chat([]llm.Message{{Role: "user", Content: "2+3?"}}, llm.Options{MaxTokens: 64})
```

`ChatStream` takes a callback per delta. `Options` carries temperature, top-p,
a seed, a cancel hook and the tool-call grammar.

| Package | What it is |
|---|---|
| `serve`, `cmd/memdoorllm` | the OpenAI endpoints over the engine (`memdoorllm serve`, `start`, `stop`, `restart`, `status`, `list`, `pull`) |
| `memdoorllm` (the root package) | load a model, chat, stream, decide, swap the loaded model live |
| `engine` | the tensor interface every backend implements |
| `qwen`, `qwen35`, `inkling2` | model families |
| `deepseek41` | DeepSeek V4.1 Flash from a GGUF: its sizes, its tensors, and its pass in plain Go on the host for the window-only layers (`Host`), held to llama.cpp's logits on tiny models ([deepseek-v41-flash.md](deepseek-v41-flash.md)) |
| `whisper`, `bge`, `reranker` | speech to text, embeddings, reranking |
| `grammar` | constrained decoding for tool calls |
| `hostfit` | which model fits this host's RAM, and how well it will run |
| `mlxc`, `ggml`, `cpu` | the backends |
| `safetensors`, `gguf`, `tokenizer` | the loaders. `gguf` reads the container (a model in one file or split into shards, `OpenSet`), decodes the GGML quantization types a build stores (the 32-value ones, and of the 256-value ones Q2_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, each held to ggml's own decoder bit for bit), reads rows of a table without the rest (`Rows`), and leaves the architecture to the caller. |
