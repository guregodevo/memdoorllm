# Build from source

Apple Silicon with MLX:

```bash
brew install mlx mlx-c          # mlx-c is linked from /opt/homebrew
make build                      # provisions lib/libtokenizers.a, then go build ./...
make test
```

Linux, one file (ggml's CPU kernels and the tokenizer linked in, ggml the
backend unless `MEMDOORLLM_BACKEND=cpu`): the release's `install.sh` ([Install](install.md)),
or `scripts/fetch-ggml.sh --static` and `go build -tags ggml ./cmd/memdoorllm`.

Anywhere, without MLX or cgo:

```bash
CGO_ENABLED=0 go build ./...
```

`lib/` holds the HuggingFace tokenizers static library per platform
(`lib/libtokenizers.a` on macOS, `lib/linux-<arch>/` on Linux). It is
gitignored; `make tokenizer-lib` fetches or builds it. A program that imports
memdoorllm from Go's module cache has no `lib/`: `make install-lib` copies the
archive to `/opt/homebrew/lib` (macOS) or `/usr/local/lib` (Linux), which the
tokenizer also searches — the same place mlx-c comes from.
