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

## The ggml libraries' CPU baseline (Linux)

`scripts/fetch-ggml.sh` builds for the x86-64 AVX2 baseline, so one build
runs on the next machine. A host whose CPU has no AVX2 (a Xeon E5-2697 v2,
AVX only) dies at the first ggml call: `SIGILL: illegal instruction` in
`ggml_backend_load` (memdoorllm#530). `scripts/fetch-ggml.sh --native`
builds for the host instead (`-DGGML_NATIVE=ON`; a flavor of its own,
`-native`, so a cached baseline build is not taken as it) — that library
loads on this machine alone.

```bash
bash scripts/fetch-ggml.sh --cuda --native   # this host's CPU and the GPU
```
