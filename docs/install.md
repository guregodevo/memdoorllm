# Install and run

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

| The CUDA build | |
|---|---|
| Asset | `memdoorllm-linux-amd64-cuda.tar.gz` |
| GPU architectures | A100, RTX 30 and A6000, RTX 40 and Ada and L40S, H100, RTX 50 (compute capability 8.0, 8.6, 8.9, 9.0, 12.0) |
| The host brings | the CUDA 12 runtime (`nvidia/cuda:12.x` runtime or devel image), the NVIDIA driver, `libgomp1` |
| Another GPU or CUDA version | build from source: `scripts/fetch-ggml.sh --cuda` |

`memdoorllm start` (or `memdoorllm serve --detach`) is for a CI job or a script: the
model is pulled when missing, the server runs in the background (its output
appended to `memdoorllm-8090.log` in the temp directory, or `--log`), and the
command returns once the model has answered a first request, so the first
client does not pay for loading it. A taken port or a server that dies fails
the command. `MEMDOORLLM_VERSION=v0.1.2` pins a release. `make dist` builds the
release asset for the machine it runs on ([Build](build.md)).

```bash
memdoorllm start [--port 8090] [--host 127.0.0.1] [--model NAME] [--log FILE]
memdoorllm status [--port 8090]    # pid, version, model, uptime, GET /health within 2 s; exit 1 if it does not answer
memdoorllm version                 # the release this binary is
memdoorllm upgrade [VERSION]       # replace this binary with the latest release, or the one named; --check only says
memdoorllm stop [--port 8090]      # graceful; SIGKILL after 10 s
memdoorllm restart [--port 8090]   # stop, then start on the same flags; --model X replaces the saved one; none running: start
```

Every server, foreground or background, writes its pid and flags to
`~/.memdoorllm/run/PORT.json` and removes it when it stops. `stop` and `restart`
act on the server that file names. A server started by memdoorllm v0.1.15 or
older has no file: `stop`, `restart` and `status` find its `memdoorllm serve` on
the port with `ps` and read its flags, so `memdoorllm restart` replaces it on the
same model. `restart` starts the server in the background, one first run
with `memdoorllm serve` included. With no memdoorllm on the port, `restart` starts one
as `memdoorllm start` does.

A server stops gracefully on `memdoorllm stop`, SIGTERM, Ctrl-C or its terminal
closing. It takes no new connection, and requests in flight get 5 s to
finish. Those still running are then cancelled: a generation ends at its
next token, a decision before its next question, a request waiting for the
engine leaves the queue. Each is answered 503; a stream cut short ends with
an error event and no `[DONE]`. The model is unloaded last.
