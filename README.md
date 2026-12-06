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

## Why memdoorllm, next to Ollama and llama.cpp

Each row is one machine, one server at a time, 4-bit weights, versions and
commands in [bench/mlx.md](bench/mlx.md) and [docs/backends.md](docs/backends.md):

| | memdoorllm | llama.cpp | Ollama |
|---|---:|---:|---:|
| Qwen3-8B, M4 Mac 16 GB: prefill 600 tokens | 224.2 tok/s | 219.5 tok/s | 216.4 tok/s |
| Qwen3-8B, M4 Mac 16 GB: prefill 9,000 tokens | 195.0 tok/s | 174.4 tok/s | 154.5 tok/s |
| Qwen3-8B, M4 Mac 16 GB: decode | 22.8 tok/s | 19.9 tok/s | 20.3 tok/s |
| Qwen3.5-9B, M4 Mac 16 GB: decode | 19.9 tok/s | 18.5 tok/s | not measured |
| Qwen3-8B, GitHub runner, 4 vCPU: prefill / decode | 12 / 5.6 tok/s | not measured | 12.6 / 4.45 tok/s |
| Qwen3-8B, NVIDIA L4: decode | 43.2 tok/s | 47.0 tok/s | not measured |
| Qwen3.8-27B, NVIDIA A100: decode | 55.2 tok/s | 51.2 tok/s | not measured |
| Qwen3.8-27B, NVIDIA A100: prefill 1,500 tokens | 1,106 tok/s | 1,170 tok/s | not measured |
| Qwen3-8B, NVIDIA A100: decode | 146.0 tok/s | 138.5 tok/s | not measured |
| Inkling 2 Mini, RTX 5000 Ada 32 GB: decode | 62.0 tok/s | not measured | 58.3 tok/s |
| Inkling 2 Mini, RTX 5000 Ada 32 GB: decode after a 13,000-token prompt | 51.1 tok/s | not measured | 49.9 tok/s |
| Inkling 2 Mini, RTX 5000 Ada 32 GB: prefill 3,200 tokens | 1,041 tok/s | not measured | 1,219 tok/s |
| Inkling 2 Mini, RTX 5000 Ada 32 GB: prefill 13,000 tokens | 807 tok/s | not measured | 1,147 tok/s |

Many requests at once on one GPU, next to llama.cpp's server (`llama-server`,
upstream 05b9db8 of 2026-12-03, `unsloth/Qwen3.8-27B-UD-Q4_K_M`, 20 slots,
flash attention): both on one RTX 5090 host, one after the other, memdoorllm with
no flag set ([docs/performance.md](docs/performance.md), finding 105, r84):

| | memdoorllm | llama.cpp |
|---|---:|---:|
| Qwen3.8-27B, RTX 5090: 20 streams, ~1,100-token prompts, 1,024 tokens out | 644.9 / 648.6 tok/s | 508.1 / 506.3 tok/s |
| Qwen3.8-27B, RTX 5090: 20 requests, one every 1.5 s, 512 tokens out | 258.7 / 259.3 tok/s | 250.0 / 274.0 tok/s |
| Qwen3.8-27B, RTX 5090: one ~1,100-token prompt, served | 391 ms | 431 ms |

llama.cpp's own `llama-batched-bench` on that host: 20 sequences decode at
829.5 tok/s (a 24.1 ms step, memdoorllm's is 21.1 ms, r82), one at 77.6 tok/s.
Its second staggered run is the better one because a stream stalled 1.3 s in
the first. The host's CPU (EPYC 9755) slows memdoorllm: the same memdoorllm did 751
tok/s in a burst of 20 on a Ryzen 9 9950X3D host (r81).

Next to vLLM 0.34.0 (AWQ INT4, Marlin kernels) on one GPU: memdoorllm v0.1.30 as
released (`install.sh` with `MEMDOORLLM_CUDA=1`, no flag set) and vLLM on one
RTX 5090 host (EPYC 9474F), one at a time, alternating, four runs each and
three of the agents, 2026-12-05 ([docs/performance.md](docs/performance.md),
finding 127, r106):

| Qwen3.8-27B, RTX 5090 | memdoorllm v0.1.30 | vLLM 0.34.0 |
|---|---:|---:|
| 8 coding agents, 300 s (r83's trace): calls | **144, 149, 149** | 80, 80, 83 |
| The same: median call | **13.8–15.2 s** | 29.6–29.9 s |
| The same: output | **42.1–43.9 tok/s** | 37.1–40.4 tok/s |
| The same: failed calls | 0 | 0 |
| One stream, ~1,100-token prompt, 1,024 tokens out | **78.0 tok/s** (78.0–78.0) | 75.7 tok/s (75.5–75.7) |
| A stream's decode with 20 decoding | 45.5 tok/s (45.4–45.7) | 45.6 tok/s (45.5–45.7) |
| Peak GPU memory, 20 streams | **27.8–28.0 GB** | 28.9 GB |
| 20 streams, ~1,100-token prompts, 1,024 tokens out | 707.0 tok/s (704.2–709.8) | 776.4 tok/s (775.5–778.2) |
| 20 streams: the last first token | 7.4–7.5 s | 6.3–6.4 s |
| 20 requests, one every 1.5 s, 512 tokens out | 276.1 tok/s (275.1–277.0) | 283.8 tok/s (283.7–283.8) |
| The same: first token, median | 0.49–0.52 s | 0.35–0.36 s |
| The same: a stream's longest gap, median | 0.45–0.46 s | 0.17 s |

8 coding agents make 1.8 times the calls. Each conversation keeps its slot, and
one that waits for its next call is moved to host memory when the card fills
and brought back, not read again (findings 121, 123). memdoorllm's replies there
are shorter, 88 tokens a call against 142 (two 4-bit quantizations of the
model, temperature 0.7), so the output tokens are 43 against 38 a second. The
agents fill the card (32.1 GB against vLLM's 29.0) and take host memory beside
it. One stream decodes faster than vLLM's, a stream among 20 as fast, and the
card holds about 1 GB less at 20 streams. vLLM leads in a burst of 20 (memdoorllm
at 91%) and where prompts arrive while others decode: it reads prompt chunks
inside its decode steps, so a stream stops 0.17 s for a new prompt where
memdoorllm's stops 0.45 s.

On the Mac, memdoorllm runs `mlx-community`'s 4-bit weights (4.3 GB for the 8B)
and llama.cpp and Ollama the Q4_K_M GGUF (5.2 GB). Decode reads every weight
once per token, so part of the decode lead is the smaller file. On Inkling 2
Mini, memdoorllm runs `mlx-community/Inkling-2-Mini-4bit` (23.0 GB on the GPU) and
Ollama its own 4-bit GGUF with a 16k context (21.9 GB, all of it on the GPU).

What is different:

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
  milliseconds ([Decisions](#decisions-a-local-jev)). No decoding, nothing to
  parse.
- **Installs without root.** One file on Linux, into `~/.local/bin`, sha256
  checked. `memdoorllm serve --detach` returns once the model has answered, so a
  CI job can start it and use it on the next line.

Use Ollama or llama.cpp instead for Windows, vision models, architectures
memdoorllm does not load ([Models](#models)), several models loaded at once, or
the fastest decode of a small model on NVIDIA (Qwen3-8B on an L4:
llama.cpp's 47.0 tok/s against 43.2), 8-bit weights there (the 27B on
an A100: 39.6 against 33.3), or the fastest prompt reading of Inkling 2 Mini
(Ollama's 1,219 tok/s against 1,041). Use vLLM for the most tokens a second
from a burst of requests on NVIDIA: on the 27B at 20 streams on an RTX
5090 it did 776.4 tok/s, memdoorllm v0.1.30 707.0 (the mean of four runs each, finding 127).

## Install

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
release asset for the machine it runs on ([Build](#build)).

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

## Serve

`memdoorllm serve` serves the installed models to any OpenAI-compatible client:
`GET /v1/models` and `POST /v1/chat/completions`, streamed or not, with tools.
The tool schemas are rendered into the system prompt the Hermes way, the
engine's grammar keeps every `<tool_call>` well-formed, and the call comes
back as OpenAI `tool_calls`. One model is loaded at a time. A request naming
another installed model swaps it. `/v1/models` carries each model's
`context_length` from its config. `--host 0.0.0.0` opens it to the network.
Memdoor connects it with `memdoor connect local --base http://localhost:8090/v1`,
no key, on this machine or on a box reached over ssh.

`reasoning_effort` turns thinking on (any level) or off (`none`) for Qwen3 and
Qwen3.5. The thinking comes back as `reasoning_content`. For Qwen3.5 the
prompt opens the `<think>` block, as the model's own chat template does, so a
turn that is asked to think does. `MEMDOORLLM_OPEN_THINK=0` leaves the choice to
the model.

In a turn that thinks, the assistant turns of the tool loop open with a think
block, as the same template writes them: the turn's `reasoning_content` when
the request sends it back, an empty block when it does not.
`MEMDOORLLM_PAST_THINK=0` leaves the blocks out.

`MEMDOORLLM_THINK_BUDGET=N` ends a reply's thinking after N tokens: the `<think>`
block is closed and the model answers. Off by default, so a reply may spend
all of `max_tokens` thinking and return no answer. It applies where the
prompt opens the block (Qwen3.5).

### Many requests on one GPU

memdoorllm decodes up to N requests together on a GPU, N worked out from the
card's memory when the model opens (20 for the 27B and 40 for Inkling 2 Mini
on an RTX 5090; `MEMDOORLLM_PARALLEL=N` sets it). A step reads
the weights once for all of them, so the box's tokens a second grow with N
until the card's memory is full. One RTX 5090, 1,024 tokens out
([docs/performance.md](docs/performance.md)):

| Model | Streams | Prompts | Box tok/s | $/M out | Cheapest OpenRouter host |
|---|---|---|---|---|---|
| Qwen3.8-27B 4-bit, 2026-12-01 | 20 | ~1,100 tokens | 624.7 | 0.32 at $0.73/h | StreamLake, $1.05 |
| Qwen3.8-27B 4-bit, 2026-12-01 | 12 | ~1,100 tokens | 468.3 | 0.43 at $0.73/h | StreamLake, $1.05 |
| Inkling 2 Mini 4-bit, 2026-11-29 | 40 | ~1,400 tokens | 462.5 | 0.378 at $0.63/h | Darkbloom, $0.105 |

The 27B's rows ran with no flag set: the measured fast paths are on by
default on an NVIDIA GPU ([docs/flags.md](docs/flags.md)). The figures at 20
are the mean of two runs on one host, memdoorllm and vLLM 0.34.0 (AWQ INT4, Marlin)
alternating (r61): 661.3 and 655.6 tok/s against 800.3 and 796.9 at 20
streams, 262.5 and 262.8 against 285.9 and 285.7 with requests arriving one
every 1.5 s; the others are one run. That morning, before #142–#147, memdoorllm did
559.1 and 559.6 tok/s at 20 streams on the same host (r50). RTX 5090 hosts
differ: memdoorllm did 624.7 tok/s at 20 streams on another (r49) and 667.3 on a
third (r51). With every fast path off, as before
the defaults, 12 streams did 314.6 tok/s on r49's host, and 16 and more run
out of memory (#95).

$/M is $/h ÷ (3,600 · box tok/s) · 10⁶. Setup and idle time are not in it.
The first request after a start takes ~26 s: the weights are repacked on
first use.

```bash
# Qwen3.8-27B: 20 streams on an RTX 5090, its fast paths on (docs/flags.md).
# memdoorllm prints what it chose; MEMDOORLLM_<NAME>=0 turns a fast path off.
memdoorllm serve --model Qwen3.8-27B-4bit
# Inkling 2 Mini: 40 streams on an RTX 5090, its fast paths on (finding 103).
memdoorllm serve --model Inkling-2-Mini-4bit
# Fewer streams than the card fits
MEMDOORLLM_PARALLEL=12 memdoorllm serve --model Qwen3.8-27B-4bit
```

### Metrics

`GET /metrics` answers the server's counts since it started, in the
Prometheus text format. It reads counters only, so it answers while a request
holds the engine. Times are taken where the engine commits each token, the
thinking included.

```bash
curl -s localhost:8090/metrics | grep -v _bucket
```

| Metric | Type | Is |
|---|---|---|
| `memdoorllm_info{version,model}` | gauge | 1, with the release and the loaded model |
| `memdoorllm_start_time_seconds` | gauge | when the server started |
| `memdoorllm_requests_waiting` | gauge | chat requests accepted whose prompt the engine has not begun |
| `memdoorllm_requests_running` | gauge | chat requests whose prompt is being read or whose reply decodes |
| `memdoorllm_replies_decoding` | gauge | replies in the latest batched decode step |
| `memdoorllm_requests_total{finish_reason}` | counter | chat requests ended: `stop`, `length`, `tool_calls`, or `cancelled` and `error` for one with no reply |
| `memdoorllm_prompt_tokens_total` | counter | prompt tokens of the requests answered |
| `memdoorllm_generation_tokens_total` | counter | tokens generated, counted as each is committed |
| `memdoorllm_time_to_first_token_seconds` | histogram | from a request's arrival to its first token |
| `memdoorllm_longest_token_gap_seconds` | histogram | the longest wait between two tokens of one reply |
| `memdoorllm_time_per_output_token_seconds` | histogram | a reply's mean time a token after its first |
| `memdoorllm_request_seconds` | histogram | from a request's arrival to the end of its reply |
| `memdoorllm_decode_steps_total`, `memdoorllm_decode_step_rows_total` | counter | batched decode steps and the replies they decoded; rows over steps is the mean batch |
| `memdoorllm_decode_step_seconds` | histogram | one batched decode step |
| `memdoorllm_decision_questions_total` | counter | questions answered by `/v1/systemone` |
| `memdoorllm_decision_seconds` | histogram | one decision request on the engine |

The box's tokens a second is `rate(memdoorllm_generation_tokens_total[1m])`. The
last three histograms of a request hold answered requests only. GPU memory
is not in it.

### Decisions (a local Jev)

The same server answers typed questions the way a System One / Jev decision
model does, on the loaded model: `POST /v1/systemone` takes one piece of
state and questions about it, and answers each from a single prefill, the
probability read off the model's next-token distribution over the option
letters. No decoding, no prose to parse, a few tens of milliseconds a
question.

```bash
curl -s localhost:8090/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "func add(a, b int) int { return a + b }",
  "questions": {
    "relevant": {"type": "noul",   "instructions": "Is this about the add function?",
                 "criteria": {"true": "it is", "false": "it is about something else"}},
    "kind":     {"type": "choice", "instructions": "What kind of code is this?",
                 "criteria": {"test": "a test", "impl": "an implementation", "doc": "documentation"}},
    "clarity":  {"type": "score",  "instructions": "How clear is it?",
                 "criteria": ["unclear", "fine", "clear"]}}}'
```

```json
{"model":"Qwen3-8B-4bit","answers":{
  "relevant":{"type":"noul","noul":0.93,"confidence":0.93},
  "kind":{"type":"choice","choice":"impl","probabilities":{"doc":0.02,"impl":0.95,"test":0.03},"confidence":0.95},
  "clarity":{"type":"score","score":1.8,"probabilities":{"0":0.05,"1":0.1,"2":0.85},"confidence":0.85}}}
```

Three question types: `noul` answers P(yes) (its `criteria` may spell out what
true and false mean); `choice` picks one of the labelled `criteria` and gives
the distribution; `score` places the state on an ordered rubric, `score`
being the expected zero-based level. A `model` in the request is honoured
when it names an installed model, otherwise the loaded one answers. The same
call from Go is `engine.Decide(state, questions)` (`decide.go`).

Memdoor uses this as its decision model: `memdoor connect local` on a memdoorllm
keeps `local-decisions` next to the chat provider, and from the next gateway
start the turn's effort, the tool routing, the judged reads and the stop
verdict are decided here, with no key. The numbers above are illustrative;
a 0.6B model answers the wire but judges poorly, an 8B is the sensible floor.

Requests run one at a time on the engine. A request whose client has gone
costs no more compute: it leaves the queue if it is waiting, or stops before
its next question. `GET /v1/models` and `GET /health` answer while a request
runs. `engine.DecideContext(ctx, state, questions)` is the Go call that stops
with `ctx`. `GET /health` names the server's release, `{"status":"ok","version":"v0.1.20"}`;
a server from v0.1.19 or older answers without it.

### Behind an endpoint that holds the keys (grants)

An endpoint in front of memdoorllm (hyperscalr's `pool serve --redirect`) checks the client's API key and redirects the call to this host with a grant. Started with the endpoint's public key, memdoorllm answers a model call only to a grant the endpoint signed. It calls nobody to check one. Off unless set.

| Variable | Is |
|---|---|
| `MEMDOORLLM_GRANT_KEY` | the endpoint's Ed25519 public key (32 bytes, base64url, as `hyperscalr grant pubkey` prints it), or a file that holds it |
| `MEMDOORLLM_GRANT_HOST` | this host's name at the endpoint; a grant names the host it is for |

| With both set | |
|---|---|
| `POST /v1/chat/completions?grant=…` | answered when the grant is signed by the key, has not expired, names this host and names the model in the request's body; else 401 with the reason |
| The grant's `max_tokens` | caps the reply, over a request that asks for more or for none |
| `POST /v1/systemone` | 401: it has no grant |
| `--edit` | refused at start |
| `GET /health`, `GET /v1/models`, `GET /metrics` | open, as before |

With these also set, memdoorllm tells the endpoint what each granted call cost:

| Variable | Is |
|---|---|
| `MEMDOORLLM_USAGE_URL` | the endpoint's intake (`https://<endpoint>/v1/usage`) |
| `MEMDOORLLM_USAGE_KEY` | this host's usage key (`hyperscalr usage key HOST`), or a file that holds it |
| `MEMDOORLLM_USAGE_SPOOL` | where reports wait (default `memdoorllm/usage-PORT.jsonl` in the user's cache folder) |

After each answered granted call memdoorllm posts one JSON report: `id` (the completion's id), `kid`, `run`, `model`, `host`, `prompt_tokens`, `completion_tokens` (the reply's own `usage`, streamed or not), `finish_reason`, `started`, `seconds`. The header `X-Memdoorllm-Signature` is `sha256=` and the hex HMAC-SHA256 of the body with the usage key. A report is written to the spool before it is posted and removed when the endpoint answers 2xx; until then it is posted again, 1 s to 60 s apart, across a restart of memdoorllm. A call that failed or that the client left is not reported.

A grant is `base64url(JSON) "." base64url(signature)`, no padding; the signature is over the first part as sent. The JSON has `kid` (the API key's id), `model`, `run`, `host`, `exp` (Unix seconds) and `max_tokens`. The query string is not logged.

### Weight edits (`--edit`)

`memdoorllm serve --edit` adds endpoints that read and replace the loaded model's
weights while it serves (the Qwen3.5 family, `edit.go`). They are off without
the flag. `--edit` refuses a host that is not loopback. `start` and `restart`
keep the flag.

| Call | Body | Does |
|---|---|---|
| `GET /v1/weights` | | the editable weights: `name`, `shape`, `dtype`, `group_size`, `bits`, `edited`; and `edits` |
| `GET /v1/weights/{name}` | | `values`, row major, a quantized matrix dequantized to `shape` |
| `POST /v1/weights/{name}` | `{"values":[…],"bits":0}` | replaces the weight; a matrix is quantized again (`bits` 0 keeps its bits) |
| `POST /v1/weights/{name}/project` | `{"u":[…],"alpha":1}` | W ← W − α·û·ûᵀ·W, `u` of the matrix's rows; `alpha` defaults to 1 |
| `POST /v1/weights/revert` | `{}` | every weight back to the checkpoint |
| `POST /v1/weights/save` | `{"path":"…"}` | the edits to a safetensors file |
| `POST /v1/weights/load` | `{"path":"…"}` | an edits file applied, all of it or none |
| `POST /v1/hidden` | `{"messages":[…],"reasoning_effort":"high","prefix":"…","layers":[8,16],"last":1}` | the residual stream after each of `layers`' blocks (0 is the first) at the prompt's last `last` tokens: `tokens`, `width`, `layers`, `positions`, `states[layer][position]`. `prefix` is the start of a reply, added after the chat template as it is. A forward pass of its own: no session is read or changed |

A call that changes weights answers `{"edits":[…]}`, the weights replaced
now. Every edit resets the sessions. A cached prefix of other weights is
never reused. An edit sent while the batch loop decodes replies gets 409.
A projection quantizes the whole matrix again, so even `alpha` 0 changes it
by the quantization error.

```bash
memdoorllm serve --edit --model Qwen3.5-0.8B-MLX-4bit
W=language_model.model.layers.0.linear_attn.dt_bias
curl -s localhost:8090/v1/weights/$W            # {"name":…,"shape":[16],"values":[2.547,…]}
curl -s localhost:8090/v1/weights/revert -d '{}'  # {"edits":[]}
```

### Measuring an edit (`memdoorllm eval`)

`memdoorllm eval` asks a running server every problem of a JSONL file
(`{"question","answer"}`, the answer put in `\boxed{}`), problem i with seed
`--seed`+i, and writes a score: each problem's answer, whether it was right,
whether it ran out of tokens, and the weights the server had edited.
`memdoorllm eval compare` pairs two scores of the same file, seeds, cap and model
problem by problem, and refuses two that differ in any of them.

| Command | Does |
|---|---|
| `memdoorllm eval --problems P.jsonl --out S.json [--seed 1000] [--max-tokens 16384] [--parallel 1] [--effort high] [--repetition-penalty R]` | one score; prints `correct 9/24  at cap 12/24  mean tokens 1396`. Each result is kept in `S.json.partial` as it arrives: a run stopped by a failed request loses none, and the same command again asks only the problems that are missing |
| `memdoorllm eval compare [--alpha 0.05] BASE.json [CONTROL.json…] EDITED.json` | the last score against each one before it: gained, lost and a one-sided exact sign test; last line `PASS` (more gained than lost at p < alpha against every one) or `FAIL` |
| `memdoorllm eval failures [--each 10] [--chars 600] SCORE.json` | the wrong answers: how many ran out of tokens, how many finished wrong, and up to `--each` of either kind spread over the set, each with the end of its tail (the thinking's, for a reply that ran out before answering) |
| `memdoorllm eval curve [--budgets 2048,4096] SCORE.json` | from one score at a large cap, the share of replies finished and right at each smaller token budget (a reply that finished in T tokens finishes under any cap of at least T), and how many of the replies that finished between two budgets are right |
| `memdoorllm weights shift --match REGEXP --by D` | adds D to every weight whose name matches |
| `memdoorllm weights revert` | the checkpoint's weights |
| `memdoorllm weights save PATH`, `memdoorllm weights load PATH` | the edits to a file, a file's edits applied; PATH is made absolute here |

A control is the checkpoint asked another way, at the same cap and seeds:
`--repetition-penalty 1.1`, say. An edit that only stops answers looping
should not beat it. Requiring a PASS against each score at alpha is an
intersection-union test: no correction for the number of controls.
`--repetition-penalty` is ignored when the server runs with
`MEMDOORLLM_REPEAT_PENALTY` set.

Every command takes `--url` (default `http://127.0.0.1:8090`). Sampling
defaults to temperature 0.6, top_p 0.95, top_k 20, thinking on: the
settings of arXiv:2611.21885. Set `--parallel` to the server's
`MEMDOORLLM_PARALLEL`.

```bash
MEMDOORLLM_PARALLEL=4 memdoorllm serve --edit --model Qwen3.5-4B-MLX-4bit
memdoorllm eval --problems dev.jsonl --out base.json --max-tokens 2048 --parallel 4
memdoorllm weights shift --match 'linear_attn\.dt_bias$' --by 0.5
memdoorllm eval --problems dev.jsonl --out edited.json --max-tokens 2048 --parallel 4
memdoorllm eval compare base.json edited.json
```

On Qwen3.5-4B, 24 problems, 2,048 tokens: the same seeds asked twice gave 23
of 24 replies identical with four requests batched; new seeds changed the
answer to 8 of 24. A gain of a few points needs hundreds of problems. The
checkpoint scored 9 of 24 on one server start and 11 of 24 on a later one,
same seeds, the later binary rebased onto #69: pair scores from one start.

## As a library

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
| `qwen`, `qwen35`, `gemma`, `inkling2` | model families |
| `whisper`, `bge`, `reranker` | speech to text, embeddings, reranking |
| `grammar` | constrained decoding for tool calls |
| `hostfit` | which model fits this host's RAM, and how well it will run |
| `mlxc`, `ggml`, `cpu` | the backends |
| `safetensors`, `gguf`, `tokenizer` | the loaders. `gguf` reads the container and the GGML quantization types and leaves the architecture to the caller. |

## Backends

The model code is written against one tensor interface (`engine.Backend`,
about fifty ops). A backend is an implementation of it.

| Flavor | Backend | Where | How |
|---|---|---|---|
| memdoorllm | MLX | Apple Silicon | the default build (`make build`) |
| memdoorllm-cuda | ggml, llama.cpp's tensor library: CUDA, Metal or CPU kernels | Linux with an NVIDIA GPU; also Metal and CPU on a Mac | `-tags ggml` (`MEMDOORLLM_BACKEND=ggml` on a Mac; the default on Linux), `MEMDOORLLM_GGML_DEVICE=gpu` |
| memdoorllm-cpu | pure Go | anywhere | `CGO_ENABLED=0`, or `MEMDOORLLM_BACKEND=cpu` |

[docs/backends.md](docs/backends.md) has how the ggml backend is built and
how it repacks MLX's 4-bit weights, with the numbers on a Mac, a GitHub
runner and an NVIDIA L4.

## Build

Apple Silicon with MLX:

```bash
brew install mlx mlx-c          # mlx-c is linked from /opt/homebrew
make build                      # provisions lib/libtokenizers.a, then go build ./...
make test
```

Linux, one file (ggml's CPU kernels and the tokenizer linked in, ggml the
backend unless `MEMDOORLLM_BACKEND=cpu`): the release's `install.sh` ([Install](#install)),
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

## Used by

[Memdoor](https://memdoor.ai), the terminal coding agent, behind
`MEMDOOR_SHOW=local`. Memdoor imports memdoorllm as a module (its `make memdoorllm`
runs `install-lib`); to edit both at once, a `go.work` in the Memdoor
checkout points at `../memdoorllm`.

## License

[Apache 2.0](LICENSE).
