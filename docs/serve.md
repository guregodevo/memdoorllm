# Serve

`memdoorllm serve` serves the installed models to any OpenAI-compatible client:
`GET /v1/models` and `POST /v1/chat/completions`, streamed or not, with tools.
The tool schemas are rendered into the system prompt the Hermes way, the
engine's grammar keeps every `<tool_call>` well-formed, and the call comes
back as OpenAI `tool_calls`. One model is loaded at a time. A request naming
another installed model swaps it. `/v1/models` carries each model's
`context_length` from its config. `--host 0.0.0.0` opens it to the network.
Memdoor connects it with `memdoor connect local --base http://localhost:8090/v1`,
no key, on this machine or on a box reached over ssh.

An installed model is a snapshot in the Hugging Face cache whose weights are
whole, whoever published it: `mlx-community`'s by its bare name
(`Qwen3.5-4B-4bit`), any other as `org/name`
(`archaicgaggles/Marlin-4B-MLX-4bit`). What a model is comes from its
`config.json`, so a finetune of a family that runs needs nothing more than
its files in the cache.

A model that can think does, unless told otherwise:

| Setting | Effect |
|---|---|
| nothing | thinks at the default of the model's own template (Qwen4: `high`) |
| `reasoning_effort` in a request | `none` is off, any level is on |
| `MLX_ENABLE_THINKING=0` on the server | off for requests that name no `reasoning_effort` |
| `/v1/systemone` | never thinks: the answer is read from the next token |

A small `max_tokens` may be spent thinking and return no answer. Send
`reasoning_effort: "none"` with it.

The thinking comes back as `reasoning_content`. A model whose
template writes a reply as messages to recipients (Muse Glimmer's `to=self`,
`to=user`, a tool's name) has them parted the same way, and gets the request's
tools, calls and results through that template. For Qwen3.5 the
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

## Many requests on one GPU

memdoorllm decodes up to N requests together on a GPU, N worked out from the
card's memory when the model opens (20 for the 27B and 40 for Inkling 2 Mini
on an RTX 5090; `MEMDOORLLM_PARALLEL=N` sets it). A step reads
the weights once for all of them, so the box's tokens a second grow with N
until the card's memory is full. One RTX 5090, 1,024 tokens out
([docs/performance.md](performance.md)):

| Model | Streams | Prompts | Box tok/s | $/M out | Cheapest OpenRouter host |
|---|---|---|---|---|---|
| Qwen3.8-27B 4-bit, 2026-12-01 | 20 | ~1,100 tokens | 624.7 | 0.32 at $0.73/h | StreamLake, $1.05 |
| Qwen3.8-27B 4-bit, 2026-12-01 | 12 | ~1,100 tokens | 468.3 | 0.43 at $0.73/h | StreamLake, $1.05 |
| Inkling 2 Mini 4-bit, 2026-11-29 | 40 | ~1,400 tokens | 462.5 | 0.378 at $0.63/h | Darkbloom, $0.105 |

The 27B's rows ran with no flag set: the measured fast paths are on by
default on an NVIDIA GPU ([docs/flags.md](flags.md)). The figures at 20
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

On an NVIDIA GPU the Qwen3.5 family decodes on rows that stay in place: a conversation keeps its row between calls. Conversations too long for the rows' pools decode on moving rows. `MEMDOORLLM_FIXED_ROWS=0` turns the mode off ([flags.md](flags.md), finding 157).

## Agents that share a prompt

A conversation's tokens are kept on the GPU as keys and values, in one store
cut into blocks of 128 tokens. Agents of one team begin with the same system
prompt. Each used to hold a copy of it; now they hold the same blocks:

```
before   agent 1  [prompt][own]      after   agent 1  ┐          ┌ [own]
         agent 2  [prompt][own]              agent 2  ├ [prompt] ┼ [own]
         agent 3  [prompt][own]              agent 3  ┘          └ [own]
```

| Case | What happens |
|---|---|
| A new conversation begins like another one | it points to that one's whole blocks and copies only the tokens left over, fewer than 128 |
| A conversation ends or is dropped | a block is free once no conversation holds it |
| A turn is edited back to inside a shared block | that block is copied first, so the others keep theirs |
| A new prompt asks for room | it is not charged for the blocks it will share |

Qwen4-35B-A3B on an RTX 3090, two rounds each (finding 472 in
[performance.md](performance.md)):

| Load | A copy each | Shared |
|---|---|---|
| 7 agents, a prompt of 9,000 words | 149, 145 tok/s | 207, 205 tok/s |
| its first token, median | 1.32, 1.63 s | 0.67, 0.67 s |
| its conversations dropped for room | 27, 29 | 2, 3 |
| 10 agents on 7 slots, the same length | 175, 173 tok/s | 203, 200 tok/s |
| its slowest tenth of turns, from | 8.24, 8.36 s | 9.06, 8.98 s |
| 7 agents, a prompt of 3,000 words | 169, 187 tok/s | 190, 187 tok/s |

With more agents than slots the slowest turns take longer, probably because more
replies are written at once, each a little slower. That is accepted: the box
writes more in all, and the median turn ends sooner.

The gain comes where the copies do not fit on the card. Where they fit, or
nothing is shared, the speed is the same.

It is on by default on CUDA from two streams for every model but Inkling 2,
whose store of its own does not share. `MEMDOORLLM_SHARE_BLOCKS=0` turns it off.
The speed was compared on Qwen4 only (finding 473). The first two conversations each read
and hold the prompt; the third is the first to share. The one shared from must
still be in a slot. Recurrent states are not shared.

## Metrics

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
| `memdoorllm_prefix_cache_queries_total` | counter | prompt tokens looked up in the caches: every prompt token of the requests answered (vLLM's `vllm:prefix_cache_queries`) |
| `memdoorllm_prefix_cache_hits_total` | counter | prompt tokens the caches held already and did not read again (vLLM's `vllm:prefix_cache_hits`); hits / queries is the cache hit rate |
| `memdoorllm_kv_cache_usage` | gauge | share of the paged key/value store's blocks in use at the latest decode step, 0 to 1, parked conversations included (vLLM's `vllm:kv_cache_usage_perc`); only on a model that keeps a paged store (Inkling 2 on CUDA) |
| `memdoorllm_kv_cache_blocks` | gauge | blocks of that store, 128 tokens of one conversation each; the store is made again for a batch of another size |
| `memdoorllm_generation_tokens_total` | counter | tokens generated, counted as each is committed |
| `memdoorllm_time_to_first_token_seconds` | histogram | from a request's arrival to its first token |
| `memdoorllm_longest_token_gap_seconds` | histogram | the longest wait between two tokens of one reply |
| `memdoorllm_time_per_output_token_seconds` | histogram | a reply's mean time a token after its first |
| `memdoorllm_request_seconds` | histogram | from a request's arrival to the end of its reply |
| `memdoorllm_decode_steps_total`, `memdoorllm_decode_step_rows_total` | counter | batched decode steps and the replies they decoded; rows over steps is the mean batch |
| `memdoorllm_decode_steps_by_path_total{path}` | counter | those steps by how they ran: `replay` (from a recording), `record`, `plain` (computed as it came, many times slower with the same tokens). A load that is slow with no failure shows here |
| `memdoorllm_device_bytes`, `memdoorllm_devices` | gauge | the memory of the devices the model is on, together, and their count: what `memdoorllm analyze` keeps a plan's statistics by |
| `memdoorllm_steps_not_recorded_total{reason}` | counter | steps computed as they came, by why (`a row past the indexers' budget`, `a flush mid-step`, …). `scripts/bench/cellmetrics.py` prints both |
| `memdoorllm_decode_step_seconds` | histogram | one batched decode step |
| `memdoorllm_decision_questions_total` | counter | questions answered by `/v1/systemone` |
| `memdoorllm_decision_seconds` | histogram | one decision request on the engine |

The box's tokens a second is `rate(memdoorllm_generation_tokens_total[1m])`. The
last three histograms of a request hold answered requests only. GPU memory
is not in it.
