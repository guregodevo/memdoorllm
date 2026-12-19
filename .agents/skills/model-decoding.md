---
name: model-decoding
description: How a memdoorllm model family decodes and how a change to it is proven - batched decode for any model, the tests it needs on MLX and ggml, and measuring tok/s against the card's ceiling
user-invocable: true
disable-model-invocation: false
---

# Decoding a model in memdoorllm

## What a decode step costs

A step makes one token for each of the B conversations decoding together. It reads every weight it uses once for all B, and each conversation's cache.

| Term | Formula |
|---|---|
| bytes a step | Σ layers · passes · (dense + experts · u(B)) + head + B · cache read |
| u(B), a layer's experts touched | 1 − (1 − k/E)^B |
| cache read a conversation | full attention: 2 · kv heads · head dim · bytes · context; sliding: up to the window; linear: the state, read and written |
| step time, the ceiling | bytes ÷ the card's bandwidth (vast's measured `gpu_mem_bw`) |

`hyperscalr speed MODEL --batch N --context C --gpu "CARD"` computes it from the model's safetensors headers and the card's offer. The engine's share is measured tok/s ÷ that ceiling.

Consequences for memdoorllm:

| Fact | So |
|---|---|
| One conversation reads every weight a step for one token | without batching, a box makes one stream's tok/s whatever `MEMDOORLLM_PARALLEL` says |
| A dense model's weights are read once for all B | batching is close to B times the throughput until caches fill memory |
| A mixture of experts touches more experts as B grows | its batching gain is smaller; count u(B) |
| A looped layer runs once a pass | its weights are read once a pass: count passes |
| Caches fill memory before bandwidth runs out | the cache's type and bytes a token decide how many conversations fit |

## Batched decode for a family

| Part of the forward | Batched step |
|---|---|
| Embedding, norms, projections, MLP, routed experts, gates, depth mixing | once, on [1, B, hidden]: the B decode tokens as the token axis |
| Attention: its cache update, positions, masks, the scores | per conversation, its cache and its position; or once over a pool of the B rows, each row's position and mask an input |
| Short convolutions over the sequence, recurrent or linear states | per conversation, or stacked [B, ...] and run once |
| The head | once, B rows of logits |

Implement `qwen.BatchStepper` (`Step(b, toks, offsets, caches) []float32`, B rows of the vocabulary's logits) plus the slot decoder's `Settle`, `Drop`, `Ran`; let `Engine.Slots()` return `parallel` for the family; make slot sessions without speculation (a draft head's cache is not advanced by a batched step). Reference: `qwen35/batch.go`, `inkling2/batch.go` (#75).

A step whose node count grows with B is host-bound on a GPU: each conversation's attention is a dozen kernels a layer, recorded and launched. Pool the rows so the count stays flat, and record the step so it is replayed: what moves from step to step (tokens, positions, cache slots, masks) is an input of the graph. `inkling2/rows.go` (`engine.RelRows`) puts every row's next token at the same slot of its pool, so the distance from the query to a slot, and the bias it reads, is the same in every row; only a mask tells the rows apart.

## Tests a family's decoding needs

| Test | Backends |
|---|---|
| Every layer visit matches the reference | MLX against the reference implementation |
| ggml follows the reference | ggml (CPU here, CUDA on a GPU host) |
| Steps give the logits of one pass | both |
| A batched step gives each conversation the logits of its step alone: B ≥ 3, different prompts and lengths, one past any sliding window | both |
| Replies decoded together are the replies decoded alone (greedy, several steps); marks and truncation still work | both |
| The engine decodes the family's slots together | MLX; ggml with `MEMDOORLLM_BACKEND=ggml -tags ggml` |

A check that the tests catch a broken batch: read one conversation's cache for all rows, or one position for all; the tests must fail.

## Measuring on a GPU

| Step | How |
|---|---|
| Card | one on-demand vast box, `hyperscalr up --with memdoorllm --model M --memdoorllm-ref BRANCH`, under $1 an hour, reused across checks: stopped between them, not destroyed (`perf-ab.md`, The host) |
| Requests | N at once, `MEMDOORLLM_PARALLEL=N`, each its own prompt, the same `max_tokens`, streamed |
| Rate | each stream from its first token to its last; the box's is tokens ÷ wall time |
| Together or queued | time to first token growing by a fixed step per request means queued |
| Ceiling | `hyperscalr speed M --batch N --context C`, C = prompt + half the output |
| Report | card, `MEMDOORLLM_PARALLEL`, measured, ceiling, share, GPU memory used |

## Measured: why rows are pooled and the step recorded

Inkling 2 Mini 4-bit, one RTX 5090 ($0.62/h), ~1,400 prompt tokens and 1,024 out a request, Darkbloom's $0.105/M out to beat:

| Build | Streams | Box tok/s | Ceiling | Share | $/M out | GPU memory, MiB |
|---|---|---|---|---|---|---|
| one conversation at a time (main before #75) | any | 79 | 431 | 18% | 2.18 | 24,990 |
| per-conversation nodes, unrecorded (#75) | 4 | 42 | 654 | 6% | 4.10 | 26,804 |
| per-conversation nodes, unrecorded (#75) | 8 | 48 | 777 | 6% | 3.59 | 29,168 |
| pooled rows, recorded (#83) | 4 | 161 | 654 | 25% | 1.07 | 27,572 |
| pooled rows, recorded (#83) | 8 | 196 | 777 | 25% | 0.88 | 30,718 |
| pooled rows + Q8_0 keys | 8 | 162 | 777 | 21% | 1.06 | 29,170 |
| pooled rows + Q8_0 keys | 12 | 150 | 870 | 17% | 1.15 | 31,544 |

| Finding | Rule |
|---|---|
| #75's step built the attention and convolutions once per conversation and was never recorded: GPU 26% busy, a 4-stream step ~92 ms, slower than one stream | 3, 3a |
| Pooled and recorded, a step's nodes stay ~2,990 at any B (6,409 at 4 and 36,886 at 32 before), host time a replayed step 0.07–0.54 ms | 3, 3a |
| 716 MiB (0.75 GB) a stream, (30,718 − 24,990) ÷ 8, against the formula's 0.22 GB: 12 streams did not fit (cudaMalloc of 2–4.5 MiB cache buffers failed) | 11 |
| Q8_0 keys: more streams fit, each step slower | 12 |

The RTX 5090 sweep of 2026-11-28 is the example of a queued run: on main, Inkling at `MEMDOORLLM_PARALLEL` 1, 4, 8 and 16 made 78–79 tok/s every time, time to first token grew by ~13 s per request, so the requests were queued: 19% of the one-stream ceiling, 8% of the 16-stream one.
