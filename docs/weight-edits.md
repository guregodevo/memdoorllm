# Weight edits and evals

## Weight edits (`--edit`)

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

## Measuring an edit (`memdoorllm eval`)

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
