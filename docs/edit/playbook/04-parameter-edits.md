# 04 Parameter edits

An edit of this kind shifts or scales a named set of weights. The only one tried here is dt_bias.

## dt_bias on linear-attention layers

| Point | Detail |
|---|---|
| Mechanism | decay = exp(−exp(A_log)·softplus(a + dt_bias)); a higher dt_bias forgets faster, which is said to break loops |
| Source | arXiv:2611.21885: +0.5 on every linear-attention layer of the 27B, 57.2 → 63.8 at a 16,384 cap, 490 problems × 8 answers (ext) |
| The paper on small models | its 4B and 9B edits scored 0% (ext, from a summary) |
| Command | `memdoorllm weights shift --match 'linear_attn\.dt_bias$' --by 0.5` (24 weights on the 4B, 48 on the 27B) |

## Results here

| Model | Cap | Problems an arm | Checkpoint → edit | Verdict |
|---|---|---|---|---|
| 4B | 2,048 | 560 | 226 → 234, 114 gained / 106 lost, p 0.32 | FAIL; acts as a reseed |
| 4B | 16,384, dev | 280 | 222 → 239, 48 / 31, p 0.036 | PASS |
| 4B | 16,384, held-out | 280 | 213 → 221, 52 / 44, p 0.24 | FAIL; not confirmed |
| 4B, block opened | 16,384, dev | 280 | 235 → 237, 36 / 34, p 0.45; at cap 45 → 41 | FAIL; a reseed again |
| 0.8B | 2,048 | 24 | 2 → 0, 18 at cap | hurts (n small) |
| 9B | 2,048 | 24 | 24 → 24 | nothing to gain (n small) |
| 4B, dt_bias −0.5 | 2,048 | 24 | loses answers | (n small) |
| 27B, block opened, subset sum | 16,384, dev | 100 | 65 → 60, 21 / 26, p 0.81; at cap 35 → 38 | FAIL; run-outs not reduced; too small to rule out the paper's +6.6 |

All rows but the one marked ran with the think block left to the model ([01](01-check-the-harness-first.md)). With the block opened the edit still flips 70 of 280 answers evenly and removes 4 run-outs of 45. dt_bias +0.5 is dropped on the 4B.

## On another model

| Step | Detail |
|---|---|
| List what can be edited | `GET /v1/weights` on `memdoorllm serve --edit` |
| Pick the edit from a mechanism | say which failure kind it should reduce ([00](00-start-here.md)) and what observation would refute it |
| Check the model has room | a model at 24 of 24 has nothing to gain |
| Try both signs at a small n only to catch harm | not to pick the sign: that tunes on dev |
