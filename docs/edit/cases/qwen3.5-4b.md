# Qwen3.5-4B-MLX-4bit

| Item | Value |
|---|---|
| Model | mlx-community/Qwen3.5-4B-MLX-4bit, revision 32f3e8ecf654 |
| Problems | bakery profit (discount, tax, wages, rent; whole-dollar answers); `~/memdoor-coder/weight-edit-560/bakery-dev-560.jsonl` and `bakery-heldout-560.jsonl` (gen.py, seeds 100000+ and 200000+) |
| Sampling | temperature 0.6, top_p 0.95, top_k 20; problem i asked with seed+i |
| Hosts | Mac (MLX); rented RTX 4090 (ggml CUDA) |
| Run folders | `~/memdoor-coder/weight-edit-560`, `cap-raise`, `edit-16k`, `hidden` |

## Log

### 2026-11-27, does dt_bias ±0.5 help small models? (probe)

| Field | Value |
|---|---|
| Result | 0.8B 2 → 0 of 24; 9B 24 → 24; 4B −16.7 pts at 24 problems |
| Verdict | too small to read; led to the 560 run |

### 2026-11-29, dt_bias +0.5 at a 2,048 cap, 560 an arm

| Field | Value |
|---|---|
| Harness | memdoorllm, Mac, thinking on, block unopened |
| Arms | checkpoint 226, control (penalty 1.1) 228, edit 234 |
| Result | edit against checkpoint 114 gained / 106 lost, +1.4 pts, p 0.32 |
| Mechanism seen | no: the edit flips 220 answers, the control 18 |
| Verdict | FAIL; held-out not run |

### 2026-11-29 and 2026-11-30, budget curve of the checkpoint

| Field | Value |
|---|---|
| Harness | 280 problems, one run at 16,384, Mac and RTX 4090, block unopened |
| Result | 43 / 46 / 59 / 73 / 79% at 2,048 / 4,096 / 8,192 / 12,288 / 16,384 |
| Verdict | accuracy follows the budget; two reply modes seen |

### 2026-11-30, dt_bias +0.5 at a 16,384 cap, 280 an arm, RTX 4090

| Field | Value |
|---|---|
| Harness | `MEMDOORLLM_PARALLEL=8`, block unopened |
| Dev | 222 → 239, 48 gained / 31 lost, p 0.036, PASS |
| Held-out | 213 → 221, 52 / 44, p 0.24, FAIL |
| Mechanism seen | dev: slow replies finished 126 against 101; held-out: 105 against 102 |
| Verdict | not confirmed |
| Cost | about $1.50 |
| Files | `~/memdoor-coder/edit-16k/out` |

### 2026-11-30, revert on CUDA

| Field | Value |
|---|---|
| Result | fresh against reverted 0 of 8 identical replies; weights read back equal |
| Verdict | memdoorllm #110, cause unknown |

### 2026-12-01, why two modes? (Mac)

| Field | Value |
|---|---|
| Finding | fast replies have no thinking; memdoorllm left the think block unopened |
| Thinking off, 280 problems, 2,048 cap | 218 right (77.9%), 6 at cap, mean 836 tokens |
| Block unopened, 40 problems, 16,384 | 29 right, 3 at cap, mean 5,948 |
| Block opened, same 40 | 35 right, 6 at cap, mean 9,604; 9 gained / 3 lost, p 0.07 |
| Decision | memdoorllm #112 filed, fixed in #114 (merged) |
| Files | `~/memdoor-coder/hidden` |

### 2026-12-01, dt_bias +0.5 with the block opened, 280 dev an arm, RTX 4090

| Field | Value |
|---|---|
| Harness | memdoorllm at 13dcaad (#114), `MEMDOORLLM_PARALLEL=8`, seed 5000, cap 16,384 |
| Hypothesis | the edit lets more thinking replies finish; refuted if at-cap counts do not drop |
| Checkpoint | 235 right (83.9%), 45 at cap, mean 10,119 tokens; all 235 finished replies right |
| Edit | 237 right (84.6%), 41 at cap, mean 9,721 tokens; 239 finished, 2 of them wrong |
| Result | 36 gained / 34 lost, +0.7 pts, p 0.45 |
| Mechanism seen | at cap 45 → 41: 4 fewer run-outs of 280, within what a reseed does |
| Verdict | FAIL; held-out not run; dt_bias +0.5 is dropped on the 4B |
| Checkpoint against the unopened checkpoint of 2026-11-30 (222) | 42 gained / 29 lost, +4.6 pts, p 0.077; a day apart, different hosts |
| Cost | 3 h 55 on a 4090, about $1.50 |
| Files | `~/memdoor-coder/edit-16k/out3` |
