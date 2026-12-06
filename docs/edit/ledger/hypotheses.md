# Hypothesis ledger

Every idea tried, with the verdict. Check here before proposing a run.

Verdicts: ✅ confirmed, ❌ not confirmed or failed, ◐ partial or with conditions, ○ not run.

Models: 4B = Qwen3.5-4B-MLX-4bit, 0.8B = Qwen3.5-0.8B-MLX-4bit, 9B = Qwen3.5-9B-MLX-4bit. Problems: bakery profit, whole-dollar answers. "Unopened" means the think block was left to the model (before memdoorllm #114).

## Harness and settings

| ID | Hypothesis | Verdict | Numbers | Why, and when to revisit | Page |
|---|---|---|---|---|---|
| H1 | The two reply modes are a property of the problem | ❌ | Mac against CUDA host agree on 140 of 280 (kappa about 0) | the mode is the first-token choice to think | [01](../playbook/01-check-the-harness-first.md) |
| H2 | Opening the think block as the model's template does makes every reply think | ✅ | 0 of 40 replies under 4,096 tokens on a Mac; 0 of 280 under 2,048 on a CUDA host | memdoorllm #114 | [01](../playbook/01-check-the-harness-first.md) |
| H3 | Opening the block raises accuracy at a 16,384 cap | ◐ | 40 problems: 35 against 29, p 0.07; 280 problems: 235 against 222, 42 / 29, p 0.077 (runs a day apart) | about +4.6 pts for twice the tokens (10,119 against about 4,850) | [01](../playbook/01-check-the-harness-first.md) |
| H4 | Thinking off beats thinking on (unopened) at a 2,048 cap | ✅ | 77.9% against about 43%, 280 problems | half the unopened replies run out while thinking | [01](../playbook/01-check-the-harness-first.md) |
| H5 | Accuracy follows the token budget | ✅ | 43 / 46 / 59 / 73 / 79% at 2,048 to 16,384, 280 problems, twice | unopened; with the block opened nothing finishes under 4,096 | [02](../playbook/02-ceiling-and-budget.md) |
| H6 | Every finished thinking reply is right | ✅ | 104 of 104 (CUDA host), 96 of 98 (Mac), 34 of 34 (block opened) | on this problem family only | [02](../playbook/02-ceiling-and-budget.md) |

| H7 | The 27B runs out of tokens on arithmetic chains | ❌ | 0 of 72 at cap on 1, 3 and 6 shops; 0 of 16 on counting | it thinks 900 to 4,000 tokens and finishes | [27B case](../cases/qwen3.8-27b.md) |
| H8 | The 27B runs out on search problems | ✅ | subset sum 5 of 16 at cap, knapsack 3 of 6 (n small) | the testbed for an edit on the 27B | [27B case](../cases/qwen3.8-27b.md) |

## Parameter edits

| ID | Hypothesis | Verdict | Numbers | Why, and when to revisit | Page |
|---|---|---|---|---|---|
| P1 | dt_bias +0.5 on all linear-attention layers helps the 4B at a 2,048 cap | ❌ | 560 an arm: 226 → 234, 114 / 106, +1.4 pts, p 0.32 | acts as a reseed (flips 39%); unopened | [04](../playbook/04-parameter-edits.md) |
| P2 | The same at a 16,384 cap | ❌ | dev 222 → 239, p 0.036 PASS; held-out 213 → 221, p 0.24 FAIL | settling +3 pts needs 1,000+ an arm; unopened, so superseded by P5 | [04](../playbook/04-parameter-edits.md) |
| P3 | dt_bias +0.5 helps the 0.8B | ❌ | 2 → 0 of 24, 18 at cap (n small) | | [04](../playbook/04-parameter-edits.md) |
| P4 | dt_bias +0.5 helps the 9B | ❌ | 24 → 24 of 24 (n small) | no room on these problems; needs harder ones | [04](../playbook/04-parameter-edits.md) |
| P5 | With the block opened, dt_bias +0.5 lets more thinking replies finish at 16,384 | ❌ | 280 dev an arm: 235 → 237, 36 / 34, p 0.45; at cap 45 → 41 | the edit flips 70 answers evenly: a reseed again; dropped on the 4B | [04](../playbook/04-parameter-edits.md) |
| P7 | dt_bias +0.5 lets more of the 27B's subset-sum replies finish at 16,384 | ❌ | 100 dev an arm: 65 → 60, 21 / 26, p 0.81; at cap 35 → 38 | not confirmed; the interval (−18 to +8 pts) still holds the paper's +6.6 (ext); settling it needs about 670 an arm (calc) | [27B case](../cases/qwen3.8-27b.md) |
| P6 | dt_bias −0.5 helps | ❌ | loses answers at 24 (n small) | | [04](../playbook/04-parameter-edits.md) |

## Direction edits

| ID | Hypothesis | Verdict | Numbers | Why, and when to revisit | Page |
|---|---|---|---|---|---|
| D1 | A direction separates replies that finish from replies that run out, on unseen problems | ○ | | `POST /v1/hidden` exists (memdoorllm #111) | [05](../playbook/05-direction-edits.md) |
| D2 | Projecting that direction out reduces replies that run out | ○ | | after D1 | [05](../playbook/05-direction-edits.md) |

## Method

| ID | Hypothesis | Verdict | Numbers | Why, and when to revisit | Page |
|---|---|---|---|---|---|
| M1 | 24 problems are enough to see an edit | ❌ | −16.7 pts at 24, +1.4 at 560 | | [03](../playbook/03-statistics.md) |
| M2 | Repetition penalty 1.1 is a useful control | ❌ | flips 18 of 560 | too weak; pick one that changes answers | [03](../playbook/03-statistics.md) |
| M3 | Pairing survives batched decode on CUDA | ✅ | replies differ, right/wrong differs on 21 of 280 | | [06](../playbook/06-hosts-and-repeatability.md) |
| M4 | `weights revert` restores the checkpoint's replies on CUDA | ❌ | fresh against reverted 0 of 8, weights equal | memdoorllm #110, cause unknown; restart the server | [06](../playbook/06-hosts-and-repeatability.md) |
| M5 | A dev PASS predicts held-out | ❌ | P2 | | [03](../playbook/03-statistics.md) |
| M6 | Pairing by problem and seed adds power on the 27B's subset-sum replies (CUDA, 14 at a time) | ❌ | reply length correlation between arms 0.04; 47 of 100 answers flip, as two unrelated runs would; run-out overlap 14 against 13.3 expected | size such a run as two independent samples | [03](../playbook/03-statistics.md) |
| M7 | More replies at a time is safe on a card with more memory | ❌ | 27B on 80 GB: 20 at a time failed at 58 GB used; 14 ran 3 h 50 with no failure at up to 44 GB | memdoorllm #98; a retry at the failing setting only ever finishes short replies | [06](../playbook/06-hosts-and-repeatability.md) |
