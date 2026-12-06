# Model editing playbook

What the weight-edit runs on memdoorllm taught (`memdoorllm serve --edit`, `memdoorllm eval`, `memdoorllm weights`). The inference playbook is [docs/playbook/](../playbook/README.md).

Field notes on editing the weights of a local model to make it answer better. Every claim has a run behind it or is marked. Started 2026-12-01 from the Qwen3.5-4B work of 2026-11-27 to 2026-12-01 (memdoor #390).

## Where things stand

| Finding | Evidence |
|---|---|
| No weight edit has been confirmed on a small model here | dt_bias +0.5 on the 4B: FAIL at a 2,048 cap (560 an arm), dev PASS and held-out FAIL at 16,384 (280 an arm), FAIL with the think block opened (280 an arm, p 0.45) |
| The paper's edit is not confirmed on its own model either | dt_bias +0.5 on the 27B, subset sum, 100 an arm at 16,384: 65 → 60, p 0.81, run-outs 35 → 38; too small to rule out the paper's +6.6 pts |
| The largest gain came from the harness, not from an edit | memdoorllm left the think block unopened; opening it took the 4B from 29 to 35 of 40 at a 16,384 cap (memdoorllm #114) |
| Accuracy on this testbed is set by whether a reply thinks and whether it finishes | every finished thinking reply is right; wrong answers are replies that did not think or ran out |
| Small samples mislead | the same edit read −16.7 pts at 24 problems, 0 at 144, +1.4 at 560 |

## Start

| You want to | Open |
|---|---|
| Know the order of work on a new model | [playbook/00-start-here.md](playbook/00-start-here.md) |
| Check the harness before blaming the model | [playbook/01-check-the-harness-first.md](playbook/01-check-the-harness-first.md) |
| Know what an edit can gain at best | [playbook/02-ceiling-and-budget.md](playbook/02-ceiling-and-budget.md) |
| Size a run and read its result | [playbook/03-statistics.md](playbook/03-statistics.md) |
| Edit a parameter (dt_bias) | [playbook/04-parameter-edits.md](playbook/04-parameter-edits.md) |
| Edit along a direction from hidden states | [playbook/05-direction-edits.md](playbook/05-direction-edits.md) |
| Run on a Mac or a rented GPU host | [playbook/06-hosts-and-repeatability.md](playbook/06-hosts-and-repeatability.md) |
| Find the command for a step | [playbook/07-tools.md](playbook/07-tools.md) |
| See whether an idea was already tried | [ledger/hypotheses.md](ledger/hypotheses.md) |
| Run an experiment so the result counts | [protocol/experiment-rules.md](protocol/experiment-rules.md) |
| Record a run | [protocol/entry-template.md](protocol/entry-template.md) |
| Read the full history of one model | [cases/qwen3.5-4b.md](cases/qwen3.5-4b.md), [cases/qwen3.8-27b.md](cases/qwen3.8-27b.md) |

## Layout

```
playbook/   8 pages by topic, each ends with what to do on another model
ledger/     every hypothesis tried, with verdict, numbers and when to revisit
protocol/   the rules of a run and the format of a record
cases/      one file per model: the dated log of runs
```

## Evidence labels

| Label | Meaning |
|---|---|
| (none) | a real run, with its size given |
| (ext) | someone else's number, not reproduced here |
| (calc) | a calculation or a fit |
| (n small) | fewer than 100 problems an arm; a direction, not a result |
| (inferred) | a reading of the data that was not tested directly |

## How to add to it

| Rule | Detail |
|---|---|
| A run is recorded the day it ends | one entry in the model's case file ([protocol/entry-template.md](protocol/entry-template.md)), then the ledger row, then the chapter if a rule changed |
| The ledger is the index | one row per hypothesis; a later run edits the row and keeps the earlier numbers |
| A verdict names its conditions | model, quant, cap, problems an arm, backend, memdoorllm revision |
| A reversed verdict keeps both records | link the two dated entries; say what changed |
| No guess | a cause that was not tested is marked (inferred) or "unknown" |
| Partial tallies are not results | a mid-run count over-represents short replies; interpret at the end |
| Raw results stay outside | the `~/memdoor-coder/...` folders named in the case files are on the host that ran them, not in this repository |
