# 05 Direction edits

An edit of this kind removes or adds a direction in the residual stream. None has been run here. This page is the plan and what exists for it.

## Known from the literature (ext)

| Method | Detail |
|---|---|
| The paper's projection (arXiv:2611.21885) | W − 0.05·uuᵀW on layer 8's output matrices of the 27B; u from hidden states, finished answers against answers that ran out |
| ThinkEdit, activation steering | a direction for short against long reasoning |

## What exists

| Piece | State |
|---|---|
| Read hidden states | `POST /v1/hidden` on `memdoorllm serve --edit` (memdoorllm #111): the state after chosen blocks at a prompt's last tokens; checked on the Mac 4B, not on CUDA |
| Project a weight | `POST /v1/weights/{name}/project` (memdoorllm #70) |
| A direction | not computed yet |

## Plan, in order

| Step | Test | Stop if |
|---|---|---|
| 1 | Collect states at the end of the prompt and at fixed points in the thinking, for replies that finish and replies that run out | the two groups are under 30 replies each |
| 2 | Fit u on half the problems (mean difference); check it separates the other half | separation on unseen problems is at chance |
| 3 | Dose-response: project at 3 strengths, watch the share that runs out on 40 problems | no monotone trend |
| 4 | Fix one strength, then the dev and held-out protocol of [03](03-statistics.md) | |

The earlier idea of predicting "fast against slow" from early states is dropped: that split was the first-token choice to think ([01](01-check-the-harness-first.md)).
