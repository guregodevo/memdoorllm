# 07 Tools

| Step | Command | Source |
|---|---|---|
| Serve with edits on | `MEMDOORLLM_PARALLEL=8 memdoorllm serve --edit --model Qwen3.5-4B-MLX-4bit` | memdoorllm #70 |
| List weights and edits | `GET /v1/weights`, `GET /v1/weights/{name}` | memdoorllm #70 |
| Shift | `memdoorllm weights shift --match REGEX --by X` | memdoorllm #72 |
| Project | `POST /v1/weights/{name}/project` | memdoorllm #70 |
| Revert, save, load | `memdoorllm weights revert / save / load` | memdoorllm #72 |
| Read hidden states | `POST /v1/hidden` with `messages`, `reasoning_effort`, `prefix`, `layers`, `last` | memdoorllm #111 |
| Score | `memdoorllm eval --problems P.jsonl --seed S --max-tokens N --parallel K --out SCORE.json` | memdoorllm #72, #97 |
| Thinking off | `memdoorllm eval --effort none …` | |
| Compare two arms | `memdoorllm eval compare BASE.json EDIT.json` | memdoorllm #74 |
| Score at smaller caps | `memdoorllm eval curve --budgets … SCORE.json` | memdoorllm #99 |
| Read wrong answers | `memdoorllm eval failures SCORE.json` | memdoorllm #74 |
| Leave the think block to the model | `MEMDOORLLM_OPEN_THINK=0` | memdoorllm #114 |
| The whole protocol as a workflow | `memdoor workflow run weight-edit` (settings, checkpoint, optional ceiling, control, edit, judge, held-out on a PASS, report) | memdoor #413, #416, #424 |
| Rent a host with memdoorllm and the model | `hyperscalr up --with memdoorllm --memdoorllm-ref COMMIT --model … --replace-after 15m` | hyperscalr #24 |

Sampling defaults of `memdoorllm eval`: temperature 0.6, top_p 0.95, top_k 20, effort high (the paper's settings).
