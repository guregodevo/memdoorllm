# 01 Check the harness first

Four days of edit runs on the 4B measured a prompt bug. This page is the check that would have found it on day one.

## What happened

| Fact | Evidence |
|---|---|
| memdoorllm ended a thinking prompt at `<|im_start|>assistant\n` | `chat/chat.go` before memdoorllm #114 |
| Qwen3.5's own `chat_template.jinja` ends it with `<think>\n` | read on the 0.8B, 4B, 9B and Qwen3.8-27B; Qwen3's template does not |
| So the model chose at its first token whether to think | 22 of 40 replies ended under 2,048 tokens with empty `reasoning_content` |
| Which replies thought was not a property of the problem | same 280 problems and seeds, Mac against CUDA host: agree on 140 of 280 (kappa about 0); CUDA host against itself a day apart: 263 of 280 |
| The "fast" and "slow" modes fitted for days were "did not think" and "thought" | fast replies start "To find the bakery's profit…", slow ones "Here's a thinking process…" |

## What the settings alone give (Qwen3.5-4B-MLX-4bit, bakery problems)

| Setting | Problems | Cap | Right | Mean tokens |
|---|---|---|---|---|
| Thinking off | 280 | 2,048 | 77.9% | 836 |
| Thinking on, block left to the model | 280 | 2,048 | about 43% | about 1,450 |
| Thinking on, block left to the model | 280 | 16,384 | 79% | about 4,850 |
| Thinking on, block left to the model | 40 | 16,384 | 29 of 40 | 5,948 |
| Thinking on, block opened | same 40 | 16,384 | 35 of 40 (n small) | 9,604 |

A larger sample of the last row is in [cases/qwen3.5-4b.md](../cases/qwen3.5-4b.md).

## The check

| Step | How |
|---|---|
| 1. Render the prompt the harness sends | print the templated string for one request with thinking on and one with it off |
| 2. Render the model's own template for the same messages | `chat_template.jinja` or `tokenizer_config.json`, with `enable_thinking` true and false |
| 3. Compare the last tokens of the two | any difference at the end of the prompt decides how every reply starts |
| 4. Read ten replies in full | does each one think? is the thinking returned apart from the answer? |
| 5. Plot reply length | two clear groups with nothing between them: suspect a choice made at the first token |
| 6. Score thinking off | if it matches or beats thinking on at a small cap, the thinking path is broken or starved |

## On another model

Do steps 1 to 3 before the first scored run. They need no GPU and take minutes.
