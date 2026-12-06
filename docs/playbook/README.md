# Inference optimization playbook

What memdoorllm's experiments taught about making LLM inference fast and cheap, written as principles. Every principle names the measurement it rests on: a finding in `docs/performance.md` (finding N), a fact in `AGENTS.md`, or a pull request. A principle with no measurement behind it does not go here.

| Chapter | Question it answers |
|---|---|
| [01 Cost model](01-cost-model.md) | What a step costs, what the card allows, and when a number is good |
| [02 Measuring](02-measuring.md) | How to measure so the number is true, and the traps met so far |
| [03 Memory](03-memory.md) | Where a card's memory goes, a stream at a time |
| [04 Batched decode](04-batched-decode.md) | How several conversations share a step |
| [05 Prefill](05-prefill.md) | How a prompt is read, and why it sets the first token |
| [06 Kernels](06-kernels.md) | What ggml-cuda does, and how to change it |
| [07 Correctness](07-correctness.md) | How a faster path is proven to give the same answers |
| [08 Architectures](08-architectures.md) | What each family needs, and the checklist for a new one |
| [Flags](../flags.md) | Each fast path's switch, what it measured, and its default on each host |

## How to add to it

| Step | Rule |
|---|---|
| 1 | Measure first: a GPU run with its card, host, commit and command (`AGENTS.md` rules 5, 10, 14) |
| 2 | Record the number in `docs/performance.md`: a finding, or a row in the model's section |
| 3 | Write or change the principle here, citing the finding |
| 4 | A principle a later measurement contradicts is rewritten, not kept beside the new one |

The measured models so far: Qwen3.8-27B 4-bit (dense, hybrid: 48 gated delta net layers, 16 full attention) and Inkling 2 Mini 4-bit (mixture of experts, sliding and global attention, looped layers), on an RTX 5090 mostly.
