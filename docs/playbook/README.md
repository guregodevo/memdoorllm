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

## Rules for any model

These hold whatever the architecture. Start a new model's work with them; each links to the principles and findings behind it.

### Rule 1: copy free, read once

Every value a step needs is read from memory once and written once. A copy that only moves or reorders values, and a second read of an operand a kernel already had, are work the model does not need. Removing one changes no value, so a bit-for-bit test proves it (1.10).

| Pattern | Do instead | Evidence |
|---|---|---|
| A cut (slice) of a computed tensor whose readers take strides | A view; most of ggml-cuda's readers take strides (6.25) | Finding 294: a read 122 → 118.6 ms |
| A reorder, then a type cast | One copy of the permuted view, converting as it writes | Finding 292 |
| A result grown by a chain of concats | Each piece written once into its place | Finding 291: an output written 4.9 times, 2.8 GB a read |
| A small batched product a library runs one block a batch | One product of the batches stacked, the results read back as a view | Finding 289: a burst of 40 +1.8% |
| A kernel whose blocks each re-read the same weight | Count the bytes it reads against its inputs' bytes before writing it (4.59) | Finding 289: 71 MB read for 2.9 MB of inputs, 19% slower |
| `ggml_cont` on a tensor that is already contiguous | Copy only what is not contiguous | 6.25 |
| A pass that subtracts a per-row constant from a product's output | One more term of the product: a column of -1s in the weight, the constant as one more input value (4.62) | Finding 297: a burst of 40 +1.9% |
| An add of a residual after a kernel that writes the other operand | The residual read and added inside that kernel's write | Finding 298: 88 kernels a step |
| A second kernel that reads again what the first just chose (indices, then the values at them) | The values written by the threads that chose, in the second kernel's order of operations | Finding 299: 48 kernels a step |

How to find a copy and prove its removal:

| Step | What | Principle |
|---|---|---|
| 1 | Count the graph's copy nodes (copy, cont, concat, repeat, get/set rows) by call site and bytes written, for one prompt read and one step | 4.60 |
| 2 | Keep only those a trace shows running: ggml-cuda fuses some chains, whose copies never run | 4.60 |
| 3 | Remove the copy where it is asked for: a copy whose tensor the program still holds still runs | 4.61 |
| 4 | Test the result bit for bit against the copy's, on the CPU and the GPU | 1.10, 07 |
| 5 | Bound the gain by the trace; when the bound is under the spread of the cell's runs, do not buy runs for it | 2.17 |
| 6 | Check the batched path keeps the view: a reshape that cannot keep it copies again | 5.30 |

### Other rules

| Rule | Principle |
|---|---|
| The arithmetic first: a kernel's bytes against the card's bandwidth, its FLOPs against the roofline, its threads against its work | 1.8, 4.56, 4.59 |
| A fast path measured on one model is tried on the next before new work on the same op | 4.52 |
| Before porting a faster kernel, time it with the missing part left out | 4.57 |
| Idle GPU time in a trace is not host wait: replay the graph before moving work off the launch path | 4.58 |

## How to add to it

| Step | Rule |
|---|---|
| 1 | Measure first: a GPU run with its card, host, commit and command (`AGENTS.md` rules 5, 10, 14) |
| 2 | Record the number in `docs/performance.md`: a finding, or a row in the model's section |
| 3 | Write or change the principle here, citing the finding |
| 4 | A principle a later measurement contradicts is rewritten, not kept beside the new one |

The measured models so far: Qwen3.8-27B 4-bit (dense, hybrid: 48 gated delta net layers, 16 full attention) and Inkling 2 Mini 4-bit (mixture of experts, sliding and global attention, looped layers), on an RTX 5090 mostly.
