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
| [09 Serving with gpudoor](09-serving-with-gpudoor.md) | How a change reaches a person on a rented card, and what proves it did |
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

## What the Inkling 2 work taught

From 2026-12-13 to 2026-12-15 Inkling 2 Mini went from no cell ahead of vLLM 0.34.1rc0 to three of eight ahead in both rounds, on one RTX 5090. The rules below are written for any model; the evidence is Inkling 2's.

| Date | Main | One stream | Burst of 40 | 4 streams | Finding |
|---|---|---|---|---|---|
| 2026-12-13 | 2a252b9 | 95–96% | 97% | 91% | 283 |
| 2026-12-14 | e809650 | 100.2–100.5% | 106.6–107.3% | 94–95% | 304 |
| 2026-12-14 | 5e6e6f3 | 104.0–104.1% | 110.3–110.6% | 96.9–99.2% | 332 |
| 2026-12-15 | 64b5fb3 | 116.1–116.2% | 114.8–115.4% | 105.5–105.8% | 362, [benchmarks](../benchmarks.md) |

The two servers load different checkpoints. memdoorllm's keeps the attention projections in 4 bits, vLLM's in BF16, and most of the lead at one and four streams is that (finding 368, 2.18). The lead at a burst of 40 is not explained yet: vLLM's last first token there is 12.2 s against a median of 1.5 s.

| Rule | What it took | Principles |
|---|---|---|
| Count a step's kernels before timing any one of them. A chain of small kernels costs its launches: fuse each chain into one kernel that reads its inputs once | The keys' and values' write 4 kernels to 1 (finding 345), the dynamic convolution 9 to 1, 144 kernels a step (361), the gates' start 5 to 1 (358), the norm after the gates (333), the relative bias table (315) | 6.22, 4.60, 4.71, 4.85, 4.97, 4.102, 4.105 |
| Port the leading engine's kernel design, not the library's general kernel | vLLM's `_rel_attention_kernel` in CUDA: a prompt read 99.5 → 86.1 ms, its attention 18.6 → 7.2 ms (303); its grouping in decode, 3 query heads reading a key head's cells once (346) | 4.64, 4.98 |
| A kernel of your own joins the library's launch chain. One launched outside it breaks programmatic dependent launch | 23 of our kernels broke the chain about 600 times a step; PDL is worth 2.1% at one stream (355) | 4.101 |
| Everything a step computes must have a reader, at the precision the card runs fast | The sampler took FP64 `exp` on GeForce (1/64 rate): 54 µs a step (307); the top-k read each row 5 times: 108 µs (308); a softmax no run read (362) | 4.66, 4.67, 4.106 |
| A kernel does no work past the end of its data | ggml's NVFP4 MMQ multiplied 11–33% padding past a row's end (337) | 4.89 |
| Read the library's dispatch limits against your shapes. They were tuned on other models | Few-row MMQ stopped at 24 rows (284); odd K units refused it (314); the expert vector kernel's limit of 8 rows (353) | 4.55, 4.70, 4.100 |
| Products that share an input share its quantize | Keys with their convolution weights, values with theirs: one product each (324) | 4.112 |
| GPU idle between kernels is host work: find it with a CPU profile, cache it, overlap it | A dlopen a node: 0.34 s of 12 s (319); a flush computes while the host records the next (330); a staged input that was a copy of another, now a view (316) | 4.58, 4.72, 4.74, 4.83 |
| Copy free, read once (Rule 1) | Prompt read 85.4 → 78.0 ms from copies, the dynamic convolution, the convolution tail and the expert sort (340–343) | Rule 1 |

What did not work, each measured:

| Tried | Measured | Finding, principle |
|---|---|---|
| Kept allocators across batches | 8 agents −4%: kept buffers took the room a prompt joins with | 335, 4.87 |
| A new expert kernel modelled on vLLM's | as fast as ggml's on the same routing; nothing to win | 366, 4.110 |
| Mixed prefill and decode | 8 agents −3 to −6%: a read already touches every expert | 367, 4.111 |
| A graph captured the first time it runs | the host's launch time moved to graph instantiation: reads 156–161 → 156–175 ms | 331, 4.84 |

## How to add to it

| Step | Rule |
|---|---|
| 1 | Measure first: a GPU run with its card, host, commit and command (`AGENTS.md` rules 5, 10, 14) |
| 2 | Record the number in `docs/performance.md`: a finding, or a row in the model's section |
| 3 | Write or change the principle here, citing the finding |
| 4 | A principle a later measurement contradicts is rewritten, not kept beside the new one |

The measured models so far: Qwen3.8-27B 4-bit (dense, hybrid: 48 gated delta net layers, 16 full attention) and Inkling 2 Mini 4-bit (mixture of experts, sliding and global attention, looped layers), on an RTX 5090 mostly.
