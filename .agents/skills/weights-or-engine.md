---
name: weights-or-engine
description: How to tell whether bad replies (loops, repetition, wrong answers) come from memdoorllm or from the quantized checkpoint - the same weights in both engines, long sampled replies, the loop measure, what per-token scores can and cannot show, and how to choose another quantization
user-invocable: true
disable-model-invocation: false
---

# Bad replies: the engine or the weights

Two engines that load two quantizations of a model differ in two things. Until the same weights have run in both, a difference in their replies names neither. The measured case is finding 467 (`docs/performance.md`).

## The order of the checks

| # | Check | How | What it settles |
|---|---|---|---|
| 1 | Compare the two checkpoints | read the safetensors headers and `config.json`: dtype, bits, group size and method of every tensor family. "Both 4-bit" is not enough | whether the comparison is of engines at all |
| 2 | Measure the symptom | `scripts/ref/long_replies.py URL MODEL OUT P1.txt P2.txt` (4 seeds a prompt, 70,000 tokens, set the model's own sampling), then `scripts/ref/loop_ratio.py OUT/*.txt` | how often it happens, and from which character |
| 3 | Our weights in the other engine | rewrite our tensors in the layout it loads (below), same prompts, same sampling | it loops there too: the weights. It does not: the engine |
| 4 | Only if 3 names the engine | depth, half against f32, the sampler on the GPU against the CPU, the fast paths off (`docs/flags.md`) | which part |

For finding 467 check 4 was run before check 3, and found nothing.

## Running our weights in vLLM

| Step | Rule |
|---|---|
| Layout | take a checkpoint vLLM already loads as the template: its tensor names, shapes and config. Dequantize ours, store it at 8 bits where the template is quantized and BF16 where it is not |
| Rounding | print what the 8-bit copy loses against ours for every tensor family. It must be far under the 4-bit error (0.6% against about 11%) |
| Conventions | compare each family with the template's before a run: an MLX norm holds 1 + weight, a hyper-connection's `block_inject_weight` is the last rows of `input_mix_weight_down`, the n-gram table is split by head or by shard |
| Same request | the same rendered prompt, `temperature`, `top_p`, `top_k`, seeds and length |
| Save as it streams | write each reply to disk as it arrives (`long_replies.py` does). A script that saves at the end loses everything with the host |

## Traps

| Trap | What happened |
|---|---|
| Short replies | the loops began between 66,000 and 150,000 characters: a test of 6,000 tokens reads clean |
| One reply | 5 of 8 looped: one clean reply says little. Count them, and stop once the counts cannot be chance |
| Replies that end early | a reply of 2,000 characters cannot loop. Report it apart, not as clean |
| Per-token scores | each engine's text scores well under the weights that wrote it and badly under the other's (tokens outside the sampler's set: 0.2–0.6% against 2.1–2.6%). This shows that the weights differ, not which are at fault |
| "The same bits as one conversation alone" | proves the engine agrees with itself. It says nothing about the checkpoint |

## Choosing another quantization

| Check | Why |
|---|---|
| List the bits by tensor family | the experts and the n-gram table hold most of the bytes. 8 bits for the rest (projections, hyper-connections, output head) costs little memory. With those at 8 bits, 0 of 8 long replies looped against 5 of 8 (finding 469) |
| Compare it with the original weights | `scripts/ref/weight_error.py CHECKPOINT HF_REPO REGEX`: single tensors by HTTP range, the relative error, the columns far off. `Qwen4-35B-A3B-oQ4e-mtp` is 0.7–2.3% off where 4 bits are 9–12%, but its `input_mix_weight_up` is 41–43% off in layers 4, 10 and 13: 10 to 20 of 256 columns, by a method weighted by activations |
| Its size against the card | weights on the device, caches for the longest reply and the working reserve; a table read on the host does not count |
| How its tensors are laid out | Qwen's own layout and mlx-lm's differ in names, splits and norms (`blocks/published.go`). Compare every tensor as memdoorllm reads it with a conversion made apart from it, before a GPU is used: 2,223 tensors took 10 s on the host's CPU |
| Run check 2 on it | a lower weight error is a reason to try a checkpoint, not a result |
