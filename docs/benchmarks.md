# Benchmarks

memdoorllm next to Ollama, llama.cpp and vLLM. Findings and run numbers (r61, r106) are in [performance.md](performance.md).

## Headline results

4-bit weights, one host, one server at a time. Versions, commands and every
other row are in the sections below.

| | memdoorllm | Next to |
|---|---|---|
| Muse Glimmer 30B, RTX 5090: one stream | 78.0 tok/s | vLLM 0.34.0: 63.4 |
| Muse Glimmer 30B, RTX 5090: a burst of 40 | 903.7 tok/s | vLLM 0.34.0: 706.8 |
| Muse Glimmer 30B, RTX 5090: 8 agents | 424.1 tok/s | vLLM 0.34.0: 413.1 |
| Qwen3.8-27B, RTX 5090: 8 coding agents, calls in 300 s | 144–149 | vLLM 0.34.0: 80–83 |
| Inkling 2 Mini, RTX 5090: one stream | 199.0 tok/s | vLLM 0.34.1rc0: 171.2 |
| Inkling 2 Mini, RTX 5090: 64 short prompts at once | 1,083.9 tok/s | vLLM 0.34.1rc0: 2,453.3 |
| Qwen4-35B-A3B, RTX 3090: 7 agents on one 9,000-word prompt ([how](serve.md#agents-that-share-a-prompt)) | 206 tok/s | memdoorllm with a copy each: 147 |
| Qwen3.8-27B, A100: one stream | 55.2 tok/s | llama.cpp: 51.2 |
| Qwen3-8B, M4 Mac 16 GB: decode | 22.8 tok/s | llama.cpp: 19.9, Ollama: 20.3 |

Where it is behind: many short requests at once and steady arrivals. With 64
prompts in flight vLLM produced 2.3× more tokens a second (Inkling 2 Mini,
RTX 5090); on 40 short prompts and arrivals one a second memdoorllm was at
89–94% of vLLM. More: [When to use something else](#when-to-use-something-else).

## One request at a time

Each row is one machine, one server at a time, 4-bit weights, versions and
commands in [bench/mlx.md](../bench/mlx.md) and [docs/backends.md](backends.md):

| | memdoorllm | llama.cpp | Ollama |
|---|---:|---:|---:|
| Qwen3-8B, M4 Mac 16 GB: prefill 600 tokens | 224.2 tok/s | 219.5 tok/s | 216.4 tok/s |
| Qwen3-8B, M4 Mac 16 GB: prefill 9,000 tokens | 195.0 tok/s | 174.4 tok/s | 154.5 tok/s |
| Qwen3-8B, M4 Mac 16 GB: decode | 22.8 tok/s | 19.9 tok/s | 20.3 tok/s |
| Qwen3.5-9B, M4 Mac 16 GB: decode | 19.9 tok/s | 18.5 tok/s | not measured |
| Qwen3-8B, GitHub runner, 4 vCPU: prefill / decode | 12 / 5.6 tok/s | not measured | 12.6 / 4.45 tok/s |
| Qwen3-8B, NVIDIA L4: decode | 43.2 tok/s | 47.0 tok/s | not measured |
| Qwen3.8-27B, NVIDIA A100: decode | 55.2 tok/s | 51.2 tok/s | not measured |
| Qwen3.8-27B, NVIDIA A100: prefill 1,500 tokens | 1,106 tok/s | 1,170 tok/s | not measured |
| Qwen3-8B, NVIDIA A100: decode | 146.0 tok/s | 138.5 tok/s | not measured |
| Inkling 2 Mini, RTX 5000 Ada 32 GB: decode | 62.0 tok/s | not measured | 58.3 tok/s |
| Inkling 2 Mini, RTX 5000 Ada 32 GB: decode after a 13,000-token prompt | 51.1 tok/s | not measured | 49.9 tok/s |
| Inkling 2 Mini, RTX 5000 Ada 32 GB: prefill 3,200 tokens | 1,041 tok/s | not measured | 1,219 tok/s |
| Inkling 2 Mini, RTX 5000 Ada 32 GB: prefill 13,000 tokens | 807 tok/s | not measured | 1,147 tok/s |

On the Mac, memdoorllm runs `mlx-community`'s 4-bit weights (4.3 GB for the 8B)
and llama.cpp and Ollama the Q4_K_M GGUF (5.2 GB). Decode reads every weight
once per token, so part of the decode lead is the smaller file. On Inkling 2
Mini, memdoorllm runs `mlx-community/Inkling-2-Mini-4bit` (23.0 GB on the GPU) and
Ollama its own 4-bit GGUF with a 16k context (21.9 GB, all of it on the GPU).

## Many requests on one GPU, next to llama.cpp

Many requests at once on one GPU, next to llama.cpp's server (`llama-server`,
upstream 05b9db8 of 2026-12-03, `unsloth/Qwen3.8-27B-UD-Q4_K_M`, 20 slots,
flash attention): both on one RTX 5090 host, one after the other, memdoorllm with
no flag set ([docs/performance.md](performance.md), finding 105, r84):

| | memdoorllm | llama.cpp |
|---|---:|---:|
| Qwen3.8-27B, RTX 5090: 20 streams, ~1,100-token prompts, 1,024 tokens out | 644.9 / 648.6 tok/s | 508.1 / 506.3 tok/s |
| Qwen3.8-27B, RTX 5090: 20 requests, one every 1.5 s, 512 tokens out | 258.7 / 259.3 tok/s | 250.0 / 274.0 tok/s |
| Qwen3.8-27B, RTX 5090: one ~1,100-token prompt, served | 391 ms | 431 ms |

llama.cpp's own `llama-batched-bench` on that host: 20 sequences decode at
829.5 tok/s (a 24.1 ms step, memdoorllm's is 21.1 ms, r82), one at 77.6 tok/s.
Its second staggered run is the better one because a stream stalled 1.3 s in
the first. The host's CPU (EPYC 9755) slows memdoorllm: the same memdoorllm did 751
tok/s in a burst of 20 on a Ryzen 9 9950X3D host (r81).

## Next to vLLM

Muse Glimmer 30B next to vLLM 0.34.0, on this branch (f102dd6, PR #450, no flag
set), each server timed once done warming up (`scripts/bench/lib.sh` `warm`:
memdoorllm 4 passes the first time, 304 s, its JIT kernels compiled and tuned on
a fresh cache; vLLM 1 pass), one RTX 5090 at 500 W (Ryzen 7 7800X3D),
`scripts/bench/vs-vllm.sh`, two rounds alternated with the same clients and
seeds, 2026-12-18 ([docs/performance.md](performance.md), finding 397).
memdoorllm `RadixArk/Muse-Glimmer-q4-MLX` (MLX 4-bit, groups of 64), read from
its config and tensors with no code of its own (finding 396); vLLM
`cyankiwi/Muse-Glimmer-30B-AWQ-INT4` (AWQ 4-bit, groups of 32, Marlin kernels)
`--max-model-len 4096 --gpu-memory-utilization 0.92 --max-num-seqs 64`:

| Muse Glimmer 30B, RTX 5090 | memdoorllm (f102dd6) | vLLM 0.34.0 |
|---|---:|---:|
| One stream, 1,100 words in, 512 out | **78.0, 77.7 tok/s** | 63.4, 63.3 tok/s |
| The same: first token | **0.28 s** | 0.31 s |
| 4 streams | **261.1, 261.3 tok/s** | 227.2, 227.1 tok/s |
| A burst of 8 | **445.9, 447.1 tok/s** | 367.7, 367.4 tok/s |
| A burst of 40 | **903.7, 903.9 tok/s** | 706.8, 706.8 tok/s |
| The same: first token, median | **6.10, 6.08 s** | 6.74, 6.74 s |
| 40 short prompts | **1,670.1, 1,672.1 tok/s** | 1,484.8, 1,484.8 tok/s |
| 12 short prompts | **818.4, 816.9 tok/s** | 713.0, 713.2 tok/s |
| The same: first token, median | **0.38, 0.40 s** | 0.58, 0.58 s |
| 20 requests, one a second, 512 out | **389.6, 389.7 tok/s** | 363.2, 363.1 tok/s |
| The same: a stream's longest gap, median | **0.146 s** | 0.282 s |
| 8 agents, 6 turns of 96 tokens | **424.1, 418.6 tok/s** | 413.1, 412.8 tok/s |
| The same: a turn, median | 1.76, 1.82 s | 1.78, 1.78 s |
| GPU memory after the cells | **20.6 GB** | 29.0 GB (it takes 92% of the card at start) |

memdoorllm leads every cell in tokens a second (101–128%), in both rounds, and
its first token is as early or earlier. The two checkpoints are other 4-bit
quantizations of one model: on four texts (prose, code, facts, 1,163 tokens of a
long text) memdoorllm's perplexities are 7.1444, 2.0115, 4.6339 and 1.1381,
vLLM's 7.2516, 2.0220, 4.5288 and 1.1332 (`TestADescribedModelReadsTextsAsVLLM`,
`scripts/ref/vllm_nll.py`). vLLM 0.35.0 did not start on this host (a kernel's
PTX newer than its driver). memdoorllm draws from the model's
`generation_config.json`; both clients ask for temperature 1.0.

Next to vLLM 0.34.0 again, on this branch (d1adcb0, no flag set), each server
timed once done warming up (`scripts/bench/lib.sh` `warm`: warm-up passes until
one adds no kernel compiled or tuned to the server's log; memdoorllm 1 pass, its
JIT plans on disk; vLLM 2, two Triton kernels compiled in the first), one
RTX 5090 at 500 W (Ryzen 7 7800X3D), `scripts/bench/vs-vllm.sh`, two rounds
alternated with the same clients and seeds, 2026-12-18
([docs/performance.md](performance.md), finding 387). memdoorllm
`mlx-community/Qwen3.8-27B-4bit`; vLLM `cyankiwi/Qwen3.8-27B-AWQ-INT4`
`--max-model-len 4096 --gpu-memory-utilization 0.92 --max-num-seqs 64`:

| Qwen3.8-27B, RTX 5090 | memdoorllm (d1adcb0) | vLLM 0.34.0 |
|---|---:|---:|
| One stream, 1,100 words in, 512 out | **84.0, 84.0 tok/s** | 74.6, 74.6 tok/s |
| 4 streams | **272.2, 270.9 tok/s** | 242.5, 242.2 tok/s |
| A burst of 8 | **446.1, 444.8 tok/s** | 425.4, 425.4 tok/s |
| A burst of 40 | **677.9, 676.7 tok/s** | 638.9, 638.9 tok/s |
| The same: first token, median | 21.14, 21.18 s | **6.70, 6.70 s** |
| 40 short prompts | 996.0, 993.9 tok/s | 993.0, 992.5 tok/s |
| The same: first token, median | 11.23, 11.25 s | **1.26, 1.26 s** |
| 12 short prompts | **768.6, 773.1 tok/s** | 751.4, 751.7 tok/s |
| 20 requests, one a second, 512 out | **392.4, 392.2 tok/s** | 385.1, 385.0 tok/s |
| The same: first token, median | 0.385 s | **0.327 s** |
| 8 agents, 6 turns of 96 tokens | **416.1, 404.8 tok/s** | 312.4, 322.6 tok/s |
| The same: a turn, median | **1.62, 1.61 s** | 2.51, 2.33 s |
| GPU memory after the cells | **24.5–25.0 GB** | 29.0 GB |

memdoorllm leads every cell in tokens a second (100–130%). Its first token is
later where 40 requests arrive together: it takes 20 streams by default on a
32 GB card, so the second 20 wait for the first 20 replies (at 40 streams the
burst of 40's first token median is 6.2 s, finding 384), and it reads each
prompt alone where vLLM reads several in one forward.

Next to vLLM 0.34.0 (AWQ INT4, Marlin kernels) on one GPU: memdoorllm v0.1.30 as
released (`install.sh` with `MEMDOORLLM_CUDA=1`, no flag set) and vLLM on one
RTX 5090 host (EPYC 9474F), one at a time, alternating, four runs each and
three of the agents, 2026-12-05 ([docs/performance.md](performance.md),
finding 127, r106):

| Qwen3.8-27B, RTX 5090 | memdoorllm v0.1.30 | vLLM 0.34.0 |
|---|---:|---:|
| 8 coding agents, 300 s (r83's trace): calls | **144, 149, 149** | 80, 80, 83 |
| The same: median call | **13.8–15.2 s** | 29.6–29.9 s |
| The same: output | **42.1–43.9 tok/s** | 37.1–40.4 tok/s |
| The same: failed calls | 0 | 0 |
| One stream, ~1,100-token prompt, 1,024 tokens out | **78.0 tok/s** (78.0–78.0) | 75.7 tok/s (75.5–75.7) |
| A stream's decode with 20 decoding | 45.5 tok/s (45.4–45.7) | 45.6 tok/s (45.5–45.7) |
| Peak GPU memory, 20 streams | **27.8–28.0 GB** | 28.9 GB |
| 20 streams, ~1,100-token prompts, 1,024 tokens out | 707.0 tok/s (704.2–709.8) | 776.4 tok/s (775.5–778.2) |
| 20 streams: the last first token | 7.4–7.5 s | 6.3–6.4 s |
| 20 requests, one every 1.5 s, 512 tokens out | 276.1 tok/s (275.1–277.0) | 283.8 tok/s (283.7–283.8) |
| The same: first token, median | 0.49–0.52 s | 0.35–0.36 s |
| The same: a stream's longest gap, median | 0.45–0.46 s | 0.17 s |

8 coding agents make 1.8 times the calls. Each conversation keeps its slot, and
one that waits for its next call is moved to host memory when the card fills
and brought back, not read again (findings 121, 123). memdoorllm's replies there
are shorter, 88 tokens a call against 142 (two 4-bit quantizations of the
model, temperature 0.7), so the output tokens are 43 against 38 a second. The
agents fill the card (32.1 GB against vLLM's 29.0) and take host memory beside
it. One stream decodes faster than vLLM's, a stream among 20 as fast, and the
card holds about 1 GB less at 20 streams. vLLM leads in a burst of 20 (memdoorllm
at 91%) and where prompts arrive while others decode: it reads prompt chunks
inside its decode steps, so a stream stops 0.17 s for a new prompt where
memdoorllm's stops 0.45 s.

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-15, last,
memdoorllm main 64b5fb3 (finding 362 after main 64ae117: the candidates'
probabilities computed only for runs that read them) with no flag set,
alternated twice, the same procedure (finding 332). Ahead in both rounds: one
stream, by 16.1–16.2%, the burst of 40, by 14.8–15.4%, and 4 streams, by
5.5–5.8%. Every cell is within the spread of the rounds on 64ae117. With 8
agents memdoorllm was ahead in the first round and behind in the second:
vLLM's first round had a turn of 2.54 s. The host's load average was 2.1 and
2.2 during memdoorllm's rounds, 1.3 and 1.5 during vLLM's. The two servers load different checkpoints: memdoorllm's
(`mlx-community/Inkling-2-Mini-4bit`) keeps the attention projections in 4
bits, vLLM's (`thinkingmachines/Inkling-2-Mini`) in BF16. Both are bound by
the GPU at one and four streams, and most of the lead there is the smaller
reads of the 4-bit projections (finding 368).

| Inkling 2 Mini, RTX 5090, 2026-12-15 | memdoorllm main 64b5fb3 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **199.0 / 198.9 tok/s** | 171.2 / 171.3 tok/s | 116.1–116.2% |
| The same: a stream's own rate | **209.5 / 209.4 tok/s** | 175.6 / 175.7 tok/s | 119.2–119.3% |
| The same: first token | 0.13 / 0.13 s | **0.08 / 0.08 s** | |
| 4 streams | **474.1 / 467.8 tok/s** | 448.3 / 443.4 tok/s | 105.5–105.8% |
| The same: first token, median | 0.43 / 0.44 s | **0.27 / 0.27 s** | |
| A burst of 8 | 629.3 / 631.0 tok/s | **689.7 / 678.6 tok/s** | 91.2–93.0% |
| The same: a stream's own rate | 90.5 / 90.7 tok/s | **93.7 / 92.0 tok/s** | |
| The same: first token, median | 0.84 / 0.84 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,328.1 / 1,329.6 tok/s** | 1,150.6 / 1,158.0 tok/s | 114.8–115.4% |
| The same: first token, median | 3.92 / 3.93 s | **1.49 / 1.49 s** | |
| The same: first token, last stream | **3.93 / 3.93 s** | 12.23 / 12.23 s | |
| 40 short prompts (100 tokens, 500 out) | 1,909.2 / 1,905.8 tok/s | **2,148.8 / 2,136.4 tok/s** | 88.8–89.2% |
| The same: first token, median | 0.82 / 0.85 s | **0.33 / 0.33 s** | |
| 12 short prompts | 937.2 / 953.1 tok/s | **1,049.6 / 1,050.2 tok/s** | 89.3–90.8% |
| The same: a stream's own rate | 82.6 / 84.0 tok/s | **89.4 / 89.5 tok/s** | |
| The same: first token, median | 0.33 / 0.32 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 418.9 / 418.5 tok/s | **445.5 / 444.7 tok/s** | 94.0–94.1% |
| The same: first token, median | 0.16 / 0.16 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.121 / 0.122 s | **0.044 / 0.043 s** | |
| 8 agents, 6 turns of 96 tokens | 631.8 / 624.4 tok/s | 597.1 / 749.7 tok/s | 105.8% / 83.3% |
| The same: a turn, median | 1.21 / 1.24 s | 1.05 / 1.03 s | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-15,
memdoorllm main 64ae117 (finding 361 after main 524242b: a decode step's
dynamic convolution in one kernel) with no flag set, alternated twice, the
same procedure (finding 332). Ahead in both rounds: one stream, by
16.7–16.9%, the burst of 40, by 13.4–14.4%, and 4 streams, by 3.8–7.4%. One
stream moved 1.2 points further ahead and 12 short prompts 1.1–1.3 points
closer; the other cells are within the spread of the rounds on 524242b. The host's load
average was 0.9 and 2.1 during memdoorllm's rounds, 1.1 and 1.3 during
vLLM's.

| Inkling 2 Mini, RTX 5090, 2026-12-15 | memdoorllm main 64ae117 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **200.1 / 199.8 tok/s** | 171.2 / 171.2 tok/s | 116.7–116.9% |
| The same: a stream's own rate | **210.6 / 210.2 tok/s** | 175.6 / 175.7 tok/s | 119.6–119.9% |
| The same: first token | 0.13 / 0.12 s | **0.08 / 0.08 s** | |
| 4 streams | **466.6 / 473.6 tok/s** | 449.7 / 440.9 tok/s | 103.8–107.4% |
| The same: first token, median | 0.44 / 0.43 s | **0.27 / 0.27 s** | |
| A burst of 8 | 637.4 / 623.4 tok/s | **717.2 / 678.4 tok/s** | 88.9–91.9% |
| The same: a stream's own rate | 91.8 / 89.6 tok/s | **97.7 / 91.9 tok/s** | |
| The same: first token, median | 0.84 / 0.84 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,320.1 / 1,316.5 tok/s** | 1,153.6 / 1,160.7 tok/s | 113.4–114.4% |
| The same: first token, median | 3.93 / 3.93 s | **1.48 / 1.49 s** | |
| The same: first token, last stream | **3.94 / 3.94 s** | 12.23 / 12.26 s | |
| 40 short prompts (100 tokens, 500 out) | 1,894.0 / 1,895.8 tok/s | **2,156.6 / 2,141.7 tok/s** | 87.8–88.5% |
| The same: first token, median | 0.83 / 0.82 s | **0.33 / 0.33 s** | |
| 12 short prompts | 943.3 / 951.8 tok/s | **1,029.9 / 1,044.6 tok/s** | 91.1–91.6% |
| The same: a stream's own rate | 83.2 / 83.2 tok/s | **87.7 / 89.0 tok/s** | |
| The same: first token, median | 0.33 / 0.29 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 418.4 / 417.3 tok/s | **445.1 / 445.0 tok/s** | 93.8–94.0% |
| The same: first token, median | 0.16 / 0.16 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.122 / 0.121 s | **0.044 / 0.043 s** | |
| 8 agents, 6 turns of 96 tokens | 621.9 / 620.1 tok/s | **737.7 / 743.0 tok/s** | 83.5–84.3% |
| The same: a turn, median | 1.24 / 1.25 s | **1.04 / 1.04 s** | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-15,
memdoorllm main 524242b (findings 358 and 359 after main 80e7ecc: the gates'
down projection in one kernel, the queries' clips in the cell kernel) with no
flag set, alternated twice, the same procedure (finding 332). Ahead in both
rounds: one stream, by 15.5–15.7%, the burst of 40, by 13.4–13.7%, and 4
streams, by 4.0–6.0%. Every cell vLLM leads moved 0.6–3.5 points closer. The
host's load average was 2.0 and 1.2 during memdoorllm's rounds, 1.3 and 1.2
during vLLM's.

| Inkling 2 Mini, RTX 5090, 2026-12-15 | memdoorllm main 524242b | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **198.1 / 197.8 tok/s** | 171.2 / 171.2 tok/s | 115.5–115.7% |
| The same: a stream's own rate | **208.5 / 208.4 tok/s** | 175.6 / 175.7 tok/s | 118.6–118.7% |
| The same: first token | 0.13 / 0.13 s | **0.08 / 0.08 s** | |
| 4 streams | **466.5 / 459.6 tok/s** | 440.1 / 442.0 tok/s | 104.0–106.0% |
| The same: first token, median | 0.44 / 0.43 s | **0.27 / 0.26 s** | |
| A burst of 8 | 635.5 / 632.7 tok/s | **680.7 / 703.5 tok/s** | 89.9–93.4% |
| The same: a stream's own rate | 91.5 / 91.1 tok/s | **92.4 / 95.7 tok/s** | |
| The same: first token, median | 0.84 / 0.85 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,306.0 / 1,311.8 tok/s** | 1,151.9 / 1,153.7 tok/s | 113.4–113.7% |
| The same: first token, median | 4.03 / 4.03 s | **1.49 / 1.49 s** | |
| The same: first token, last stream | **4.04 / 4.04 s** | 12.21 / 12.27 s | |
| 40 short prompts (100 tokens, 500 out) | 1,887.6 / 1,890.8 tok/s | **2,145.2 / 2,151.6 tok/s** | 87.9–88.0% |
| The same: first token, median | 0.82 / 0.81 s | **0.33 / 0.33 s** | |
| 12 short prompts | 932.8 / 930.9 tok/s | **1,032.5 / 1,034.8 tok/s** | 90.0–90.3% |
| The same: a stream's own rate | 82.3 / 82.1 tok/s | **87.9 / 88.1 tok/s** | |
| The same: first token, median | 0.32 / 0.33 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 416.9 / 417.4 tok/s | **444.3 / 444.6 tok/s** | 93.8–93.9% |
| The same: first token, median | 0.16 / 0.16 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.123 / 0.122 s | **0.044 / 0.044 s** | |
| 8 agents, 6 turns of 96 tokens | 627.8 / 620.4 tok/s | **736.8 / 748.7 tok/s** | 82.9–85.2% |
| The same: a turn, median | 1.22 / 1.23 s | **1.05 / 1.03 s** | |
| GPU memory at the end | 27,906 / 27,932 MiB | 28,566 / 28,566 MiB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-15, later,
memdoorllm main 80e7ecc (finding 355 after main 625a39c: memdoorllm's own
kernels launched with programmatic dependent launch) with no flag set,
alternated twice, the same procedure (finding 332). Ahead in both rounds: one
stream, by 11.0–11.3%, the burst of 40, by 13.1%, and 4 streams, by 0.4–2.2%.
The burst of 8 moved 1.8–2.5 points closer. The host's load average was 3.9 and
2.4 during memdoorllm's rounds, 1.7 and 1.3 during vLLM's.

| Inkling 2 Mini, RTX 5090, 2026-12-15 | memdoorllm main 80e7ecc | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **190.5 / 190.0 tok/s** | 171.2 / 171.2 tok/s | 111.0–111.3% |
| The same: a stream's own rate | **200.1 / 199.7 tok/s** | 175.6 / 175.7 tok/s | 113.7–114.0% |
| The same: first token | 0.13 / 0.13 s | **0.08 / 0.08 s** | |
| 4 streams | **450.6 / 450.7 tok/s** | 440.7 / 448.8 tok/s | 100.4–102.2% |
| The same: first token, median | 0.43 / 0.44 s | **0.27 / 0.26 s** | |
| A burst of 8 | 609.6 / 617.7 tok/s | **680.1 / 679.5 tok/s** | 89.6–90.9% |
| The same: a stream's own rate | 87.3 / 88.7 tok/s | **92.2 / 92.1 tok/s** | |
| The same: first token, median | 0.84 / 0.85 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,300.4 / 1,310.0 tok/s** | 1,149.3 / 1,157.9 tok/s | 113.1% |
| The same: first token, median | 4.06 / 3.94 s | **1.48 / 1.48 s** | |
| The same: first token, last stream | **4.06 / 3.95 s** | 12.27 / 12.21 s | |
| 40 short prompts (100 tokens, 500 out) | 1,876.6 / 1,873.1 tok/s | **2,145.9 / 2,146.7 tok/s** | 87.3–87.5% |
| The same: first token, median | 0.83 / 0.83 s | **0.33 / 0.33 s** | |
| 12 short prompts | 923.6 / 924.0 tok/s | **1,040.4 / 1,043.1 tok/s** | 88.6–88.8% |
| The same: a stream's own rate | 80.7 / 80.8 tok/s | **88.6 / 88.9 tok/s** | |
| The same: first token, median | 0.29 / 0.29 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 414.4 / 413.8 tok/s | **445.3 / 444.3 tok/s** | 93.1% |
| The same: first token, median | 0.16 / 0.17 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.123 / 0.123 s | **0.044 / 0.044 s** | |
| 8 agents, 6 turns of 96 tokens | 606.0 / 593.1 tok/s | **735.0 / 749.1 tok/s** | 79.2–82.4% |
| The same: a turn, median | 1.26 / 1.32 s | **1.05 / 1.03 s** | |
| GPU memory at the end | 27,912 / 27,930 MiB | 28,566 / 28,566 MiB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-15, at the
end of the day, memdoorllm main 625a39c (findings 348 and 353 after main
506381c: the depth mixes of a few rows split by row, expert products of 5 to 8
tokens on MMQ) with no flag set, alternated twice, the same procedure (finding
332). Ahead in both rounds: one stream, by 7.1–7.7%, and the burst of 40, by
13.0–13.6%; 4 streams level (99.4–100.5%). The burst of 8 moved 2 points closer,
8 agents 1-2 points; the other cells are level with main 506381c.

| Inkling 2 Mini, RTX 5090, 2026-12-15 | memdoorllm main 625a39c | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **184.5 / 183.4 tok/s** | 171.3 / 171.2 tok/s | 107.1–107.7% |
| The same: a stream's own rate | **193.6 / 192.4 tok/s** | 175.7 / 175.7 tok/s | 109.5–110.2% |
| The same: first token | 0.13 / 0.13 s | **0.08 / 0.08 s** | |
| 4 streams | 446.2 / 437.7 tok/s | 444.2 / 440.3 tok/s | 99.4–100.5% |
| The same: first token, median | 0.43 / 0.44 s | **0.27 / 0.27 s** | |
| A burst of 8 | 599.6 / 610.8 tok/s | **678.0 / 695.5 tok/s** | 87.8–88.4% |
| The same: a stream's own rate | 85.9 / 87.5 tok/s | **91.9 / 94.5 tok/s** | |
| The same: first token, median | 0.86 / 0.84 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,310.3 / 1,306.3 tok/s** | 1,153.7 / 1,156.3 tok/s | 113.0–113.6% |
| The same: first token, median | 3.86 / 3.92 s | **1.48 / 1.49 s** | |
| The same: first token, last stream | **3.87 / 3.93 s** | 12.25 / 12.23 s | |
| 40 short prompts (100 tokens, 500 out) | 1,868.4 / 1,875.5 tok/s | **2,148.0 / 2,126.1 tok/s** | 87.0–88.2% |
| The same: first token, median | 0.82 / 0.82 s | **0.33 / 0.33 s** | |
| 12 short prompts | 919.4 / 923.8 tok/s | **1,039.0 / 1,039.0 tok/s** | 88.5–88.9% |
| The same: a stream's own rate | 80.8 / 80.7 tok/s | **88.5 / 88.5 tok/s** | |
| The same: first token, median | 0.33 / 0.29 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 416.7 / 413.0 tok/s | **445.5 / 445.5 tok/s** | 92.7–93.5% |
| The same: first token, median | 0.16 / 0.17 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.125 / 0.126 s | **0.044 / 0.043 s** | |
| 8 agents, 6 turns of 96 tokens | 566.4 / 599.9 tok/s | **737.8 / 741.0 tok/s** | 76.8–81.0% |
| The same: a turn, median | 1.32 / 1.27 s | **1.04 / 1.04 s** | |
| GPU memory at the end | 27,976 / 27,900 MiB | 28,566 / 28,566 MiB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-15, later
the same day, memdoorllm main 506381c (findings 345 and 346 after main 4cc7fa2:
the step's keys and values written by one kernel, attention over the cells by a
kernel of our own; a 12-row step 13.12 → 12.79 ms) with no flag set,
alternated twice, the same procedure (finding 332). memdoorllm draws from the 40
most likely tokens, vLLM from the whole vocabulary. Ahead in both rounds: one
stream, by 5.1–5.7%, and the burst of 40, by 12.8–13.6%; 4 streams level
(98.3–100.1%). 40 short prompts and 12 short prompts moved 2–3 points closer.
The first round of 8 agents was low (549.3 tok/s), the second 594.9.

| Inkling 2 Mini, RTX 5090, 2026-12-15 | memdoorllm main 506381c | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **180.1 / 181.0 tok/s** | 171.3 / 171.3 tok/s | 105.1–105.7% |
| The same: a stream's own rate | **189.1 / 189.8 tok/s** | 175.7 / 175.7 tok/s | 107.6–108.0% |
| The same: first token | 0.13 / 0.13 s | **0.08 / 0.08 s** | |
| 4 streams | 439.4 / 437.6 tok/s | 438.8 / 445.2 tok/s | 98.3–100.1% |
| The same: first token, median | 0.44 / 0.44 s | **0.27 / 0.27 s** | |
| A burst of 8 | 596.9 / 599.6 tok/s | **690.5 / 700.1 tok/s** | 85.6–86.4% |
| The same: a stream's own rate | 85.2 / 85.7 tok/s | **93.7 / 95.2 tok/s** | |
| The same: first token, median | 0.85 / 0.85 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,309.6 / 1,307.4 tok/s** | 1,152.5 / 1,159.3 tok/s | 112.8–113.6% |
| The same: first token, median | 3.92 / 3.93 s | **1.48 / 1.48 s** | |
| The same: first token, last stream | **3.93 / 3.94 s** | 12.2 / 12.2 s | |
| 40 short prompts (100 tokens, 500 out) | 1,875.8 / 1,884.7 tok/s | **2,153.3 / 2,120.9 tok/s** | 87.1–88.9% |
| The same: first token, median | 0.81 / 0.82 s | **0.33 / 0.33 s** | |
| 12 short prompts | 906.7 / 903.9 tok/s | **1,030.9 / 1,033.1 tok/s** | 87.5–88.0% |
| The same: a stream's own rate | 79.9 / 79.5 tok/s | **87.8 / 88.0 tok/s** | |
| The same: first token, median | 0.33 / 0.33 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 410.5 / 415.8 tok/s | **445.4 / 445.0 tok/s** | 92.2–93.4% |
| The same: first token, median | 0.16 / 0.16 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.12 / 0.13 s | **0.044 / 0.045 s** | |
| 8 agents, 6 turns of 96 tokens | 549.3 / 594.9 tok/s | **734.1 / 740.5 tok/s** | 74.8–80.3% |
| The same: a turn, median | 1.37 / 1.30 s | **1.05 / 1.03 s** | |
| GPU memory at the end | 27,980 / 27,904 MiB | 28,566 / 28,566 MiB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-15,
memdoorllm main 4cc7fa2 (findings 340 to 343 after main 5e6e6f3: a prompt read of
1,138 tokens 85.4 → 78.0 ms) with no flag set, alternated twice, the same
procedure (finding 332). memdoorllm draws from the 40 most likely tokens, vLLM
from the whole vocabulary. Ahead in both rounds: one stream, by 4.6–5.0%, and
the burst of 40, by 12.6–13.5%. The first tokens came earlier (a burst of 40
4.31 → 3.92–4.03 s, a burst of 8 0.91 → 0.84–0.85 s); a stream's rate from 8
streams up did not change (finding 344).

| Inkling 2 Mini, RTX 5090, 2026-12-15 | memdoorllm main 4cc7fa2 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **179.8 / 179.0 tok/s** | 171.2 / 171.2 tok/s | 104.6–105.0% |
| The same: a stream's own rate | **188.9 / 187.8 tok/s** | 175.6 / 175.7 tok/s | 106.9–107.6% |
| The same: first token | 0.13 / 0.13 s | **0.08 / 0.08 s** | |
| 4 streams | 434.7 / 428.5 tok/s | **446.0 / 439.5 tok/s** | 97.5% |
| The same: first token, median | 0.44 / 0.44 s | **0.27 / 0.27 s** | |
| A burst of 8 | 597.1 / 600.0 tok/s | **685.7 / 700.3 tok/s** | 85.7–87.1% |
| The same: a stream's own rate | 85.2 / 85.8 tok/s | **93.0 / 95.2 tok/s** | |
| The same: first token, median | 0.84 / 0.85 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,310.2 / 1,297.6 tok/s** | 1,154.4 / 1,152.7 tok/s | 112.6–113.5% |
| The same: first token, median | 3.92 / 4.03 s | **1.48 / 1.48 s** | |
| The same: first token, last stream | **3.93 / 4.04 s** | 12.24 / 12.30 s | |
| 40 short prompts (100 tokens, 500 out) | 1,835.3 / 1,827.7 tok/s | **2,148.8 / 2,153.1 tok/s** | 84.9–85.4% |
| The same: first token, median | 0.82 / 0.82 s | **0.33 / 0.33 s** | |
| 12 short prompts | 892.0 / 878.6 tok/s | **1,039.3 / 1,040.4 tok/s** | 84.4–85.8% |
| The same: a stream's own rate | 77.8 / 77.2 tok/s | **88.5 / 88.6 tok/s** | |
| The same: first token, median | 0.29 / 0.33 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 410.1 / 409.7 tok/s | **445.4 / 444.1 tok/s** | 92.1–92.3% |
| The same: first token, median | 0.17 / 0.16 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.12 / 0.12 s | **0.044 / 0.045 s** | |
| 8 agents, 6 turns of 96 tokens | 573.4 / 576.7 tok/s | **735.0 / 741.6 tok/s** | 77.8–78.0% |
| The same: a turn, median | 1.33 / 1.32 s | **1.05 / 1.04 s** | |
| GPU memory at the end | 27,958 / 27,922 MiB | 28,566 / 28,566 MiB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-14,
memdoorllm main 5e6e6f3 (finding 330 after main 71afeba: a flush computes while
the host records the next) with no flag set, alternated twice, the same
procedure (finding 332). memdoorllm draws from the 40 most likely tokens, vLLM
from the whole vocabulary. Ahead in both rounds: one stream, by 4.0–4.1%, and
the burst of 40, by 10.3–10.6%. vLLM's first round of 8 agents was 355.3 tok/s
with a turn of up to 4.42 s, against 741.8 in its second and 740.4 to 749.3 in
every comparison before; the ratio below is the second round's.

| Inkling 2 Mini, RTX 5090, 2026-12-14 | memdoorllm main 5e6e6f3 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **178.2 / 178.2 tok/s** | 171.3 / 171.2 tok/s | 104.0–104.1% |
| The same: a stream's own rate | **187.3 / 187.4 tok/s** | 175.7 / 175.6 tok/s | 106.6–106.7% |
| The same: first token | 0.14 / 0.14 s | **0.08 / 0.08 s** | |
| 4 streams | 433.1 / 435.8 tok/s | **447.1 / 439.3 tok/s** | 96.9–99.2% |
| The same: first token, median | 0.47 / 0.47 s | **0.27 / 0.27 s** | |
| A burst of 8 | 589.7 / 586.6 tok/s | **693.2 / 679.5 tok/s** | 85.1–86.3% |
| The same: first token, median | 0.91 / 0.91 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,273.1 / 1,276.6 tok/s** | 1,150.7 / 1,157.3 tok/s | 110.3–110.6% |
| The same: first token, median | 4.31 / 4.29 s | **1.48 / 1.48 s** | |
| The same: first token, last stream | **4.32 / 4.29 s** | 12.23 / 12.21 s | |
| 40 short prompts (100 tokens, 500 out) | 1,808.0 / 1,811.3 tok/s | **2,158.1 / 2,130.6 tok/s** | 83.8–85.0% |
| 12 short prompts | 888.3 / 874.0 tok/s | **1,036.9 / 1,044.7 tok/s** | 83.7–85.7% |
| The same: first token, median | 0.30 / 0.34 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 409.4 / 410.2 tok/s | **445.1 / 444.5 tok/s** | 92.0–92.3% |
| The same: first token, median | 0.17 / 0.17 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.13 / 0.13 s | **0.045 / 0.044 s** | |
| 8 agents, 6 turns of 96 tokens | 569.9 / 566.5 tok/s | 355.3 / **741.8 tok/s** | 76.4% (second round) |
| The same: a turn, median | 1.33 / 1.35 s | 2.53 / **1.04 s** | |
| GPU memory at the end | 27,906 / 27,950 MiB | 28,710 / 28,566 MiB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-14,
memdoorllm main 71afeba (findings 318 to 321 after main 0ab2cae: the patch
markers looked up once a process, and the wait for arriving requests off by
default) with no flag set, alternated twice, the same procedure (finding 322).
memdoorllm draws from the 40 most likely tokens, vLLM from the whole
vocabulary. Ahead in both rounds: one stream, by 3.4–3.9%, and the burst of
40, by 10.1–10.4%.

| Inkling 2 Mini, RTX 5090, 2026-12-14 | memdoorllm main 71afeba | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | **177.0 / 177.9 tok/s** | 171.2 / 171.3 tok/s | 103.4–103.9% |
| The same: a stream's own rate | **186.0 / 187.1 tok/s** | 175.7 / 175.7 tok/s | 105.9–106.5% |
| The same: first token | 0.14 / 0.14 s | **0.08 / 0.08 s** | |
| 4 streams | 433.0 / 432.0 tok/s | **445.8 / 449.1 tok/s** | 96.2–97.1% |
| The same: first token, median | 0.48 / 0.48 s | **0.27 / 0.26 s** | |
| A burst of 8 | 592.2 / 586.6 tok/s | **675.0 / 695.7 tok/s** | 84.3–87.7% |
| The same: first token, median | 0.92 / 0.92 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,269.7 / 1,268.8 tok/s** | 1,153.5 / 1,149.4 tok/s | 110.1–110.4% |
| The same: first token, median | 4.32 / 4.33 s | **1.48 / 1.48 s** | |
| The same: first token, last stream | **4.33 / 4.34 s** | 12.19 / 12.20 s | |
| 40 short prompts (100 tokens, 500 out) | 1,788.9 / 1,793.2 tok/s | **2,151.0 / 2,147.4 tok/s** | 83.2–83.5% |
| 12 short prompts | 877.2 / 877.9 tok/s | **1,039.6 / 1,037.8 tok/s** | 84.4–84.6% |
| The same: first token, median | 0.32 / 0.32 s | **0.13 / 0.13 s** | |
| 20 requests, one a second | 409.0 / 408.6 tok/s | **444.9 / 445.7 tok/s** | 91.7–91.9% |
| The same: first token, median | 0.18 / 0.17 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.14 / 0.13 s | **0.04 / 0.04 s** | |
| 8 agents, 6 turns of 96 tokens | 567.5 / 561.4 tok/s | **740.4 / 749.3 tok/s** | 74.9–76.6% |
| The same: a turn, median | 1.35 / 1.35 s | **1.04 / 1.03 s** | |
| GPU memory at the end | 27,952 / 27,892 MiB | 28,566 MiB | | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-13,
memdoorllm main 507a2e9 (findings 297, 298, 299 after main 67f8af9) with no
flag set, alternated twice, the same procedure (finding 301). Both of vLLM's
rounds ran with a warm compile cache. memdoorllm draws from the 40 most likely
tokens, vLLM from the whole vocabulary. Ahead in both rounds: the burst of 40,
by 1.9 to 4.3%, and a stream's own rate on one stream, by 2.5 to 3.0%. vLLM's 8
agents were steady in this comparison (742.7, 739.7 tok/s).

| Inkling 2 Mini, RTX 5090, 2026-12-13 | memdoorllm main 507a2e9 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 170.7 / 169.6 tok/s | **171.3 / 171.2 tok/s** | 99.1–99.6% |
| The same: a stream's own rate | **181.1 / 180.0 tok/s** | 175.8 / 175.6 tok/s | 102.5–103.0% |
| The same: first token | 0.17 / 0.17 s | **0.08 / 0.08 s** | |
| 4 streams | 405.8 / 409.9 tok/s | **439.9 / 437.8 tok/s** | 92–94% |
| A burst of 8 | 561.6 / 557.1 tok/s | **693.9 / 682.3 tok/s** | 81–82% |
| The same: first token, median | 1.09 / 1.09 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,190.3 / 1,198.3 tok/s** | 1,168.0 / 1,148.6 tok/s | 101.9–104.3% |
| The same: first token, median | 5.15 / 5.13 s | **1.48 / 1.49 s** | |
| The same: first token, last stream | **5.16 / 5.14 s** | 12.04 / 12.21 s | |
| 40 short prompts (100 tokens, 500 out) | 1,753.2 / 1,757.2 tok/s | **2,158.0 / 2,141.8 tok/s** | 81–82% |
| 12 short prompts | 842.3 / 824.8 tok/s | **1,049.1 / 1,039.3 tok/s** | 79–80% |
| 20 requests, one a second | 406.0 / 405.3 tok/s | **445.3 / 444.2 tok/s** | 91% |
| The same: first token, median | 0.20 / 0.20 s | **0.10 / 0.10 s** | |
| The same: a stream's longest gap, median | 0.15 / 0.16 s | **0.05 / 0.04 s** | |
| 8 agents, 6 turns of 96 tokens | 547.6 / 553.2 tok/s | **742.7 / 739.7 tok/s** | 74–75% |
| The same: a turn, median | 1.42 / 1.40 s | **1.04 / 1.04 s** | |
| GPU memory at the end | 27,886 / 27,886 MiB | 28,566 MiB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-13,
memdoorllm main 67f8af9 (findings 269, 270, 274, 276, 278, 280, 281, 284, 289,
291, 292, 294) with no flag set, alternated twice, the same procedure (finding
296). Both of vLLM's rounds ran with a warm compile cache. memdoorllm draws from
the 40 most likely tokens, vLLM from the whole vocabulary. The burst of 40 is
ahead in both rounds, by 0.7 to 0.9%, above every round vLLM ran of that cell
that day (1,151.5 to 1,158.3 tok/s). vLLM's 8 agents read 500.8 and 592.4
tok/s, against 698.7 to 749.6 in its four earlier rounds that day: its median
turn was as before (1.04, 1.05 s) and its slowest 4.02 and 2.57 s against
about 1.1. The cause is not known; the row is in the table as measured and
not counted as a lead.

| Inkling 2 Mini, RTX 5090, 2026-12-13 | memdoorllm main 67f8af9 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 164.8 / 164.5 tok/s | **171.2 / 171.3 tok/s** | 96% |
| The same: a stream's own rate | 174.4 / 174.2 tok/s | **175.7 / 175.7 tok/s** | 99% |
| The same: first token | 0.17 / 0.17 s | **0.08 / 0.08 s** | |
| 4 streams | 404.4 / 402.2 tok/s | **445.9 / 441.7 tok/s** | 91% |
| A burst of 8 | 551.5 / 555.0 tok/s | **702.2 / 693.6 tok/s** | 79–80% |
| The same: first token, median | 1.09 / 1.09 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,164.0 / 1,165.6 tok/s** | 1,155.6 / 1,155.7 tok/s | 100.7–100.9% |
| The same: first token, median | 5.17 / 5.13 s | **1.48 / 1.49 s** | |
| The same: first token, last stream | **5.18 / 5.14 s** | 12.16 / 12.24 s | |
| 40 short prompts (100 tokens, 500 out) | 1,692.7 / 1,688.5 tok/s | **2,151.9 / 2,135.7 tok/s** | 79% |
| 12 short prompts | 826.3 / 813.2 tok/s | **1,035.4 / 1,051.6 tok/s** | 77–80% |
| 20 requests, one a second | 405.0 / 404.2 tok/s | **446.0 / 444.9 tok/s** | 91% |
| The same: first token, median | 0.20 / 0.20 s | **0.10 / 0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 537.6 / 534.6 tok/s | 500.8 / 592.4 tok/s (see above) | |
| The same: a turn, median | 1.43 / 1.45 s | **1.04 / 1.05 s** | |
| GPU memory at the end | 28.0 / 28.0 GB | 28.6 GB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-13,
memdoorllm main 2e56383 (findings 269, 270, 274, 276, 278, 280, 281, 284, 289,
291, 292) with no flag set, alternated twice, the same procedure (finding 293).
Both of vLLM's rounds ran with a warm compile cache. memdoorllm draws from the
40 most likely tokens, vLLM from the whole vocabulary. The burst of 40 is ahead
in both rounds, by 0.3 to 0.7%: inside the range of vLLM's runs of that day
(1,151.5 to 1,158.3 tok/s over six rounds), at its top. vLLM's first round of 4
streams read 342.6 tok/s with a first token of 1.67 s, against 438.8 to 442.1
in its other rounds; it is in the table as measured.

| Inkling 2 Mini, RTX 5090, 2026-12-13 | memdoorllm main 2e56383 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 163.8 / 164.4 tok/s | **171.1 / 171.2 tok/s** | 96% |
| The same: a stream's own rate | 173.4 / 174.1 tok/s | **175.6 / 175.7 tok/s** | 99% |
| The same: first token | 0.17 / 0.17 s | **0.08 / 0.08 s** | |
| 4 streams | 402.9 / 403.7 tok/s | 342.6 / **442.1 tok/s** | 91% (second round) |
| A burst of 8 | 551.1 / 544.6 tok/s | **682.4 / 698.8 tok/s** | 78–81% |
| The same: first token, median | 1.10 / 1.10 s | **0.49 / 0.49 s** | |
| A burst of 40 | **1,159.4 / 1,156.4 tok/s** | 1,151.6 / 1,153.2 tok/s | 100.3–100.7% |
| The same: first token, median | 5.20 / 5.20 s | **1.49 / 1.48 s** | |
| The same: first token, last stream | **5.21 / 5.21 s** | 12.22 / 12.30 s | |
| 40 short prompts (100 tokens, 500 out) | 1,684.5 / 1,679.5 tok/s | **2,151.6 / 2,138.4 tok/s** | 78–79% |
| 12 short prompts | 817.4 / 801.4 tok/s | **1,032.4 / 1,042.6 tok/s** | 77–79% |
| 20 requests, one a second | 406.6 / 406.5 tok/s | **445.1 / 445.2 tok/s** | 91% |
| The same: first token, median | 0.20 / 0.20 s | **0.10 / 0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 525.9 / 517.3 tok/s | **739.0 / 742.3 tok/s** | 70–71% |
| The same: a turn, median | 1.44 / 1.47 s | **1.05 / 1.04 s** | |
| GPU memory at the end | 28.0 / 28.0 GB | 28.6 GB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-13,
memdoorllm main 3f7fa72 (findings 269, 270, 274, 276, 278, 280, 281, 284, 289)
with no flag set, alternated twice, the same procedure (finding 290). Both of
vLLM's rounds ran with a warm compile cache. memdoorllm draws from the 40 most
likely tokens, vLLM from the whole vocabulary. On a burst of 40, vLLM's last
stream waits 12.2 to 12.3 s for its first token and memdoorllm's 5.3 to 5.4 s.
No cell is ahead.

| Inkling 2 Mini, RTX 5090, 2026-12-13 | memdoorllm main 3f7fa72 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 163.3 / 163.4 tok/s | **171.3 / 171.2 tok/s** | 95% |
| The same: a stream's own rate | 173.2 / 173.2 tok/s | **175.7 / 175.7 tok/s** | 99% |
| The same: first token | 0.18 / 0.17 s | **0.08 / 0.08 s** | |
| 4 streams | 399.8 / 394.7 tok/s | **438.8 / 440.1 tok/s** | 90–91% |
| A burst of 8 | 553.8 / 544.6 tok/s | **675.8 / 690.0 tok/s** | 79–82% |
| The same: first token, median | 1.12 / 1.12 s | **0.49 / 0.49 s** | |
| A burst of 40 | 1,149.3 / 1,145.2 tok/s | **1,156.0 / 1,153.3 tok/s** | 99% |
| The same: first token, median | 5.33 / 5.42 s | **1.48 / 1.49 s** | |
| The same: first token, last stream | **5.34 / 5.43 s** | 12.19 / 12.28 s | |
| 40 short prompts (100 tokens, 500 out) | 1,684.5 / 1,686.4 tok/s | **2,151.3 / 2,133.9 tok/s** | 78–79% |
| 12 short prompts | 814.1 / 814.3 tok/s | **1,036.3 / 1,046.5 tok/s** | 78–79% |
| 20 requests, one a second | 406.8 / 406.4 tok/s | **445.5 / 445.3 tok/s** | 91% |
| The same: first token, median | 0.20 / 0.20 s | **0.10 / 0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 521.5 / 518.4 tok/s | **740.8 / 698.7 tok/s** | 70–74% |
| The same: a turn, median | 1.45 / 1.49 s | **1.04 / 1.05 s** | |
| GPU memory at the end | 28.0 / 28.0 GB | 28.6 GB | |

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host on 2026-12-12,
memdoorllm main 16597f7 (findings 259 to 261: a conversation that goes on is
read where its keys and values are) with no flag set, alternated twice, the
same procedure (finding 262). Both of vLLM's rounds ran with a warm compile
cache. memdoorllm draws from the 40 most likely tokens, vLLM from the whole
vocabulary. In vLLM's burst of 40 the median first token is 1.49 s and the
last 12.2 s; memdoorllm's last is 5.55 to 5.63 s. No cell is ahead.

| Inkling 2 Mini, RTX 5090, 2026-12-12 | memdoorllm main 16597f7 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 160.0 / 160.8 tok/s | **171.1 / 171.3 tok/s** | 94% |
| The same: a stream's own rate | 169.9 / 171.0 tok/s | **175.6 / 175.8 tok/s** | 97% |
| The same: first token | 0.18 / 0.19 s | **0.08 / 0.08 s** | |
| 4 streams | 389.3 / 386.2 tok/s | **445.8 / 443.4 tok/s** | 87% |
| A burst of 8 | 532.2 / 528.3 tok/s | **715.1 / 682.8 tok/s** | 74–77% |
| The same: first token, median | 1.23 / 1.24 s | **0.49 / 0.49 s** | |
| A burst of 40 | 1,088.9 / 1,081.0 tok/s | **1,154.5 / 1,170.4 tok/s** | 92–94% |
| The same: first token, median | 5.54 / 5.62 s | **1.49 / 1.48 s** | |
| 40 short prompts (100 tokens, 500 out) | 1,575.1 / 1,566.4 tok/s | **2,156.4 / 2,139.2 tok/s** | 73% |
| 12 short prompts | 774.4 / 782.6 tok/s | **1,029.5 / 1,031.9 tok/s** | 75–76% |
| 20 requests, one a second | 404.5 / 406.1 tok/s | **445.0 / 445.0 tok/s** | 91% |
| The same: first token, median | 0.21 / 0.21 s | **0.10 / 0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 516.4 / 492.8 tok/s | **751.0 / 750.3 tok/s** | 66–69% |
| GPU memory at the end | 28.1 / 28.0 GB | 28.6 GB | |

The same cells earlier that day, main 8277d1d (finding 255): one stream 159.7 /
159.7, 4 streams 388.3 / 389.9, a burst of 8 537.0 / 535.7, a burst of 40
1,090.9 / 1,088.8, 40 short 1,573.6 / 1,551.1, 12 short 780.9 / 773.7, one a
second 404.1 / 404.4, 8 agents 417.0 / 411.9 tok/s.

The same cells earlier that day, main 2b6c156 (finding 252): one stream 160.6 /
159.5, 4 streams 379.3 / 377.4, a burst of 8 521.9 / 515.0, a burst of 40
1,002.0 / 993.6, 40 short 1,434.2 / 1,393.8, 12 short 725.6 / 743.6, one a
second 404.0 / 404.1, 8 agents 403.9 / 407.3 tok/s.

The same cells earlier that day, main 73c7fca (findings 236–240, finding 241).
In its second round one of vLLM's agent turns took 4.1 s where the median took
1.04: the row gives both rounds. In vLLM's burst of 40 the median
first token is 1.48 s and the last 12.3 s; memdoorllm's last is 7.02 s.

| Inkling 2 Mini, RTX 5090, 2026-12-12 | memdoorllm main 73c7fca | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 159.5 / 159.4 tok/s | **171.2 / 171.2 tok/s** | 93% |
| The same: a stream's own rate | 171.2 / 171.3 tok/s | **175.6 / 175.7 tok/s** | 97% |
| 4 streams | 375.5 / 379.1 tok/s | **439.1 / 441.4 tok/s** | 86% |
| A burst of 8 | 516.1 / 515.9 tok/s | **734.7 / 691.2 tok/s** | 72% |
| A burst of 40 | 985.1 / 984.7 tok/s | **1,146.9 / 1,152.6 tok/s** | 86% |
| The same: first token, median | 7.01 / 7.01 s | **1.48 / 1.48 s** | |
| 40 short prompts (100 tokens, 500 out) | 1,371.3 / 1,377.5 tok/s | **2,154.8 / 2,126.1 tok/s** | 64% |
| 12 short prompts | 741.5 / 732.3 tok/s | **1,035.7 / 1,034.9 tok/s** | 71% |
| 20 requests, one a second | 403.3 / 403.4 tok/s | **443.7 / 445.4 tok/s** | 91% |
| The same: first token, median | 0.21 / 0.21 s | **0.10 / 0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 394.6 / 396.5 tok/s | **705.7 / 428.2 tok/s** | 56% / 93% |
| GPU memory at the end | 28.1 / 28.1 GB | 28.6 GB | |

The same cells earlier that day, main c67e378 (finding 235):

| Inkling 2 Mini, RTX 5090, 2026-12-12 | memdoorllm main c67e378 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 155.4 / 154.5 tok/s | **171.2 / 171.3 tok/s** | 91% |
| The same: a stream's own rate | 167.1 / 165.9 tok/s | **175.7 / 175.7 tok/s** | 95% |
| 4 streams | 366.6 / 366.3 tok/s | **445.7 / 440.9 tok/s** | 83% |
| A burst of 8 | 500.9 / 505.7 tok/s | **678.6 / 675.5 tok/s** | 74% |
| A burst of 40 | 962.0 / 961.9 tok/s | **1,151.4 / 1,150.9 tok/s** | 84% |
| The same: first token, median | 7.24 / 7.27 s | **1.49 / 1.49 s** | |
| 40 short prompts (100 tokens, 500 out) | 1,350.2 / 1,356.2 tok/s | **2,147.0 / 2,128.6 tok/s** | 63% |
| 12 short prompts | 712.6 / 720.2 tok/s | **1,032.0 / 1,048.4 tok/s** | 69% |
| 20 requests, one a second | 380.4 / 380.1 tok/s | **446.1 / 445.0 tok/s** | 85% |
| The same: first token, median | 0.25 / 0.24 s | **0.10 / 0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 396.7 / 394.4 tok/s | **745.3** / 357.6 tok/s | 53% / 110% |
| GPU memory at the end | **23.3 / 23.8 GB** | 28.6 GB | |

The same cells the day before, main fb12818:

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host at the end of 2026-12-11,
memdoorllm main fb12818 (findings 224–227) with no flag set, alternated twice,
the same procedure (finding 228). Both of vLLM's rounds ran with a warm compile
cache.

| Inkling 2 Mini, RTX 5090, 2026-12-11 | memdoorllm main fb12818 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 145.7 / 143.8 tok/s | **171.2 / 171.2 tok/s** | 85% |
| 4 streams | 348.5 / 350.9 tok/s | **439.6 / 441.6 tok/s** | 79% |
| A burst of 8 | 484.4 / 481.5 tok/s | **688.8 / 687.4 tok/s** | 70% |
| A burst of 40 | 944.1 / 937.8 tok/s | **1,153.1 / 1,163.0 tok/s** | 81% |
| The same: first token, median | 7.22 / 7.30 s | **1.48 / 1.49 s** | |
| 40 short prompts (100 tokens, 500 out) | 1,312.9 / 1,312.1 tok/s | **2,151.1 / 2,125.2 tok/s** | 61% |
| 12 short prompts | 694.0 / 679.9 tok/s | **1,036.9 / 1,033.9 tok/s** | 66% |
| 20 requests, one a second | 375.5 / 374.4 tok/s | **445.5 / 445.2 tok/s** | 84% |
| The same: first token, median | 0.26 / 0.25 s | **0.10 / 0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 371.6 / 354.8 tok/s | **574.2 / 739.2 tok/s** | 55% of the mean |
| GPU memory at the end | 30.4 / **23.8 GB** | 28.6 GB | |

The same cells earlier that day, main 49a0d2d:

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same host later on 2026-12-11,
memdoorllm main 49a0d2d (findings 215–220) with no flag set, alternated twice,
the same procedure (finding 221). Both of vLLM's rounds ran with a warm compile
cache. Its 8-agent cell moved from 259.2 to 361.5 tok/s between the rounds (and
was 505.6 earlier the same day): the row gives both.

| Inkling 2 Mini, RTX 5090, 2026-12-11 | memdoorllm main 49a0d2d | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 133.8 / 130.4 tok/s | **171.2 / 171.3 tok/s** | 77% |
| 4 streams | 332.4 / 329.6 tok/s | **445.7 / 441.9 tok/s** | 75% |
| A burst of 8 | 460.4 / 449.8 tok/s | **678.9 / 679.5 tok/s** | 67% |
| A burst of 40 | 879.2 / 881.4 tok/s | **1,152.5 / 1,153.5 tok/s** | 76% |
| The same: first token, median | 7.26 / 7.16 s | **1.48 / 1.49 s** | |
| 40 short prompts (100 tokens, 500 out) | 1,070.8 / 1,067.8 tok/s | **2,151.6 / 2,129.3 tok/s** | 50% |
| 12 short prompts | 524.8 / 529.7 tok/s | **1,027.6 / 1,039.0 tok/s** | 51% |
| 20 requests, one a second | 338.9 / 338.4 tok/s | **445.6 / 445.3 tok/s** | 76% |
| The same: first token, median | 0.28 / 0.28 s | **0.10 / 0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 326.6 / 330.0 tok/s | 259.2 / 361.5 tok/s | 106% of the mean |
| GPU memory at the end | **23.4 GB** | 28.6 GB | |

The same cells earlier that day, main 2774ff5:

Inkling 2 Mini next to vLLM 0.34.1rc0 on one RTX 5090 host (550 W, Ryzen 9
9950X) on 2026-12-11, memdoorllm main 2774ff5 (findings 205–212) with no flag
set, alternated twice, a fresh server for each round, the same clients and
seeds for both in a round (finding 214). vLLM's first round ran with a cold
compile cache (4 streams 309.3, a burst of 8 523.7, 8 agents 152.7 tok/s);
its second round is the one below. Checkpoints and vLLM's flags as on
2026-12-10, below.

| Inkling 2 Mini, RTX 5090, 2026-12-11 | memdoorllm main 2774ff5 | vLLM 0.34.1rc0 | memdoorllm / vLLM |
|---|---:|---:|---:|
| One stream | 123.0 / 122.6 tok/s | **171.3 tok/s** | 72% |
| 4 streams | 223.8 / 219.7 tok/s | **439.5 tok/s** | 50% |
| A burst of 8 | 332.6 / 332.6 tok/s | **682.4 tok/s** | 49% |
| A burst of 40 | 855.7 / 852.9 tok/s | **1,151.7 tok/s** | 74% |
| The same: first token, median | 7.14 / 7.21 s | **1.48 s** | |
| 40 short prompts (100 tokens, 500 out) | 1,078.6 / 1,069.4 tok/s | **2,140.7 tok/s** | 50% |
| 12 short prompts | 514.7 / 521.2 tok/s | **1,044.9 tok/s** | 50% |
| 20 requests, one a second | 335.1 / 334.2 tok/s | **445.3 tok/s** | 75% |
| The same: first token, median | 0.28 / 0.28 s | **0.10 s** | |
| 8 agents, 6 turns of 96 tokens | 287.1 / 284.5 tok/s | **505.6 tok/s** | 57% |
| GPU memory at the end | **23.4 GB** | 28.6 GB | |

The same cells on 2026-12-10, on another RTX 5090 host:

Inkling 2 Mini next to vLLM 0.34.1rc0 on the same RTX 5090 host (400 W,
Threadripper PRO 5965WX), one server at a time: vLLM on 2026-12-08, one round;
memdoorllm main b59e18d on 2026-12-10, two rounds, a fresh server for each
round's cells ([performance.md](performance.md), findings 170, 184 and 198).
memdoorllm with no flag set runs `mlx-community/Inkling-2-Mini-4bit`; vLLM runs
`thinkingmachines/Inkling-2-Mini`, its own checkpoint (NVFP4 experts, FP8,
BF16 attention), `--max-model-len 4096 --gpu-memory-utilization 0.92
--max-num-seqs 64`. Prompts of ~1,100 tokens and 512 out unless said,
temperature 1.0. The cells run in this order on one server.

| Inkling 2 Mini, RTX 5090 | memdoorllm main b59e18d | vLLM 0.34.1rc0 |
|---|---:|---:|
| One stream | 85.3 / 84.4 tok/s | **172.8 tok/s** |
| 4 streams | 235.3 / 229.7 tok/s | **447.0 tok/s** |
| A burst of 8 | 338.5 / 349.6 tok/s | **718.9 tok/s** |
| A burst of 40 | 639.6 / 632.2 tok/s; 701.7 / 699.2 with finding 201 (main a2cbad0, the same day) | **1,133.7 tok/s** |
| The same: first token, median | 13.15 / 13.43 s; 10.72 / 10.71 s with finding 201 | **1.65 s** |
| 40 short prompts (100 tokens, 500 out), after the burst | 842.1 / 537.3 tok/s | **2,123.5 tok/s** |
| 12 short prompts | 422.8 / 407.2 tok/s | not run |
| 20 requests, one a second | 298.8 / 297.2 tok/s | **445.2 tok/s** |
| The same: first token, median | 0.40 / 0.61 s | **0.11 s** |
| 8 agents, 6 turns of 96 tokens | 221.1 / 212.8 tok/s | **378.3 tok/s** |
| GPU memory | 32,110 MiB, the peak (nvidia-smi every 200 ms) | 28.6 GB |

vLLM leads every cell, by 1.5 to 2.5 times; the 40 short prompts' second
round by 4.0. Those prompts follow the burst, whose 40 conversations of 1,648
tokens stay held: each short prompt finds the device full, and a conversation
is given up only after an allocation fails and a reclaim, 94 and 102 times a
round (Open, 13f). On main a693bf5 the burst failed (finding 197) and its
reset left the card empty: 934.4 / 909.4 tok/s there. Since finding 199 the
prompts that find no room are read again after the next step, not after a
reply ends: 842.8 / 845.7 tok/s in the same session as 537.9 / 539.9 on
b59e18d. The burst of 40 on main
554077e, re-run in this session: 606.4 tok/s; its one stream with this cell's
prompt 79.7 tok/s (the 101.8 published before was another prompt). A burst of
40 prompts of 150 words, then 16 agents (3 turns of 256), on another fresh
server: 888.2 / 843.7 tok/s and 276.3 / 241.0 chunks/s; vLLM 483.7 chunks/s
in the agents.

| Inkling 2 Mini, RTX 5090, 64 rows | memdoorllm main b59e18d | vLLM 0.34.1rc0 |
|---|---:|---:|
| 64 prompts of 100 tokens, 500 out | 1,083.9 / 1,021.2 tok/s | 586.4 (its first 64-row batch) / **2,453.3 tok/s** |
| The same: first token, median | 3.81 / 3.93 s | 3.50 / **0.57 s** |
| A burst of 64, 1,100 in, 512 out | fails 14 of 64 replies, 120 conversations dropped; 347.2 / 349.0 tok/s since finding 200 (fresh server, main e6ac7eb against the change) | **1,218.8 / 1,216.6 tok/s** |
| The same: first token, median | — ; 43.42 / 43.47 s since finding 200 | **12.13 / 12.15 s** |
| GPU memory | 32,080–32,110 MiB | 28,604 MiB |

memdoorllm runs `MEMDOORLLM_PARALLEL=64`; its default is 40 rows. Main c895942
ran the burst of 64 at 320.2 / 319.3 tok/s, 16 conversations dropped each
(finding 184); it failed on main from finding 197 until finding 200 (Open, 13e). Main a21c758 (r12) was at
81–83 tok/s one stream, 406–410 in a burst of 40 and 256 one a second.

## When to use something else

Use Ollama or llama.cpp instead for Windows, vision models, architectures
memdoorllm does not load ([Models](../README.md#models)), several models loaded at once, or
the fastest decode of a small model on NVIDIA (Qwen3-8B on an L4:
llama.cpp's 47.0 tok/s against 43.2), 8-bit weights there (the 27B on
an A100: 39.6 against 33.3), or the fastest prompt reading of Inkling 2 Mini
(Ollama's 1,219 tok/s against 1,041).

Use vLLM on NVIDIA for these loads, each on an RTX 5090:

| Load | vLLM | memdoorllm | Measured |
|---|---:|---:|---|
| Inkling 2 Mini, 64 prompts of 100 tokens at once | 2,453.3 tok/s | 1,083.9 tok/s | main b59e18d |
| Inkling 2 Mini, a burst of 64, 1,100 in | 1,218.8 tok/s | 347.2 tok/s | since finding 200 |
| Inkling 2 Mini, 40 short prompts | 2,148.8 tok/s | 1,909.2 tok/s | 2026-12-15, main 64b5fb3 |
| Inkling 2 Mini, 20 requests, one a second | 445.5 tok/s | 418.9 tok/s | 2026-12-15, main 64b5fb3 |
| Inkling 2 Mini, a burst of 40: first token, median | 1.49 s | 3.92 s | 2026-12-15, main 64b5fb3 |
| Qwen3.8-27B, a burst of 40: first token, median | 6.70 s | 21.14 s | 2026-12-18, finding 387 |

On one stream and in a burst of 40 memdoorllm now leads on both models in
tokens a second (Inkling 2 Mini 199.0 against 171.2 and 1,328.1 against
1,150.6; the 27B 84.0 against 74.6 and 677.9 against 638.9). Older runs had
vLLM ahead there: the 27B at 20 streams, 776.4 against v0.1.30's 707.0
(finding 127), and every Inkling 2 Mini cell (finding 214).
