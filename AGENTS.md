# Agent rules for memdoorllm

## Decoding any model

Every model family memdoorllm serves (`qwen`, `qwen35`, `inkling2`, a model built from its description alone, and the next) follows these rules. The method behind them: `.agents/skills/model-decoding.md`; a kernel of our own in ggml: `.agents/skills/cuda-kernel.md`; proving a speedup on a GPU host and landing it, with the bench scripts in `scripts/bench/`: `.agents/skills/perf-ab.md`. What is known, every measurement and what is open: `docs/performance.md` — add to it with each measured change. What the measurements taught, as principles each citing its finding: `docs/playbook/` — change a principle when a measurement changes it. What the weight-edit runs taught (`serve --edit`, `eval`, `weights`), with a ledger of every hypothesis tried: `docs/edit/` — record a run there the day it ends.

| # | Rule |
|---|---|
| 1 | One conversation alone stays bit-identical through any change to a model's forward. Prove it with the family's existing reference tests. |
| 2 | Every family has a reference test (MLX) and a ggml test on the same tiny synthetic model: the ggml CPU backend runs the code CUDA runs. |
| 3 | Every chat family decodes several conversations in one forward: a `qwen.BatchStepper`, `Slots()` = `MEMDOORLLM_PARALLEL`. Token-wise operations (projections, MLP or experts, norms, gates) run once on B rows. Sequence operations run once over a **pool of the B rows**, not once per conversation: one key/value buffer a layer visit for all B, written at one slot, one attention op with a mask per row, convolution windows stacked [B, C, K] (`qwen35` pools, `inkling2/rows.go`). A step's nodes must not grow with B. |
| 3a | The batched step is **recorded and replayed** (a CUDA graph on a GPU), as one conversation's is. It records again only when a reply joins or ends, or a bucket is passed. On an RTX 5090, Inkling at 8 streams: per-conversation nodes, unrecorded, 48 tok/s; pooled and recorded, 196 tok/s. |
| 4 | A batched step gives each conversation the logits of its step alone, tested on both backends, and several batched steps give each the tokens it generates alone. |
| 5 | A speed claim names the ceiling: `hyperscalr speed MODEL --batch N --context C` for the card it ran on, the measured tok/s, and the share. |
| 6 | A batching claim shows the requests decoded together: time to first token must not grow by a fixed step per request. A queued run is one stream, whatever `MEMDOORLLM_PARALLEL` says. |
| 7 | Cache bytes a token come from the config (kv heads, head dim, cache type, sliding window, linear state), in one place the fit and the estimate both read. |
| 8 | A request that sets no sampling gets the model's own `generation_config.json` (`serve/sampling.go`). Never copy another model's settings into a family. |
| 9 | Good defaults: a fast path is on by default, with an env var to turn it off, once a GPU run shows it the same bits or gives a quality figure (the next token's KL, against a floor such as the same prompt read in other chunks), and better or equal in every load measured: one prompt, staggered arrivals, a burst, peak memory. It is on where it was measured: the backend, the model's architecture as its config describes it (delta net layers, Inkling 2's relative attention), not its name, and the streams (`defaults.go` `fastPaths`, resolved when the model opens). One that loses a load, or was never measured, is opt-in, its reason in its row. A family whose speed needs flags typed by hand has a missing default (Inkling 2: seven, until r78). Each flag, its measurement and its default: `docs/flags.md`. |
| 10 | GPU checks run on one rented on-demand box, kept and reused (stopped, not destroyed, between checks), so nothing is downloaded or built twice. Results go in the PR: card, model, command, numbers. The box bills every hour it runs, idle or not, its disk while stopped, and every byte it downloads. On 2026-12-17's invoice downloads were half the bill: ~1 TB a box in a day at $12.29/TB ($12.85 and $11.90, against $11.32 and $11.31 of GPU), reference checkpoints deleted for room and fetched again. So: **never download the same thing twice**. A checkpoint, a Python environment or a build kept on the box is kept until its work is over; one that does not fit is not fetched (check its size against the free disk first), and nothing is deleted that will be fetched again. Read a host's `internet_down_cost_per_tb` before renting it. While work goes on the box stays up: a stopped box can lose its GPU to another renter (qwen4-port, 2026-12-17: every start for hours answered `resources_unavailable`, and a new box had to be rented). It is stopped when the work is over or the user says so; a start the host cannot serve is cancelled, not left queued. Charges: `GET /api/v0/users/me/invoices/?owner=me&inc_charges=true`. |
| 11 | Memory a stream is measured (the GPU's memory used, from idle to N streams, divided by N) and compared with the formula's cache a stream (`hyperscalr speed`). Above twice the formula is a bug to fix before more streams are claimed: pooled Inkling held 0.75 GB a stream at 2k tokens against 0.22 GB, and 12 streams did not fit on 32 GB. |
| 12 | A cache format change reports speed as well as memory, at the same streams. Q8_0 keys on Inkling let 12 streams fit where 8 did, and cut the box from 196 to 162 tok/s at 8. |
| 13 | Profile before choosing what to change: the kernels (`nsys stats --report cuda_gpu_kern_sum`), the API calls (`cuda_api_sum`: launches, synchronizations), the host (Go pprof). A guess at the cost ranked wrong twice on 2026-11-29: prompt batching was not the lever, and two "fewer kernels" changes were slower. |
| 14 | Compare arms on one box, in one run. Hosts with the same GPU differ: an 8-core Japan RTX 5090 gave 166 tok/s where a Korea one gave 273, without fixed rows. |
| 15 | "The same bits alone and in a batch" is claimed per backend. ggml-cuda picks kernels by batch size (below). On a GPU a test holds such paths to rounding, and says why. |
| 16 | A greedy-token test can pass on a near tie. When a numeric change breaks one, force the new tokens with the change off before blaming the change: it may expose a bug that was there. |
| 17 | `grep -rn MEMDOORLLM_` before naming a flag. `MEMDOORLLM_GGML_DENSE_EXPERTS` already exists (#65, undocumented: NVFP4 experts decoded to f16). |
| 18 | Any improvement (speed, memory, quality) follows four steps, in order, and the PR shows each. **Measure** where the time or memory goes (rule 13) before changing anything: a prompt's 98 ms was the state copy, not the reading of tokens. **Test the explanation** before the fix: change the one thing it names and see the symptom go (a 16 GB pool made the slowness vanish). **Compare the old and new builds alternately** on one host, several rounds (rule 14): a shared rented host is noisy, and one run each proves nothing. **Check the cases you did not target** did not get worse: one prompt, staggered arrivals, a burst, peak memory (rule 9). A step that was not done is named in the PR. |
| 19 | Memory is known at launch and asked for before it is taken, for every family. When a model opens, the device's room for caches is computed from the device, the weights and the working reserve, and printed (`resolveTokenBudget`: tokens; `resolvePoolBudget`: Inkling 2's bytes), as vLLM sizes its block pool once. Every path that takes device memory it did not hold (a forward of several prompts, rows copied out of a batch, pools, a larger store) asks `deviceRoom` or the budget first, and takes the way that needs less, or waits, when there is none. No path starts and finds out inside a forward: what it was reading is dropped (finding 256). A new family ships with its budget; a new path ships with its check and a test of the no-room branch. |

## ggml-cuda facts that decide a change

ggml is pinned at llama.cpp b13070 (`scripts/fetch-ggml.sh`); it was b8640 until 2026-12-08. A fact marked (b8640) was measured there and not checked again.

| Fact | Where | Consequence |
|---|---|---|
| (b8640) `mul_mat_vec_f` gives each output element a warp, whatever the dot's length | `mmvf.cu` | A batched dot over a few states (DepthMix, WeightedSum: ~8) was 886 ms of 3,718 ms of prefill kernels. Element-wise products and adds instead: `MEMDOORLLM_GGML_SHORTDOTS=1`. |
| (b8640) Its f32 dot adds with FMA (`acc += v*u`, contracted by nvcc) | `common.cuh` `ggml_cuda_mad` | Element-wise ggml ops cannot give its bits. The short dots are opt-in. |
| `sum_rows` of ≤8 elements gives a row one thread, which adds them in order (b13070); of 9–32 it gives each element a lane and adds by xor butterfly at 16, 8, 4, 2, 1, when rows ≥ 2× SMs | `reduce_rows.cuh`, `sumrows.cu` | `warpSum` reproduces both with adds (`MEMDOORLLM_GGML_FLATCONV`). b8640 took the butterfly for ≤8 too. A transposed copy plus `sum_rows` for a decode step's short dots was slower than the adds: graph call 42.5 → 51.4 ms at 32 rows. Reverted. |
| (b8640) `mul_mat_id` past `MMVQ_MAX_BATCH_SIZE` (8) rows synchronizes the stream and turns CUDA graphs off for the step. b13070 takes those rows with few-row MMQ or MMQ, no synchronization (`ggml_cuda_mul_mat_id_needs_sync`) | `ggml-cuda.cu` `ggml_cuda_graph_check_compability` | Inkling at 32 rows: ~6,400 launches and 86 synchronizations a step, GPU busy 75%. Every expert on every row as one batched `mul_mat` avoided it: the step became one CUDA graph (nsys: `cudaGraphLaunch`, no kernel launches), but the GPU's own work grew more than the gaps it removed: 418.9 → 305.1 tok/s at 32, graph call 42.5 → 70 ms (40 rows: 47.6 → 82 ms). Do not retry it. |
| cuBLAS runs in TF32 | `common.cuh` (`CUBLAS_TF32_TENSOR_OP_MATH`) | An f32 matmul of several columns rounds to ~1e-3; one column takes ggml's own f32 kernel. The short dots take DepthMix's scores with the states as the rows (`mul_mat_vec_f`, up to 8 queries): the same alone and in a batch on both backends. |
| A chain of up to 8 `ADD`s, each reading the one before, is one kernel when the nodes lie one after another | `ggml-cuda.cu` (fused add), `ggml_can_fuse` | The short dots' adds as one chain, the views they read put before it in the graph: consecutive on the CPU and in the recorded step, yet a decode step on the RTX 5090 kept 22% of its kernels adds (36 fused in a capture), and 32 and 40 streams ran 432.6 and 460.2 tok/s against main's 436.5 and 462.5. Why ggml-cuda did not fuse them is not known. Dropped. |
| Flash attention refuses a mask per head (`mask->ne[2] != 1`) | `fattn.cu` | Inkling's relative bias is per head: no single flash attention call. |
| NVFP4 experts run `mul_mat_q` (type 40); b13070 needs a scale for an NVFP4 matmul (`ggml_needs_scale`, `ggml_mul_mat_id_ext`); its few-row MMQ takes a dense NVFP4 matmul of 7–24 columns on Blackwell, not `MUL_MAT_ID` (`mmq_few_id_supported`) | `mmq.cu`, `mmq-few.cu`, `ggml.c` | In decode at 32 rows they read ~24 GB a step at ~70% of the bandwidth: near their ceiling. |
| A 4-bit matmul quantizes its input to 8 bits | | A 1e-7 difference can flip one input's rounding and grow to 1% of the logits. |
| `gated_delta_net_cuda` gives each state column a warp, its 128 rows over 32 lanes, and reduces twice a token | `gated_delta_net.cu` | The 27B's prompt scan, 1,124 tokens × 48 heads: 1.25–1.44 ms. Tiles in shared memory and other block shapes: the same (performance.md finding 53). 4 lanes a column: 0.91–0.94 ms, other bits (finding 54). |
| The CPU's `GATED_DELTA_NET` reads no `op_params` past [2] (b8640: none) | `ops.cpp`, `ggml.c` | A patch can switch the CUDA kernel by `op_params`. b13070's `GATED_DELTA_NET` takes [0]-[2] itself (the snapshot count, the pending tokens, keep); `gdn-inplace.py` uses [8], `gdn-mma.py` [9]. An unpatched build ignores them. |
| A `ggml_gallocr` whose reserve failed lays a graph out over no buffer if tried again | `ggml-alloc.c` | SIGSEGV; a retry takes a new allocator (finding 49). |
| ggml-cuda's pool of temporaries keeps what it grew to | `ggml-cuda.cu` (pool) | 1.1 GB idle, 4.1 GB after 20 streams of the 27B, outside memdoorllm's buffers (finding 47). |
| ggml-cuda's `TOP_K` sorts each whole row | `top-k.cu` | 1.26–1.49 ms for 20 rows of the 27B's 248,320 logits; `topk-select.py` selects by radix in 0.16–0.24 ms (#125, finding 75). |
| Prefill attention without flash attention: `soft_max`, a QK gemm, f16↔f32 converts | `ggml.go` `SDPA` | 13.9 ms of the 27B's prefill against vLLM's 2.4 (finding 51). `MEMDOORLLM_GGML_FLASH=1` is backend-wide and changes the value cache's layout. |

## Inkling 2 Mini on an RTX 5090 (2026-11-29)

One box, billed $0.63/h ($0.59 listed, plus disk). Settings: `MEMDOORLLM_INKLING_ROWS=1 MEMDOORLLM_GGML_FLATCONV=1 MEMDOORLLM_PARALLEL_SAMPLE=1 MEMDOORLLM_GGML_MXFP8=q8_0`. Requests: ~1,400-token prompts, 1,024 out. Fixed rows are #90 (`MEMDOORLLM_FIXED_ROWS=1 MEMDOORLLM_INKLING_HOST_MARKS=1`).

| | Without short dots | `MEMDOORLLM_GGML_SHORTDOTS=1` |
|---|---|---|
| Prefill, 2,201 tokens | 1,085 ms | 853 ms |
| 32 streams, pooled rows | 290.5 tok/s | 306.3 tok/s |
| 32 streams, fixed rows | 383.7 tok/s | 418.9 tok/s |
| 40 streams, fixed rows | 404.5 tok/s, $0.433/M | 446.7 tok/s, $0.392/M |
| 40 streams, fixed rows, + #92 (replies streamed by their tail) | | 462.5 tok/s, $0.378/M |

OpenRouter's cheapest host for this model (Darkbloom) is $0.105/M out: 3.6× under the best figure here.

Where the time goes, with short dots and fixed rows:

| Part | Measured | Notes |
|---|---|---|
| Prefill kernels | 714 ms a 2,201-token prompt, 853 ms wall | Experts 27%, gathers (RelAttend's bias) 11%, copies 10%, adds and products 13%, concats 4.5% |
| A prompt's chunks | 15, 2,048, 152 and 1 tokens | The 15 and the 1 are the marks for reuse, ~100 ms a request |
| Decode step at 32 rows | 42.5 ms graph call, 10.7 ms between steps | GPU busy 75%; experts 46% of kernel time |
| Between steps (host) | ~3 ms cache lists and pins, ~2 ms commits, 1 ms logits read, sampling | Sampling runs in parallel on 48 cores: ~26 ms of CPU a step |

Batched decode on pooled sliding rings is not always bit-identical to a step alone. The ring sums the window's terms at other slots than the step alone does (1e-7), and the 4-bit output projection's 8-bit input rounding grows it to 1% of the logits on some token sequences. `TestGGMLAStepPastABucketStaysRight` passes on main by its tokens: with tokens the short dots chose, it fails on main too.

## State of the families (2026-11-28)

| Family | Batched decode | Measured share of the ceiling |
|---|---|---|
| `qwen35` (Qwen3.5, Qwen3.8) | yes (`qwen35.BatchDecoder`) | Qwen3.8-27B on an RTX 5090 (2026-11-29), ~1,400-token prompts: 1 stream 69%, 4 streams 52%, 12 streams 36% (312.8 tok/s, $0.435/M at $0.49/h); 16 out of memory (#95), 20 fit with `MEMDOORLLM_MOVE_ROWS=1` (346.4 tok/s against 309.9 at 12 off on the same box, 2026-11-30); with no flag set (the fast paths of `docs/flags.md` are on by default for this family on CUDA), ~1,100-token prompts: 624.7 tok/s at 20 and 468.3 at 12 (2026-12-01, r49), about 81% of vLLM 0.34.0's 771.9 at 20 on another host (r13). Against vLLM 0.34.0 on one box, both warmed (2026-12-18, finding 387): every cell ahead in tok/s, one stream 113%, a burst of 40 106%, 8 agents 130%; the first token of 40 requests at once later (20 streams by default). 16k prompts: 2 streams bf16, 4 with `MEMDOORLLM_KV=q8_0` (docs/performance.md) |
| `inkling2` (Inkling 2) | pooled rows, recorded (`MEMDOORLLM_INKLING_ROWS=1`, #83); per-conversation rows without it (#75) | RTX 5090: 1 stream 18%; pooled 4 and 8 streams 25% (161, 196 tok/s); per-conversation 6%. With Q8_0 8-bit experts, flat convolutions and parallel sampling (opt-in): a decode step of 32 rows 45% (611 tok/s); the server's sweep at 32 requests 19% (258 tok/s), prefill and rows joining or ending the rest. With fixed rows and host marks (`MEMDOORLLM_FIXED_ROWS=1 MEMDOORLLM_INKLING_HOST_MARKS=1`): 32 requests 26% (349 tok/s, $0.40/M at $0.50/h), 40 requests 24% (373 tok/s, $0.37/M). With short dots and #92 (2026-11-29): 40 requests 30% (462.5 tok/s, $0.378/M at $0.63/h) |
| Qwen4 (Qwen4-35B-A3B), built from its description on `qwen35`'s stack | yes (moving rows, recorded; `qwen.BatchStepper`) | RTX 5090, no flag set (2026-12-16): one stream 180 tok/s, 4 streams 470, 12 short 940, a burst of 40 1,180–1,250, 40 short 1,670–1,710. Against vLLM on one RTX PRO 6000, 4-bit weights in both (its NVFP4 experts on FP4 tensor cores): 47% (a burst of 40) to 76% (one stream) of vLLM, 94% at one request a second (finding 372) |
| `qwen` (Qwen3) | no | — |
