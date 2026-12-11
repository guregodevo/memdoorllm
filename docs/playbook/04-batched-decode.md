# 04 Batched decode

## Principles

| # | Principle | Evidence |
|---|---|---|
| 64 rows a step (`MEMDOORLLM_PARALLEL=64`) on a 32 GB card, Inkling 2 | 64 short prompts 689.0 → 351.7 tok/s; 61 conversations dropped for room; the burst of 64 did not finish | finding 180 |
| A prompt's own caches reserving the prompt alone, not its reply (which decodes in the pool on fixed rows) | the caches' peak unchanged, 1,920–2,040 MiB; tok/s inside the day's spread | finding 184 |
| One free of a slot's old cache tensors after the loop over the layers, not one a layer (`HoldFrees`) | a relend 2.47 → 2.29–2.38 s over 79, the burst 2–3% slower; the flushes were not the cost | finding 178 |
| 4.1 | Run every token-wise operation (projections, MLP, experts, norms) once on B rows, and every sequence operation once over a pool of the B rows. A step's node count must not grow with B. | `AGENTS.md` rule 3; findings 2, 3 (6,409 nodes at 4 rows and 36,886 at 32 before pooling; ~2,990 at any B after) |
| 4.2 | Record the batched step and replay it (a CUDA graph); record again only when a reply joins or ends. Keep the recording when the batch changes: it reads the stacks' first rows and takes tokens and positions as inputs, so it is valid again whenever that many rows decode in the same stacks, whoever they are. | `AGENTS.md` rule 3a: Inkling at 8 streams 48 → 196 tok/s, finding 153 (`MEMDOORLLM_KEEP_STEPS`) |
| 4.3 | Join projections that read the same input into one matmul: fewer, larger matmuls. | `MEMDOORLLM_FUSE_PROJ=1` (#113): ~500 → ~260 matmuls a step |
| 4.4 | Read each key once for the query heads that share it (grouped-query attention as matmul rows), and group one query row the same way so a conversation alone and in a batch take the same kernel. | `MEMDOORLLM_GGML_GQA_ROWS=1` (#113): 20 streams 425.5 → 449.7 |
| 4.5 | Write a recurrent state in place instead of beside the outputs and copied back. | `MEMDOORLLM_GGML_GDN_INPLACE=1` (#113): 3.0 GB of copies a step removed, 376.7 → 404.3 at 20 |
| 4.6 | Sample the B rows in parallel on the host. | finding 23: 107 → 62 ms a step at 32 rows |
| 4.7 | Keep rows where they are when a reply joins or ends. Each change that takes every row back costs ~0.5 s. Size the state stacks with rows to spare and address the batch as their first rows: a join is then a write into a free row and a leave a move of the later rows, with no allocation. The cost of a change was allocations and frees, not bytes. | finding 24; `MEMDOORLLM_MOVE_ROWS=1`, fixed rows, findings 149, 151 (`MEMDOORLLM_ROOMY_ROWS`) |
| 4.8 | A kernel picked by batch size can break "alone equals batched". Test it on each backend, and hold such paths to rounding with the reason. | `AGENTS.md` rule 15; finding 22 |
| 4.9 | A decode step's lookups belong where the step runs. memdoorllm reads each token's embedding row from the device, dequantizes it on the host and writes it back: 54 reads a 20-row step, each a wait; vLLM looks it up on the GPU. | finding 60 (the cost counted; the fix not measured yet) |
| 4.10 | Time a join's flushes, not only its kernels: build, alloc and compute each (`MEMDOORLLM_GGML_TIMING=1`). A join's half second was 33–48 flushes of host work, their GPU compute 12–33 ms. | finding 67 (r36) |
| 4.11 | Read a step's candidates, not its logits, and select them on the device without sorting the vocabulary: ggml's TOP_K sorted each row and cost more than the read it saved; a radix select is 8× faster and the step 0.7 ms shorter. | findings 60, 75 (r34b, r47) |
| 4.12 | Before changing how a step is built at a join, measure the end-to-end time with the change: recording at once removed ~30 ms a join on paper and nothing in tok/s. | finding 76 (r45) |
| 4.13 | Keep a row out of a step by its inputs, not by blending its outputs: a held row's state kept as old·off + new·on costs a second copy of every state a layer and forbids writing in place. Gates of 1 and 0, or a kernel that skips the row, cost nothing. | finding 81 (r50, r51): 29.2 → 20.0 ms a step |
| 4.14 | A slot pool that computes every slot pays the full batch from the first arrival. Compute the rows in use, addressed by index, as vLLM's state indices do. | finding 81: fixed rows 226–248 tok/s against moving rows' 236–269; finding 158: Inkling 2 Mini, one stream 28.2 tok/s at 40 slots against 83.1 at one |
| 4.15 | A prompt need not stop the streams: read it in slices and decode a step between them. The slice sets the stall, and each slice is a pass over the weights, so the first token pays for small ones: 512 tokens cost it nothing, 256 cost 0.06 s, 64 cost 0.5 s. | finding 95 (r62, r63) |
| 4.16 | Stack a pool of rows once, when nothing is held. Growing it later holds the old rows, the new pools and a step's graph together. | finding 157: 22.0 GB held, 3.8 GB of pools and 3.25 GB of graph to grow to 20 rows; no room on 32 GB |
| 4.17 | A mode that fits only some conversation lengths needs a bound and the other mode behind it, changed while nothing decodes. | finding 157: rows in place up to rows × (longest + spare) = 1.5 × the token budget, moving rows past it |
| 4.18 | Scheduling blocks belong to the engine, keyed on what a decoder can do, not on the model: rows in use moved from the 27B to Inkling 2 with one function of its own for the count | finding 159 |
| 4.19 | What a row's draw needs from the vocabulary is a sum and a few candidates: take both where the logits are and read those, not every logit. A model whose config has no top-k still gets candidates, with their share of the softmax; the draw that falls past them reads its row. | findings 75, 164 |
| 4.20 | A batch that grows by making its pools again fails when the device is full, which is when it grows. Keep the pools at every slot and change what a step computes: a recorded step for the first rows in use reads and writes the same buffers. Tried both ways on Inkling 2: pooling again 397 → 184 tok/s and no room; first rows 388 → 392 with 12 streams among 40 slots 232 → 319. | findings 155–157, 159, 165 |
| 4.21 | Do what must be recorded again before it must: between a prompt's slices only a replay runs, so a step that reaches its bucket's end there leaves every reply waiting for the whole prompt. Record it a few tokens early, at a step of its own. | finding 167 |
| 4.22 | Inside a "write together" block, leave every flush to the block: a row write, a copy to host memory, a free of what was written. Count the graphs a join computes before and after: a version that deferred two of them still computed one graph a layer. | finding 192: a join of Inkling 2 Mini 40 → 0 graphs, a relend 28.5–31.7 → 11.5–14.0 ms |
| 4.23 | Count each conversation once when sizing the rows of a step: a prompt begun is busy, so the prompts waiting behind it are the group's later ones and the queue, not the whole group. A count passed in for a group has to be lowered as the engine begins each prompt of it. Test it at the threshold where the row count jumps (8 rows, then every slot). | finding 195: 8 prompts counted as more than 8, 40 rows for 8 conversations; 8 agents +25% once counted once |
| 4.24 | A step over the rows up to the last reply computes every row before it, idle or not. Place a new reply in the first free row: when that row holds a finished conversation kept for its follow-up, take that one row back to its own caches and swap, rather than decode past it. Round the rows stepped to 1, 2, 4, then fours, not to four at least. Log the rows each step computes, not only the replies: two 4-row batches of 4 replies differed by 20%, one stepping all 8 rows. | finding 215: one stream after another request 9.6 → 7.5 ms a step, 63.8 → 124.5 tok/s after a burst |
| 4.25 | A layout chosen at one batch size is a choice for that size: measure it at the sizes served and keep it from the size where it wins. | finding 220: the flat shift, from 32 rows, cost 4 rows 0.83 ms a step; 4 streams +7% with the plain concat under 9 rows; finding 223: 12 rows 0.65 ms a step faster with it, even at 24, so the bound went to 17 |
| 4.26 | Time the host between steps, not only the GPU in them: the step period less the step's span is what the host costs. Per-row bookkeeping that repeats each step (listing, pinning, a map of every tensor) grows with rows × layers and is done again for nothing when no cache changed. List once, skip what is already so, and compare before building a map. | finding 225: 4.8 ms of a 30.1 ms period at 40 rows; the pins' share removed, 40 short +3.0% |

## Common blocks

A scheduling block lives in the engine and asks what a decoder can do. A new model that batches gets each block by giving its decoder the method.

| Block | Problem it answers | What the decoder provides | 27B | Inkling 2 |
|---|---|---|---|---|
| Rows in use (`Engine.rowsInUse`) | every step stacks every slot | a step over some rows (`qwen.RowStepper`) | opt-in (growth crashed, finding 157) | on (finding 159) |
| Grow once | rows that grow while replies decode hold the old rows and the new | nothing | every slot stacked once | 1, 2, 4, 8, then every slot |
| Prompt in slices, a step between (`prefillSlice`, `stepBetween`) | arrivals stop the streams; late first tokens | `ReplaysRows` | on | on (finding 160) |
| First slots (`pickSlot`, `toFirstFree`, `packSlots`) | a reply in a late slot stacks every row before it | none for `toFirstFree`; `SwapRows` for `packSlots` | `packSlots` | `toFirstFree` |
| Pinned memory for marks at open (`PrepareHostCopies`) | the first prompt that keeps a mark waits for the copier | marks kept in host memory | on (finding 117) | on (finding 161) |
| Slices where they pay (`slicesHelp`) | a slice costs a forward whatever its tokens | nothing | off: every prompt sliced (the rule lost, finding 162) | on (finding 162) |
| Room at the edge (`edgeRoom`) | a reclaim that leaves the device full repeats at every allocation | nothing (backend) | 0: never | on (finding 163) |
| Candidates, not every logit (`StepRowsCandidates`, `StepRowsProbs`) | the host reads and scans every row's vocabulary each step | the decoder's step method | off: every logit read | on (findings 75, 164); the probabilities for a draw with no top-k on Inkling 2 only |
| A step over the first rows (`FirstRowsStepper`, `PrefixWriter`) | every slot is computed while few hold a reply | the decoder's `StepFirst`; the backend's `WritePrefix` | Qwen3.5 family: off (`MEMDOORLLM_ROW_PREFIX`) | Inkling 2: on (finding 165) |
| Stack first (`StackFirst`) | a burst read whole stacks every prompt at once | not yet a capability: asks for the model | on | no |
| Place decision (`placeRows`) | long prompts do not fit in place | not yet a capability: asks for the model | on | no |
| The ggml pin (`scripts/fetch-ggml.sh`, b13070) | past 8 rows an expert matmul synchronized the stream and turned CUDA graphs off; few-row matmuls and the chunked delta net were patches | nothing | 8 agents 365–366 → 385–389 tok/s (finding 166) | a burst of 40 387–410 → 491–504 tok/s (finding 166) |
| Record before the edge (`replayAhead`, `FitsRowsNow`) | a step that reaches its bucket's end between a prompt's slices skips them | nothing (backend) | on (finding 167) | no: its step checks its own limit |
| Room for the pools (`poolRoom`, `inklingRows`) | requests with long replies pooled rows the device could not hold, and every reply failed | the decoder's `PoolBytes` | its own: the token budget and `placeRows` (finding 106) | on (finding 168) |
| Attention by an indexed bias (`relFlash`, `ggml_flash_attn_ext_set_bias`) | a prompt's relative bias gathered for every slot and query, then scores, softmax and product each a tensor | a bias by distance (relative attention) | no: its attention has no relative bias | on (finding 169) |
| Ops in llama.cpp's node order (`CappedSwiGLU` as the situ nodes, `DepthMixRMS` as the mix nodes, `WeightedSum` as the experts' sum) | elementwise passes over the experts' activations, each in HBM | the same arithmetic as llama.cpp's graph for the model, node for node, so ggml-cuda's fusion for it fires | — | situ, depth mix, experts' sum (findings 173, 174, 203) |
| A per-row constant as one more row of the product (`relFlashParts`' sink row) | a pass over a large product output to subtract a per-row value | the value as an extra input row and a row of -1s in the weight | — | the relative bias's sink (finding 175) |
| A sliding visit's ring sized for what its rows reach by the ends of their replies (`MEMDOORLLM_INKLING_RING_FIT`) | 64 short prompts at 64 rows 351.7, 364.9 → 938.1, 900.3 tok/s, none dropped | finding 181 |
| The pooled rows' decode attention as one flash attention over the pool in place (`MEMDOORLLM_GGML_REL_FA_POOL`) | a step at 40 rows 36.0–39.2 → 35.1–36.4 ms; a burst of 40 +4–10% | finding 183 |

## What did not work

| Tried | Result | Where |
|---|---|---|
| Every expert on every row, to keep CUDA graphs past 8 rows | 418.9 → 305.1 tok/s at 32 | finding 36 |
| A step between prompt groups, vLLM's scheduling, with every row change recorded again | a burst of 40's median first token 2.92 → 3.54 s: 4 records of 256 ms instead of 1 | finding 194 |
| No spare past a told reply in the 27B's pools (`MEMDOORLLM_POOL_SPARE=32`) | 40 short +3.5%, 8 agents −11%, a burst's first token 7.7 → 14.7 s | finding 186 |
| Pooled flash attention in decode | faster early, slower late | #113 (reverted) |
| A floor of free device memory, conversations given up to hold it | burst of 40 564.1 → 456.9 tok/s, peak unchanged | finding 172 |
| Device top-k sampling candidates | `ggml_top_k` over 248k logits cost 1.6 ms, saved 0.9 | #113 (reverted) |
| Logits into page-locked memory | no change | finding 28 |
| Admitting prompts before the first step by the pool budget, not the device's free memory | never refused: the budget held about 35 conversations' caches, the device 33 | finding 197 |
| Checking the steps that stack more rows (8 → 40, 8 → 64) as the first step is checked | the burst of 40 at 435 tok/s and 28 s to a first token against 640 and 13, 216 refusals; the burst of 64 at 64 rows failed as before. Checking each prompt that joins a pooled row refused 15 agents' prompts step after step: 35 chunks/s | finding 197 |
| Making a prompt that found no room wait for the next step whenever a conversation begun is not pooled yet | no effect on 40 short prompts after a burst (530.9, 544.0 against 536.5, 541.5): the conversations had joined pooled rows, and the pools held the memory | finding 199 |
| Moving a new conversation down to a free slot only when the slot's idle conversation is not a row of the pools | one new conversation on slot 8 of 64 stacked every slot, pools past the budget, 14 of 64 replies failed; now it replaces the idle row below the few rows | finding 200 |
| Small inputs (leaves) through the kept buffers, to cut a burst's allocations | no effect: first token 11.63, 11.98 → 11.91, 11.73 s; they are the fast allocations, the caches the slow ones | finding 201 |
| The experts' weighted sum as a transposed copy and one matmul at 64 rows or fewer, not products and a tree of adds (8 kernels a call, 48 calls a step) | one stream 82.5, 85.5 → 85.4, 85.8 tok/s; 8 agents 223.2, 225.8 → 227.7, 221.9; a burst of 40 655.6, 653.9 → 620.5, 625.6; 40 short 845.7, 862.5 → 786.0, 804.2. The matmul at 40 rows is slower than the adds | Open, 13g |
| A slot's join skipped while no row is stacked, so that a failed join does not stack every row again | no effect: a burst of 40 653.9, 654.4 → 657.3, 657.2 tok/s; the 9 failed joins at a burst's start happen with stacks present | finding 202: the stacks were too small, the prompts sent back not counted as waiting |
| A mixed step: prompt chunks inside the decode steps, as vLLM schedules them (idea #134) | not built: a prompt read beside a step saves at most about one step a read, ~3% of a 16-agent run; prompt reads were 21.5% of it and the decode step twice vLLM's | measured, finding 201's traces |
| A larger or smaller prompt budget for prompts read together (2,048, 2,560, 4,096 tokens) | no effect: 40 prompts of 1,100 words read in 10.3–11.6 s in every cell | finding 202 |
| The Go collector tuned (`GOGC` 100, 400, off) during a burst's prompt reads | no effect: 11.03–11.37 s; collections were 0.45 s of 11 | finding 202 |
| Each attention piece of a chunk written in place in one output (`ggml_set_inplace`), not a chain of concats and a permuted copy | no effect: 40 prompts 8.68, 8.69 → 8.60, 8.65 s; one greedy reply of six changed | finding 203 |
| One attention piece for a whole chunk (`MEMDOORLLM_GGML_REL_PIECE=2048`) | no effect: 40 prompts 9.19, 8.84 → 9.17, 9.45 s | finding 203 |
| The 27B's launch-ahead on Inkling 2 (`MEMDOORLLM_GGML_GPU_SAMPLE=1 MEMDOORLLM_GPU_PIPE=1`) | no effect: one stream 77.3, 84.0 → 80.4, 84.1 tok/s; its decode GPU is already busy 97% | finding 203 |
