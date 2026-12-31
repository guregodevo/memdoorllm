# 05 Prefill

Prefill reads a prompt in a few large forwards. It sets the time to first token and, with many short replies, a large part of a run.

## Principles

| # | Principle | Evidence |
|---|---|---|
| 5.1 | Compare prefill kernels against the best server on the same card, by kernel name. On the 27B the 4-bit matmul was within 4% of vLLM's; the rest was 111 against 21 ms. Classify by name with care: vLLM's attention and delta net kernels contain `cutlass` and a matmul pattern took them. | finding 51 |
| 5.2 | Start waiting requests before the next decode step, as many as there are slots once that fits: each group that joins later is a join and a recorded step. The bound on a round was memory (finding 44) until the rows of replies that end together came back at once (finding 147). Send a reply's first token when its prompt is read, so a larger round delays no first token (finding 149). | findings 44, 147, 149, 150 (`MEMDOORLLM_PREFILL_ALL=N`) |
| 5.3 | Order does not beat speed: the last of N first tokens is at least N prefills. | finding 45 |
| 5.4 | A cut of a fused projection over many tokens is not contiguous: a slice copies it. Feed consumers views where the kernels take strides. | findings 52 (480 copies, 17.3 ms), `MEMDOORLLM_GGML_FEWER_COPIES=1` (49 → 21.8 ms) |
| 5.5 | A recurrent layer's prompt scan is a sequence of dependent steps: its kernel must keep the per-token work small, or be chunked. ggml's token-serial delta net spends two 5-step shuffle reductions a column a token. | findings 53, 54 |
| 5.6 | Attention over a long prompt chunk without flash attention materializes the scores and converts types around them: 13.9 ms against vLLM's 2.4 on the 27B. | finding 51; open item 8 |
| 5.7 | Larger prefill chunks are faster until memory: 2,048 / 512 / 256 tokens gave 407 / 428 / 457 ms for the 27B. | r14/r15 in #113 |
| 5.8 | Read data where it lies, and keep state in the layout its reader wants. A view the consumer reads by its strides removes a copy; a strided join where the copy was costs about the same (concat 1.4 → 5.6 ms while copies fell 17.6 → 8.3). The lasting fix is the layout: the conv tail stored as the conv reads it. | findings 52, 63 |
| 5.9 | Count copies by call site after each change: the 27B's prompt copies moved from the delta net (its paths now read in place) to attention (64% of 38.2 GB for 6 prompts). | finding 64 (`MEMDOORLLM_GGML_COPYLOG=1`) |
| 5.10 | A state kept inside a prompt is a cut in the recurrent layers' scan, not a forward of its own: the weights are read once either way. Judge the rounding it brings against the floor, the same prompt read in other chunks, not against bits. | finding 101 (`MEMDOORLLM_PASS_MARK=1`) |
| 5.11 | Profile the host's CPU time against its wall time: a gap is the host waiting on the device. A lookup the device does in one op must not be a host loop: the 27B's embedding, three synchronous reads a token, was 24 ms of a prompt's 31 ms of recording; the ops themselves under 1 ms. | finding 102 (`MEMDOORLLM_GGML_EMBED_ROWS=1`) |
| 5.12 | A slice of a prompt is a forward of its own, with a cost that does not depend on its tokens (Inkling 2 Mini: ~85 ms, ~10,000 kernels launched one by one). Slice only where a step between slices serves a reply and no prompt waits; measure the rule on each architecture, the 27B lost with it. | finding 162 |
| 5.13 | A prompt's first chunk takes the path its later chunks take. A fused attention that needs caches in buffers gets them made at the first chunk: what it keeps in the kernel (scores, bias, weights) the generic chain writes to the device once each. | finding 163 |
| 5.14 | Look in the pinned library before writing a kernel. A bias that depends on each key's distance from each query is a flash attention with an indexed bias in ggml b13070 (`ggml_flash_attn_ext_set_bias`): the gather, scores, softmax and product of Inkling 2's prompt attention went into one kernel, 271.9 → 203.2 ms of GPU time a prompt. Then measure what is left by wall time: removing the copies around it moved nothing. | finding 169 |
| 5.15 | Build the graph as llama.cpp builds the model before fusing anything by hand. ggml-cuda fuses llama.cpp's own node order for the models it carries (Inkling 2: l2 clip, situ, depth mix, short conv, loop controller); the same arithmetic in another order runs unfused. The capped SwiGLU as llama.cpp's ten situ nodes became one kernel; the depth mix as its eight mix nodes, the norm inside, another | findings 173, 174; finding 207: the looped layers' messages, mixed as llama.cpp mixes them, one kernel each |
| 5.16 | A constant for each row of a product's output belongs in the product: one more column of the input against a column of -1s in the weight. A pass of its own reads and writes the whole output again; the bias of a prompt's relative attention is 100 MB a layer. Check what the product rounds the constant to (TF32 on a GPU) | finding 175 |
| 5.17 | Before patching a kernel, measure what it would gain with a throwaway build that drops the missing feature: the flash MMA kernel ran a prompt's shapes in 53.1 ms against the tile kernel's 103.0, so a bias patch is worth 35–45 ms, not the 80 the gap to vLLM suggested | finding 177 |
| 5.18 | Read the prompts that wait in one forward, each conversation on its own fourth axis: a short prompt's forward costs about what a long one costs (5.12), and 8 prompts of 100 tokens read in one cost what one of 800 tokens costs. Give the batched forward the operations that take the conversations as an axis (one flash attention, one convolution), not a loop over them: the loop read 8 prompts in 404–491 ms, the axis in 308–313 | finding 185 |
| 5.19 | Begin waiting requests as vLLM schedules them: every request a slot takes in one round, and their prompts in one forward up to a token budget. Reading them one by one left the forward's fixed cost (5.12) on each: 64 short prompts 314–328 → 445–447 tok/s, a burst's last first token 6.8–7.1 → 3.5–3.9 s | finding 189 |
| 5.20 | Size the budget of prompts read together by memory, not by speed, and shrink it when it finds none. 2,048 tokens beat 1,024; 4,096 lost 6× on a burst, each group that found no room read again whole and failing again | finding 189 (`MEMDOORLLM_PROMPT_ROWS_TOKENS`) |

| 5.21 | Time each node of a prompt's graph by the model line that recorded it before choosing what to cut: name the nodes at record time, synchronize around each in a throwaway ggml-cuda build, and subtract the per-node floor. Inkling 2's 133 ms split 55 matmul, 18 attention, 60 glue, with the largest glue group one function. | finding 204 |
| 5.22 | Sample the engine thread's stacks when the host's time is a wait. A wait in cgo shows the call that blocks, not the work it waits for: a full launcher queue, a settle before a read, an allocator freeing with `cudaFree`. | finding 204 |
| 5.23 | A copy removed by doing more arithmetic gains only where the arithmetic stays small: block-diagonal weights for three gates removed three copies a layer and gained on long single prompts, then lost 3–8% on bursts of 8 and on agents, where the weights' bytes dominate. | finding 204 |
| 5.24 | Remove a copy by reading in place, not by reshaping the arithmetic: norms through permuted views, matmuls batched over the axis the copy moved, the output written through views in the order its reader wants. The same three gates' copies removed this way gained 5.6% on 40 prompts and lost nowhere. | finding 205 |
| 5.25 | Measure a change worth a few percent on a host where one arm's runs agree within 1%: three alternated rounds, the host's load recorded. Token-order attention read as noise on a loaded host and as 3.6% on a quiet one. | findings 204, 206 |
| 5.26 | Check that a change reaches the code it changes before measuring it: an interface asserted on the model's context, not on the backend inside it, was never taken, and a run of three rounds measured nothing (greedy replies the same as main's). Count the copies by model line after the build. | finding 208 |
| 5.27 | Attribute the GPU's idle time before guessing at it: take the gaps over 1 ms in nsys and sum the CUDA calls inside them by name, and the uploads by size. A size that is a multiple of a model dimension names its site (9,216 bytes = 3 × 768 floats: a conv tail of zeros). Zeros a graph reads are a fill node, never an upload. | finding 210 |
| 5.28 | Nothing between two prompts should synchronize with the device: a read of a weight's row, a free-memory query that asks the device's properties. Keep on the host what does not change (a weight's rows), and call the one runtime function needed. | findings 211, 212 |
| 5.29 | A forward has a fixed cost, so a state kept for later is worth a forward of its own only when it saves more tokens than that cost reads. On Inkling 2 a forward of 2 tokens took 22 to 30 ms where 105 took 44: a mark 2 tokens past the one returned to was never returned to and cost a third of the prompt's read. Count a forward's fixed cost in tokens (60 here) and keep no state closer than that to one already kept. | finding 232: 8 agents +7.9% |
| 5.30 | A lone prompt and prompts read together take different paths. A change measured on a lone read is checked on the batched path before it is measured on a burst: a view that the batched path's reshape cannot keep is a copy there again. | Finding 295: the convolution window's lag cuts as views gained about 1 ms a lone read and nothing on a burst of 40, read through `dynamicConvRows`. |
| 5.31 | A mask does not make a key free: a key under a mask is still gathered, still cast and still read by the kernel that skips it. When a layer can only see part of the prompt (a sliding window), hand its attention that part, and make the mask the size of that part. | Finding 475: 39 of Muse Glimmer's 52 layers see 2,048 tokens and were given 30,000; cut to the window, a 30,000-token prompt's first token went from 30.7 to 22.9 s and a chunk's memory from 967 to 718 MiB. |

## What did not work

| Tried | Result | Why |
|---|---|---|
| Inkling 2: a launcher thread with async compute, the frees queued behind the graphs | 6–8% on 40 prompts read one by one | the engine still waits for the GPU before each prompt's embedding rows; without that wait it runs a prompt ahead and the device fills, since a queued free still holds its memory (finding 204) |
| Inkling 2: one kept arena for prompt graphs | no change | the frees it saves are not where the engine waits (finding 204) |
| Inkling 2: the message gates folded into block-diagonal matmuls | +4.5% on 40 prompts, −3% a burst of 8, −8% agents | three times the weights read; vLLM stores the messages by stream instead (finding 204) |
| Inkling 2: relative attention with q and its output in token order, on a loaded host | within noise | the arms' spread was 8%; on a quiet host it gained 3.6% and is the default (finding 206) |
| Inkling 2: `MEMDOORLLM_EMBED_ROWS`, prompt budgets of 2,400 and 4,096 tokens | slower | finding 204 |
| Inkling 2: a prompt's relative attention in one piece, not pieces of 128 queries a sliding layer | within spread, agents −1% | the whole chunk reads twice the keys a piece reads; the pieces' concats cost about that (finding 208) |
| Inkling 2: a short convolution's input in one concat, the window a transposed view (llama.cpp's ssm_conv input) | 40 prompts +2.7% | the window the cache keeps is then strided and copied again where it is sliced (finding 213) |
| `GOGC=400`; no forced collection before a large flush | within spread; the second fails the cell (out of room 158 times) | the collection is 2.2 ms a prompt flush and finds the temporaries (finding 213) |

## The 27B's prefill, one ~1,150-token prompt (nsys, RTX 5090)

| Kind | memdoorllm (r21) | vLLM 0.34.0 (r18) | Lever |
|---|---|---|---|
| 4-bit matmul | 254.6 ms | 244.2 ms (Marlin) | 4%: Marlin's kernel |
| Gated delta net | 48.9 ms; 25.8 with layout 6 (finding 54) | 7.8 ms (chunked, FlashInfer) | kernel mapping, then chunking |
| Copies | 21.5 ms | 0 | views (5.4) |
| Attention | 13.9 ms: softmax 6.1, QK gemm 2.5, f16/f32 converts 5.3 | 2.4 ms | flash attention for prompt chunks |
| The rest: elementwise, norms, conv | 26.9 ms | 11.1 ms | fusion |
| All kernels | 365.8 ms | 265.4 ms | |
| GPU idle between kernels | ~45 ms | ~17 ms | fewer kernels |
| Wall | 410 ms | 282–324 ms (hosts differ) | |
