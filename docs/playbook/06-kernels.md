# 06 Kernels

memdoorllm runs ggml (llama.cpp b13070; b8640 until 2026-12-08). Facts about ggml-cuda that decided a change are in `AGENTS.md` ("ggml-cuda facts"); this chapter is how to work with them.

## Principles

| # | Principle | Evidence |
|---|---|---|
| 6.1 | Change ggml by a patch script in `scripts/ggml-patches/`, applied by `scripts/fetch-ggml.sh --cuda`. The build's tag carries the patches' checksum, so a changed patch rebuilds; the release cache key names them too. | `gdn-inplace.py`; #115 |
| 6.2 | Add a new kernel beside ggml's and switch to it by the node's `op_params`, set from Go behind a flag. The CPU op and the op's constructor ignore `op_params`, so an unpatched build runs as before. | `gdn-inplace.py` (`op_params[8]` since b13070, whose own op uses [0] to [2]); `gdn-tiles.py` (`op_params[1]`, branch `chunked-gdn`) |
| 6.3 | Count a kernel's instructions per unit of work, not only its bytes. By its code, ggml's delta net spends ~43 warp instructions a state column a token, 12 of them arithmetic (a count, not a profile). Measured: three changes to its memory reads did nothing; a mapping with fewer shuffles cut a scan from 1.25–1.44 to 0.91–0.94 ms. | findings 53, 54 |
| 6.4 | Put the reduced dimension in a lane, not across the warp, when the reduction repeats every step. 4 lanes a 128-row column: 2 shuffles instead of 5, four accumulators a lane. | finding 54 |
| 6.5 | Measure layouts of one kernel in one build, chosen at run time, so one GPU run compares them. | `MEMDOORLLM_GGML_GDN_TILES=1-7` (branch `chunked-gdn`) |
| 6.6 | A changed summation order changes the bits. A kernel that keeps each output's arithmetic order gives the same bits; say which one a change is. | layouts 1–5 the kernel's bits, 6–7 not (findings 53, 54) |
| 6.7 | ggml-cuda gives each output element of `mul_mat_vec_f` a warp, gives up CUDA graphs past 8 rows of `mul_mat_id`, runs cuBLAS in TF32, and quantizes a 4-bit matmul's input to 8 bits. Plan around these. | `AGENTS.md` facts; findings 22, 34 |
| 6.8 | A graph allocator whose reserve failed is not reused: make a new one for a retry. | finding 49 |
| 6.9 | Price a kernel before fusing it away: trace a step, count the kernels and their time, and take the saving from a change already measured on the same kind of kernel. ~770 elementwise kernels a step were worth ~0.7 µs each; the ~190 copies and transposes #130 removed were worth ~5 µs each. | findings 84, 86 (r56, r57) |
| 6.10 | A step that hardly changes with the rows is bound by what it reads once: the 27B's 4-bit matmul is ~13 ms at 6 rows and at 20. Fewer small kernels do not move that floor. | finding 84 (r56) |
| 6.11 | Time a step by part before pricing its kernels: the graph call, the read, and the time between steps on the host. At 40 rows of Inkling 2 the host's sampling was 20% of the step and no kernel was in it. | finding 164 |
| 6.12 | Keep an attention's scores in shared memory: one flash kernel that reads the keys and values where they lie, with the bias and the sink set on it, writes no score matrix to device memory and reads none back. Keep the values in the layout the kernel reads, so nothing is copied before it | finding 183: the pooled decode attention of Inkling 2 at 40 rows, a step 3–5% faster, a burst of 40 4–10% |
| 6.13 | Give a scale to the op that can apply it in its epilogue, in the shape it folds. A multiply after a matmul is a pass over the output in device memory; in the epilogue it is a multiply in registers. Read the op's fold condition: ggml folds an NVFP4 expert scale only with one value per expert, and a scalar 1 cost a pass of its own. | finding 187: Inkling 2, 126.8 → 116.7 ms of GPU for an 800-token prompt |
| 6.14 | Count a step's nodes by the call site that made them before writing a kernel: the site with the most kernels may already have a ggml op that computes it in one (a short convolution's product and sum is `ssm_conv` over the window). | finding 216: 136 kernels a step fewer, +2% every cell |
| 6.15 | A matrix of short rows (K = 64) times a vector gives the vector kernel a block a row: thousands of one-warp blocks at a sixth of the card's bandwidth. Swap the operands where the memory out is the same (one token), so the product goes to a matrix kernel; check which kernel the backend really picks (ggml-cuda gives a lone transposed vector back to the vector kernel). Profile with programmatic dependent launch off: with it on, a kernel's time includes its wait. | finding 217: the gate products 433 → 181 µs a step, one stream +3.3% |
| 6.16 | Before writing a fused kernel for a block of a model llama.cpp serves, read its graph code and ggml-cuda's `fusion.cu`: the backend may already fuse that block when the nodes come in llama.cpp's order. Build the same ops the same way and check in nsys that the fused kernel runs. | finding 218: the MLP gate's ten kernels as `loop_ctrl`'s two, one stream +2.7% |
| 6.19 | A state that a step only shifts is shifted in place, in the kernel that reads it: one kernel reads the stored inputs and the new one, computes, and writes the shifted state back. Building the new state as a tensor costs a concat, a layout copy and a copy into the next step's input, each a launch per layer. | finding 224: 40 short prompts +13.6%; vLLM's `_sconv_kernel` |
| 6.20 | A kernel that reads a cache under a mask skips what the mask hides, by block, wherever the hidden blocks lie: a ring's visible slots are a band that wraps, so a bound from the end stops working once the ring has gone round. Take the bound from the mask on the device, each step, so a recorded graph keeps its shapes. Test it on a second burst, not only on a new server. | finding 227: 40 short +6.3%, 12 short +4.5%, the same bits; ggml-cuda's `KV_max`, vLLM's paged keys |
| 6.21 | A graph that is computed again unchanged says so to the backend. ggml-cuda compares every node of a replayed graph with its captured CUDA graph before each launch unless the graph carries a uid: 0.45 ms for 9,000 nodes, the same at one row and at 40. Look at the CUDA API calls between two steps' kernels (nsys, the RUNTIME table), not only at the kernels: a hole with no call in it is the host inside the backend. | finding 231: one stream +5.5%, the same bits; llama.cpp's scheduler sets `cgraph->uid` |
| 6.22 | A chain of small element-wise kernels over a handful of values costs their launches, not their arithmetic: about 1 us each on an RTX 5090 whatever they compute. Count the chain's kernels a step and write the chain as one or two kernels. An MoE router's seven became two, 233 kernels a step fewer. A removed kernel was worth 0.7 us of a step here, less than its own run time: expect that, the device overlaps short kernels. | finding 236: one stream +2.2% |
| 6.18 | A top k of a short row is a warp's job: k rounds of a warp argmax over values held in registers, no shared memory and no sort of the rest. A general sort sized for any row spends most of its time on the values it then throws away. | finding 222: the router's top 8 of 128 6.96 → 1.97 µs, one stream +4.7% |
| 6.17 | A backend's kernel choice can turn on the number of columns: trace the step at each batch size served, not only at one row. A thin weight past the vector kernel's column limit can be given its columns as batches of one column, with the same memory out. | finding 219: the router 11.55 → 3.23 µs at 4 rows, 4 streams +10.6%; finding 223: to 16 rows, where `mul_mat_f` ends, 12 short prompts +11.5% with finding 223's shift bound |

## The delta net kernel, measured (1,124 tokens × 48 heads of 128, RTX 5090)

| Layout | ms a scan | Bits |
|---|---|---|
| ggml's (a warp a column) | 1.25–1.44 | reference |
| Tiles in shared memory, 5 block shapes (1–5) | 1.09–1.47 | same |
| 4 lanes a column (6) | 0.91–0.94 | rounding |
| 8 lanes a column (7) | 1.00 | rounding |
| vLLM's chunked kernel, for scale | ~0.16 (7.8 ms ÷ 48) | |
