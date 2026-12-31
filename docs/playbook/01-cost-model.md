# 01 Cost model

## Principles

| # | Principle | Evidence |
|---|---|---|
| 1.1 | Decode is bound by the bytes a step reads, not by arithmetic. Compute the ceiling before measuring: bytes a step ÷ the card's bandwidth. | `docs/performance.md` "The ceiling"; `gpudoor speed MODEL --batch N --context C` |
| 1.2 | A dense model reads its weights once for all B conversations of a step: batching multiplies throughput until memory runs out. A mixture of experts touches more experts as B grows (u(B)), so it gains less. | finding 20 (experts read at the card's bandwidth); the 27B with the same flags: 12 → 20 streams 450.5 → 557.0 tok/s (r13) |
| 1.3 | Report a speed as a share of its ceiling, and a cost as $/M out against the cheapest API host. A tok/s alone says nothing about how much is left. | `AGENTS.md` rule 5; "Against OpenRouter" |
| 1.4 | Measure the best other server on the same box before choosing what to change. vLLM's numbers separated a decode problem from a ramp problem in one run. | finding 42 (vLLM 2.1–2.5× memdoorllm); finding 43 (memdoorllm's steady decode was already vLLM's rate) |
| 1.5 | A run's throughput is decode plus the ramp: prefill, replies joining and ending. At 20 streams of 1,000-token replies memdoorllm's steady decode (784 tok/s) matched vLLM's whole run (775): most of the gap was the ramp. | finding 43; finding 33 (Inkling: 21 of 93 s prefill) |
| 1.6 | The first token of the last of N requests is at least N × one prefill, whatever the order they start in. Only a faster prefill moves it. | finding 45 (20 × 0.41 s = 8.2 s; vLLM 20 × 0.32 s) |
| 1.7 | Before optimizing joins for staggered arrivals, compute the wall's floor: the last arrival's time plus its reply. When the run ends there, the step at the row count of the tail decides the throughput. | finding 83 (r54): 28.5 s + 0.37 s + 511 × 14.1 ms for vLLM; memdoorllm's step floor is ~3.5 ms higher at any row count |
| 1.7 | A burst's wall time is its last first token plus its decode steps. Mixing prompt chunks into decode steps lets early streams start sooner but does not move the last first token: for a burst, only prefill speed and the step count. Mixing matters for staggered arrivals, measured apart. | finding 61 (both servers within 0.2 s of the formula) |
| 1.8 | Place every costly kernel on the card's roofline before changing it: its FLOPs over the bytes it moves from HBM, against the ridge point (peak FLOP/s ÷ bandwidth; 137 FLOP/byte on an RTX 5090 at 400 W). Below the ridge, fewer bytes is the only gain: fuse the op, keep the intermediate in SRAM, read in place. Above it, the arithmetic is the cost. Decode GEMMs rise toward the ridge with the rows a step, so the rows the card's memory holds set their speed | finding 172: of a prompt's 1,186.7 ms on the GPU, 1,055 were ops under 1 FLOP/byte; the expert GEMMs above the ridge matched vLLM's |
| 1.9 | A batch's speed is set by how many conversations fit in one wave, not only by the step. When the card's memory holds fewer rows than requests, the rest wait for a reply to end, and a run of N requests becomes several waves. Free the memory each row reserves but never writes before making the step faster | finding 182: ring fit, 64 short prompts at 64 rows 351.7 → 938.1 tok/s with a step 3.7% faster a token; one wave instead of two, none dropped |
| 1.10 | A copy a reader could avoid by reading in place is the cheapest work to remove: it changes no value, so a bit-for-bit test proves it and no accuracy run is needed. Chase them before writing kernels. Each is small; together they move a cell. | Findings 289 to 294: a stacked product read as a view, attention pieces written once, a transpose and cast in one copy, cuts as views; each 0.3 to 1.8% on a burst of 40, which went from 98% of vLLM to ahead. One can be the whole step: a tied head cast and transposed its unquantized table at every token, 69% of the kernel time, and reading it in place gave 3.2× at one stream (finding 478). |

## Numbers to keep in mind (RTX 5090, 32 GB, ~1,450 GB/s)

Measured on one host at 400 W (finding 172): a dense bf16 matmul 209 TFLOP/s, a device copy 1,530 GB/s, so the ridge point is 137 FLOP/byte.

| Model | Weights | State a stream | One stream ceiling | Measured best |
|---|---|---|---|---|
| Qwen3.8-27B 4-bit | 16.05 GB | 149.6 MiB recurrent + 64 KiB a token of KV | 97 tok/s | 582.2 tok/s at 24 streams (finding 46); 595.1 with layout 6, opt-in, unmerged (finding 54); vLLM 772 at 20 (r13). Later, with no flag set: 677.3 tok/s in a burst of 40 against vLLM's 638.9 (finding 387) |
| Inkling 2 Mini 4-bit | 17.31 GB | sliding window 1,024 + global KV | 431 tok/s | 462.5 tok/s at 40 streams (finding 35) |
