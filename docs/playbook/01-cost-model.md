# 01 Cost model

## Principles

| # | Principle | Evidence |
|---|---|---|
| 1.1 | Decode is bound by the bytes a step reads, not by arithmetic. Compute the ceiling before measuring: bytes a step ÷ the card's bandwidth. | `docs/performance.md` "The ceiling"; `hyperscalr speed MODEL --batch N --context C` |
| 1.2 | A dense model reads its weights once for all B conversations of a step: batching multiplies throughput until memory runs out. A mixture of experts touches more experts as B grows (u(B)), so it gains less. | finding 20 (experts read at the card's bandwidth); the 27B with the same flags: 12 → 20 streams 450.5 → 557.0 tok/s (r13) |
| 1.3 | Report a speed as a share of its ceiling, and a cost as $/M out against the cheapest API host. A tok/s alone says nothing about how much is left. | `AGENTS.md` rule 5; "Against OpenRouter" |
| 1.4 | Measure the best other server on the same box before choosing what to change. vLLM's numbers separated a decode problem from a ramp problem in one run. | finding 42 (vLLM 2.1–2.5× memdoorllm); finding 43 (memdoorllm's steady decode was already vLLM's rate) |
| 1.5 | A run's throughput is decode plus the ramp: prefill, replies joining and ending. At 20 streams of 1,000-token replies memdoorllm's steady decode (784 tok/s) matched vLLM's whole run (775): most of the gap was the ramp. | finding 43; finding 33 (Inkling: 21 of 93 s prefill) |
| 1.6 | The first token of the last of N requests is at least N × one prefill, whatever the order they start in. Only a faster prefill moves it. | finding 45 (20 × 0.41 s = 8.2 s; vLLM 20 × 0.32 s) |
| 1.7 | Before optimizing joins for staggered arrivals, compute the wall's floor: the last arrival's time plus its reply. When the run ends there, the step at the row count of the tail decides the throughput. | finding 83 (r54): 28.5 s + 0.37 s + 511 × 14.1 ms for vLLM; memdoorllm's step floor is ~3.5 ms higher at any row count |
| 1.7 | A burst's wall time is its last first token plus its decode steps. Mixing prompt chunks into decode steps lets early streams start sooner but does not move the last first token: for a burst, only prefill speed and the step count. Mixing matters for staggered arrivals, measured apart. | finding 61 (both servers within 0.2 s of the formula) |

## Numbers to keep in mind (RTX 5090, 32 GB, ~1,450 GB/s)

| Model | Weights | State a stream | One stream ceiling | Measured best |
|---|---|---|---|---|
| Qwen3.8-27B 4-bit | 16.05 GB | 149.6 MiB recurrent + 64 KiB a token of KV | 97 tok/s | 582.2 tok/s at 24 streams (finding 46); 595.1 with layout 6, opt-in, unmerged (finding 54); vLLM 772 at 20 |
| Inkling 2 Mini 4-bit | 17.31 GB | sliding window 1,024 + global KV | 431 tok/s | 462.5 tok/s at 40 streams (finding 35) |
