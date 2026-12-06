# 02 Ceiling and budget

An edit cannot gain more than the failures it can reach. Measure them before buying an edit run.

## One run at a large cap gives every smaller cap

A reply that finished in T tokens finishes under any cap of at least T. `memdoorllm eval curve` reads one score file and prints the share finished and right at each budget.

Qwen3.5-4B, thinking on with the block left to the model, 280 problems, run twice (2026-11-29, 2026-11-30):

| Cap | Right |
|---|---|
| 2,048 | 43% |
| 4,096 | 46% |
| 8,192 | 59% |
| 12,288 | 73% |
| 16,384 | 79% |

With the block opened (40 problems, n small): 0% at 4,096, 40% at 8,192, 77.5% at 12,288, 85% at 16,384. No reply finishes under 4,096 tokens.

## Split the failures

| Kind | Share with the block opened (40 problems) | Reachable by |
|---|---|---|
| Ran out at the cap | 6 of 40; one of them still answered right | a larger cap, or an edit that shortens thinking |
| Finished wrong | 0 of 34 | nothing tried here |
| Did not think | 0 of 40 | the harness, not an edit |

## The two-mode formula (kept for the record)

acc(T) = a_f·p·F_fast(T) + a_s·(1−p)·F_slow(T), with p 0.54, a_f 0.79, a_s 1.0. Fitted to 8,192 it predicted 78% at 16,384; 79.6% was measured. It described the unopened block: p is the share of replies that skipped thinking. With the block opened, p is 0 and the formula reduces to the share of thinking replies that finish.

## Budget of a run

| Host | Throughput | 280 problems at 16,384 |
|---|---|---|
| Mac (MLX), 4 in flight | about 45 tok/s on long replies | block opened: 40 problems took about 3 h |
| RTX 4090, `MEMDOORLLM_PARALLEL=8` | $0.36 to 0.39/h | block left to the model: 56 min; block opened: about 1 h 50 |
| RTX 4090, 16 streams | | runs out of device memory near 11k tokens (memdoorllm #98) |
| RTX 5090, 27B, 8 at a time | $0.50 to 0.62/h | runs out of device memory on long replies; 4 at a time still fails now and then, about 137 tok/s |

## On another model

| Step | Command |
|---|---|
| Run the checkpoint once at the largest cap you can afford | `memdoorllm eval --max-tokens 16384 …` |
| Read the curve | `memdoorllm eval curve --budgets 2048,4096,8192,12288,16384 SCORE.json` |
| Count failures by kind | `memdoorllm eval failures SCORE.json` |
| Decide | if most failures are of a kind no edit reaches, stop here |
