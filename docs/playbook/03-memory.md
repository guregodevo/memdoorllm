# 03 Memory

The number of streams a card holds sets its throughput and its $/M. Memory is measured, a stream at a time, and compared with the formula.

## Principles

| # | Principle | Evidence |
|---|---|---|
| 3.1 | Measure memory a stream: (used at N streams − used idle) ÷ N, and compare with the formula's cache a stream. Above twice the formula is a bug to find before claiming more streams. | `AGENTS.md` rule 11; finding 4 (Inkling 3.4× the formula) |
| 3.2 | Read what the device holds by owner, not by allocation log. The log shows what is made, not what is given back. | `MEMDOORLLM_GGML_MEMLOG=1` `ggml resident` lines; finding 46 found the 27B's second state copy this way |
| 3.3 | A prefix cache for a recurrent layer is a full copy of its state. Count it in the formula, and keep it where it costs least: host memory, read back when a turn returns to it. | finding 46 (150 MiB a 27B conversation, `MEMDOORLLM_HOST_MARKS=1`); finding 30 (Inkling's windows, 160 MiB) |
| 3.4 | Moving rows between batches must not hold them twice. Keep rows stacked across a change; write new states over the stack. | findings 40, 41 (`MEMDOORLLM_MOVE_ROWS=1`) |
| 3.5 | Size caches to what the request needs: prompt + `max_tokens`. Spare room grown by halves fills the card. | findings 17, 29 |
| 3.6 | The library's own pools count. ggml-cuda's pool of temporaries grew from 1.1 to 4.1 GB under load and was not given back. | finding 47 |
| 3.7 | Near the card's limit, reclaiming before failing finds little: at 31 of 32 GB the memory is live. Fix the holders, not the failure path. | finding 48 |
| 3.8 | A burst of work beside a full card fails where steady work fits: a prefill beside 19 running replies needed 4.2 GB. Bound bursts (requests started a round, prefill chunk). | finding 44 |
| 3.9 | Load-time work done at the first request doubles the weights' memory for a moment. Do it at load. | findings 38, 50, 117, 161; #103 |
| 3.10 | A collector is a costly liveness oracle when the heap is large. Where the code already knows what it keeps (pinned before a sweep), use that: a collection a flush cost 7 ms with 20 conversations in memory, and the collector still missed results the caller held. | findings 67, 68 |
| 3.11 | Count the caches kept for speed at the peak: a pool of freed buffers held ~1 GB of the 27B's 27 GB. Each is a memory lever to measure against its speed. | finding 69 |
| 3.12 | Size a card for the longest conversations it will serve, not the benchmark's prompts. Four 19k-token conversations filled what twenty 1,135-token ones did: a pool is as many rows as replies, each of the longest's room, and a session keeps up to four marks. | finding 91 (#141) |
| 3.13 | A reclaim that leaves the device full is repeated at the next allocation. When it frees less than a margin, give up a waiting conversation in the same call; count reclaims in the log before and after. | finding 163 |
| 3.14 | Admit by what the pools will take, not by the tokens: a pool pads every row to the longest reply's end, and a burst's first step pools rows for the prompts still waiting. Estimate it from the config and the device's free memory, and make the prompt wait. 20 short prompts with up to 16,384 tokens asked for 13.8 GiB of pools with 14.8 free, and every reply failed. | finding 168 |
| 3.15 | Find what fills the card before freeing anything for room. Giving up waiting conversations to keep 512 MiB free after each graph's allocation cost 19% of a burst and left the peak where it was: each flush's own allocation (about 3.4 GB for a 2,048-token chunk) filled it again. vLLM sizes its activations once at start and allocates nothing while serving | finding 172 |
| 3.16 | The rows a step can hold are set by the room each conversation takes, not by the step's speed: past it, conversations are dropped and read again and the box slows by half. A pool row sized for the longest conversation of the stack wastes the room the shorter ones do not use; pages given as tokens arrive are what lets more rows fit | finding 180 |
| 3.17 | A sliding window is the most a row reads, not what it holds: size a ring for what its row reaches by the end of its reply when that is less. A pool sized for the most a row could need is room no row uses | finding 181 |
| 3.18 | Free what is only kept before what is in use. A finished conversation's cache is a cache, a running reply's is its state: when the card is short, give up the least recently used waiting conversations first, as vLLM evicts cached blocks before it preempts a request. A rule that frees by a room check alone took running replies while 4 GB of finished ones stayed | finding 188: 16 agents after a burst of 40, 28–42 → 198–214 chunks/s |
| 3.19 | A memory pool that grows during serving and is never given back is taken at its peak at load: read one forward at the largest shape the server reads, then drop it. Grown later on a full device, an allocation inside a kernel launch cannot fail softly. Count the growths after ready with a shim on the allocator, not the crashes: a crash too rare to A/B still has a growth to see. | finding 193: ggml-cuda's pool, 6 growths after ready → 0, 2 aborts in 7 runs before |
| 3.20 | Free what is kept for a rare use at the point the next forward would free it anyway, not at that forward. One conversation's copy is small beside its caches; a burst reads N prompts before any step, and N copies held together are what the device lacks. Read memory held by owner after each of N prompt reads: an owner that grows by the same amount each time is held per conversation. | finding 195: a forward's whole span, 1,883 MiB a 1,539-token prompt, 4.3× its caches |
| 3.21 | A buffer sized to fit what is known now grows geometrically when it is outgrown, as an array does: fit it tight the first time, and give the next one a multiple of the last. Sized to the minimum each time, a workload that grows a little at each turn regrows it at each turn, and on fixed rows each regrowth restacks every row and records the step again. Log the sizes at each regrowth: a staircase of small steps is the sign. | finding 196: rings 608, 736, 768, 800, 832; 1.5× growth, 16 agents +14%, restacks halved |
| 3.22 | Admit work by what it holds before the step that packs it, not after. A request read and waiting for that step holds its unpacked size beside everything packed; count it against the device until then, and make the next request wait for that step, not for a request to end. The same for a request that found no room and is retried smaller: retry it at the next step. Read the device's free memory only where the collector's garbage is small: freed buffers still count as held until the collector finalizes them. | finding 197: a conversation's own caches 9 times its row; 33 read before the first step filled the card; every reply failed. Finding 199: a group read again after the next step, not after 500 tokens of a reply, +57% |
| 3.23 | Take device memory for each request from buffers made once, as vLLM's blocks are, not from the driver: `cudaMalloc` of a few MB costs 0.1 to 10 ms of host and `cudaFree` waits for the device, so a request that allocates per layer leaves the GPU waiting for its host. Find the slow ones by duration, not by count: the many small allocations are cheap. | finding 201: a burst's 11,136 per-prompt cache buffers, 1.7 s of 7.1 s of idle GPU; kept and taken again, +7% tok/s and the first token 15% sooner. The 26,189 small leaves pooled first: no effect |
| 3.24 | Know the memory at launch and ask before taking it, for every model. Compute the device's room for caches when the model opens (device, weights, working reserve) and admit work against it, as vLLM sizes its block pool once and admits against free blocks. Every path that takes memory it did not hold asks one gate first (`deviceRoom`) and takes the way that needs less, or waits. A check added after a failure is a rule missed: the room is part of the design of the path. | findings 256, 257: a forward of 7 conversations found no room at 27.7 GB, dropped them, crashed once; with the check, no change there and +4% where there is room. `AGENTS.md` rule 19; `defaults.go` (`defaultTokenBudget`, `resolvePoolBudget`, `deviceRoom`) |

## Where the 27B's memory goes at 20 streams (RTX 5090, 32,607 MiB)

From `MEMDOORLLM_GGML_MEMLOG=1` (r17, r20) and `nvidia-smi` peaks.

| Holder | MiB | Note |
|---|---|---|
| Weights, repacked | 15,272 | |
| Recurrent state, live | 2,992 | 20 × 149.6 |
| Recurrent state, prompt marks | 2,992, or 0 with `MEMDOORLLM_HOST_MARKS=1` | finding 46 |
| KV pools | ~1,872 | 64 KiB a token, room for prompt + reply |
| Outside memdoorllm's buffers (CUDA context, ggml-cuda pool) | 1,115 idle → 4,131 | finding 47 |
| Peak | 31,692; 27,490 with host marks | |
