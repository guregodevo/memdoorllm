# 02 Measuring

## Principles

| # | Principle | Evidence |
|---|---|---|
| 2.1 | Profile before choosing what to change: kernels (`nsys stats --report cuda_gpu_kern_sum`), API calls (`cuda_api_sum`), host (Go pprof). A guess ranked the costs wrong twice in one day. | `AGENTS.md` rule 13 |
| 2.2 | Compare arms on one box in one run. Hosts with the same GPU differ by up to 1.6×. | `AGENTS.md` rule 14 (166 against 273 tok/s); the 27B at 20 streams: 503.5 on one 5090 host, 556 on another (r17, r16) |
| 2.3 | Send one short request after each start before timing anything. The first forward repacks the weights: ~26 s, and with a long prompt it runs out of memory. | findings 38, 50 |
| 2.4 | Batched or queued: if the time to first token grows by a fixed step per request, the requests were queued, whatever `MEMDOORLLM_PARALLEL` says. | finding 1; `AGENTS.md` rule 6 |
| 2.5 | Pin the commit a GPU host builds, and read the build's own record before the results. A branch name resolved seconds after a push gave the previous commit. | findings 56, 171 |
| 2.6 | Check in the trace or log that the new path ran. A flag the build ignores measures the old code. | finding 56 (r26: "layout 6" ran the old kernel, nsys showed `gated_delta_net_cuda`); finding 171 (a default printed on, no flash kernel in the trace) |
| 2.7 | Time a kernel on its own at the model's sizes, chaining runs and reading back only the end. A read-back of the outputs can be larger than the kernel. | r24: 27 MB read back hid the kernel; r25: ten scans chained through their state |
| 2.8 | When a cost model and a measurement disagree by more than 2×, find why before changing the parts. Three changes aimed at the delta net's memory loads did nothing: the cost was instruction count. | finding 53 |
| 2.9 | Count the host's calls on the device in one step before changing the step: what reads, writes and waits, and how often. The ~80 calls a step nsys counted were 54 embedding-row reads, 23 small writes and one logits read. | finding 60 (`MEMDOORLLM_GGML_HOSTLOG=1`) |
| 2.10 | Measure a toolchain bump like any change. Go 1.25 → 1.26 changed nothing on the 27B; the bump was for fixes and the build it unblocked. | findings 58, 62 |
| 2.11 | An A/B runs both builds on one host, back to back. An arm from another run, another branch or another host is not a baseline: a change looked +17% against another branch on another host and was +5.9% against main on its own. | finding 70 (r37, r38, r40) |
| 2.12 | Stop a server by what it alone has (its port), and log which binary answered each arm. Servers stopped by a name the binaries did not carry: seven arms measured the first one. | finding 70 (r39) |
| 2.13 | A CPU profile does not see a thread asleep in a device wait. Read time beyond a graph's compute as host work only once a GPU timeline or a profile accounts for it: a prompt's "~200 ms of host work" was, by profile, ~25 ms of Go and a wait the profile cannot place. | finding 77 (r44, r46) |
| 2.14 | A share of another server's speed is a same-host figure or an estimate, and says which. Three hosts with the same card ran the same memdoorllm at 559, 625 and 667 tok/s; the cross-host share read 81%, the same-host one 75%. | finding 80 (r49, r50, r51) |
| 2.15 | Log the host's load beside each arm and reject a loaded host. A shared host at load 106–127 took memdoorllm's staggered run from 257 to 203 tok/s and left vLLM's at 287: host work is memdoorllm's, not vLLM's. | finding 82 (r53, r54) |
| 2.16 | A rare event in a timed cell is counted against a build only once its cause is logged in both. A faster build moves when a row reaches an edge; a stall 5 of 11 runs on one build and 0 of 11 on the other was the same skip in both, with the same arrival seed. | finding 166 |

## Tools on a rented GPU host

| Tool | Works | Note |
|---|---|---|
| nsys | yes | not in the CUDA image: `apt-get install -y cuda-nsight-systems-12-9`; `--cuda-graph-trace=node`, or kernels inside CUDA graphs are missed |
| ncu | no on vast | `ERR_NVGPUCTRPERM` (finding 55): time variants of the kernel instead |
| `MEMDOORLLM_GGML_MEMLOG=1` | yes | `ggml resident` lines: what each buffer holds, and how much of the device is outside memdoorllm's buffers |
| `MEMDOORLLM_PREFILL_TRACE=1`, `MEMDOORLLM_BATCH_STATS=1`, `MEMDOORLLM_GGML_TIMING=1` | yes | where a prefill's and a step's wall time goes |
| `MEMDOORLLM_GGML_COPYLOG=1`, `MEMDOORLLM_GGML_HOSTLOG=1`, `MEMDOORLLM_PPROF=ADDR` (branch `host-paths`) | yes | copy bytes by call site; host reads, writes, waits and their time by call site; Go's profiles |
| `nvidia-smi -lms 500` | yes | peak memory over a run |

## Traps met

| Trap | What happened | Finding |
|---|---|---|
| A host without network to a dependency | go.dev and proxy.golang.org unreachable: setup failed | 57 |
| A CPU without AVX | SIGILL as ggml loads | 57 |
| Compat `libcuda` on a GeForce card | memdoorllm served on the CPU | 32 |
| `pkill -f` over ssh | killed the ssh shell itself | operating notes |
| A test whose inputs explode | random keys grew the delta net's state to 1e18; a relative tolerance meant nothing | chapter 07 |
| nsys's OS trace on a Go program | it recorded one row: Go's locks do not go through libc. Locks are read from Go's mutex and block profiles | 133 |
| A client that sleeps between requests | each sleep showed as 0.3 s of GPU idle in the trace | 133 |
| vLLM traced without `--cuda-graph-trace=node` | its forward is one CUDA graph: the trace showed 29 kernels a step and a GPU 90% idle | 135 |
| A kernel timed on one weight repeated | the GPU's cache served it: 2.08 TB/s, above the memory's speed. Cycle several weights | 137 |
| A kernel timed alone against the same kernel in a step | the host capped the card's power: the step ran at the cap with a lower clock, the kernel alone did not | 138 |
| `nsys profile` of a `go test` binary | no kernels in the trace: the test's exit flushes no CUDA activity. `nsys launch`, then `start` and `stop` while the test sleeps | 137 |
| CPU sampling on a rented host | `perf_event_paranoid` is 4 in a vast container: `nsys --sample` and `perf` record nothing. Attribute a GPU idle gap from the trace itself: the CUDA call the host is in during the gap, else the GPU events before and after it and its place in the request (finding 142) |
| The GPU's idle time read as the cost of the calls inside it | removing nearly every `cudaFree` and most `cudaMalloc` took 10 ms of 53 off a prompt's idle time and nothing measurable off 20 prompts' wall. Measure the change, not the gap (finding 142) |
| A gap given to a phase by subtraction | the burst's gap was given to reading the prompts because the last first token was late; with 10-word prompts it was as late. Vary one thing at a time in both servers (prompt length, reply length, number of requests) and see which one the gap follows (finding 143) |
| A comparison with another server read without the host's CPU | the same burst was at 93% of vLLM on two EPYC hosts and 98.5% on a Ryzen 9 9900X3D; half the CPU cost memdoorllm 3.6% and vLLM 0.3%. Record the CPU with every comparison, and pin and load the CPU to see which server follows it (finding 144) |
| `nsys stop` on vLLM | the engine froze after the second capture of one launch (20 requests running, 0 tok/s) and its worker kept the GPU's memory after the server was killed. One capture a launch; kill the pids `ps` shows, by pid (finding 144) |
| A rented host whose CPU another tenant loads | main lost 6% between two runs of the same cell (785–798, then 723–749 tok/s) while the load average went from under 1 to 9–13. Write `/proc/loadavg` beside every cell, alternate the builds, and drop the cells measured under load (finding 147) |
| A memory peak given to the phase with the most work | 20 prompts read before the first step peaked at 31.9 GB; sampled every 50 ms with the time, the peak was at the burst's end, when 20 replies ended on one step. Timestamp the samples against the engine's own lines before naming the phase (finding 147) |
| A first token timed at the client only | the engine drew a burst's first tokens at 0.39 to 2.2 s and the clients saw them all at 2.3 s: the stream held 10 characters back. Log when the server makes a delta (`MEMDOORLLM_BATCH_STATS=1`, "first token") beside when the client reads it (finding 149) |
| CPU sampling refused on a rented host | Go's own profile needs no `perf_event`: `pprof.StartCPUProfile` on a signal, `go tool pprof -top` on the host. Time inside C shows as `runtime.cgocall` under the Go function that called it (finding 149) |
| A prompt's time read as its tokens' | an agent's follow-up of 19 new tokens took 98 ms: 10 ms of forward, the rest a 150 MiB mark copied synchronously once the pinned memory was full. Count the new tokens (`reuse N of M` in `MEMDOORLLM_PREFILL_TRACE=1`) before blaming the forward, and read the trace's phases |
| A mode measured at one prompt length | rows in place beat the default by 12–23% on agents of ~1,000 tokens and at 1,100-token prompts, then failed every reply at 20 prompts of 2,000 tokens and at one of 5,000. Before a mode becomes a default, sweep the prompt length and the count on a fresh server each (4 × 4,000, 8 × 8,000, 4 × 16,000, 20 × 3,000) and count the replies, not only tok/s (finding 155) |
| A patch that no longer applies | main moved under a diff kept on the host: `git apply` failed, the script went on, and two test passes of 35 minutes ran unchanged main and "failed as before". Stop the script when the patch does not apply, and check the binary holds the new test's name (finding 155) |
| A mode measured from one start | rows in place passed every cell after a burst of 20 and crashed on a fresh server at the second group of 8 agents: the burst had stacked 20 rows first, so nothing grew. Run each cell on a fresh server too, and a sequence that mixes them (finding 157) |
| Two runs on one GPU | a command that timed out locally went on in the background and started main's server while the next build was measured: both lines showed the same wrong numbers. Before a run, check no server and no client of an earlier one is alive |
| A script's bare `wait` | it waits for the memory logger too and never returns: the run looked like a hung server. `wait $pid` |
| A cache refused for its shape | a step run as usual padded the keys to a bucket, the pool wanted keys at their length and refused the row without a word: every later step ran as usual. Ask why a step is not replayed (`MEMDOORLLM_GGML_REPLAYLOG=1`) and count plain, recorded and replayed steps (`MEMDOORLLM_BATCH_STATS=1`) before timing kernels |
| A guard of "at least two" | one row was never pooled, so one stream never took the batched path it was measured on. Check the path at 1 as at N |
| A kernel trace's idle time | with `--cuda-graph-trace=node` the gaps between a recorded step's runs are the tracer's: one stream looked 42% busy and its kernels were back to back (median gap 0.1 µs). Read kernels a step and their time; take the step's time from an untraced run |
| Bytes a profile attributes to views | `MEMDOORLLM_GGML_PROF=1` counts a reshape's or a slice's result size, which writes nothing: a prompt "wrote 113 GiB". Count copies in a kernel trace (`cpy_scalar`, `concat`) |
| A faster path that loses at the card's limit | the slow path's large allocation failed, which freed waiting conversations and left room; the fast one never failed that hard and stayed at 4 to 14 MiB free, reclaiming at every allocation (397 times a burst for 33). Count "no room" lines and dropped conversations in both logs before judging the path |
| The benchmark client's sampling | the client's temperature, top-k and the model's `generation_config.json` decide what the host does between steps: 40 rows drawn with no top-k cost 12 ms a step, with a top-k of 64 5 ms, on the same model. Record them with the result, and compare engines with the same settings |
| The CPUs a host shows | `nproc` gave 48 and the cgroup 7.68 (`/sys/fs/cgroup/cpu.max`): work spread over "every core" ran on 8. Record the limit, not the count |
| A run slow in every cell | one run of six was 10–25% slow in every cell, the ones the change cannot reach too (one stream, which never takes the changed path). Other tenants share the host's CPUs: its load was 5.8 with nothing of ours running. Keep a cell the change cannot reach in every sequence as the control, and run a third pair before reading a difference |
| A stall counted against one build | one 0.38 s stall every stream shared, in 5 of 11 runs of the bump and 0 of 11 of main. A log of why the step between a prompt's slices was skipped found the same skip in main with the same arrival seed: the faster build reached a row's room edge while a prompt was read | 166 |
| A host's disk full | 80 GB held two models (57 GB) and a vLLM environment (19 GB); a script written over ssh came out empty, "No space left on device". `df -h /` before a run; build trees and old binaries go first | 168 |
| A greedy reply that parts read as a bug | the fused attention's replies left the old path's 41–256 characters in on all four prompts. Run each path twice first: both gave their own text again, so it was rounding, not a wrong result. Check the op against the old one in a test, not by the text | 169 |
| A host's disk filled again at start | the setup measured a model file already there with `stat -c %s`; huggingface_hub's snapshot files are links into `blobs/`, 76 bytes, so every start downloaded the 27B again beside them and filled 80 GB. `stat -L` reads the blob's size | hyperscalr #52 |
| A default printed on and left off | `resolveFastPaths` printed `MEMDOORLLM_GGML_REL_FA=1` and did not set it: the flag's gain was measured with the env var set, the default never ran. Look for the path's kernel in the default build's trace | 171 |
| A binary named for a commit it was not built from | "main" was built from an older checkout with uncommitted work; a comparison was published under main's name. Build from a clean copy of the commit and check the binary holds the change (`strings bin \| grep FLAG`) | 171 |
| A library fusion that does not fire | ggml b13070 has fused kernels for Inkling 2's depth mix, short conv and loop controller; none ran on memdoorllm's graph, whose nodes are in another order. Look for the fused kernel's name in nsys, not for the op in the library | 173 |
| A GPU reference through cuBLAS | A product in ggml-cuda that goes to cuBLAS rounds to TF32: the old depth mix with 3 queries on a chunk was 2.5e-4 off a float64 mix, the fused kernel 1e-5. Test a new kernel against the sum computed in Go, not against another GPU path | 174 |
| A library found through another library's build path | `libggml.so` carries the RUNPATH of the tree it was built in, and a binary's own RUNPATH does not reach the libraries its libraries load. Removing that tree stops every binary from starting (`libggml-cuda.so.1` not found), mid-measurement. `LD_DEBUG=libs` shows where each library is looked for; keep the build tree, or link to it | 175 |
| A binary whose build tree was deleted | A binary built with `go build -tags ggml` carries the RUNPATH of its tree's `ggml/third_party/.../lib`. Removing the tree to free disk left `bin-nm` and `bin-pn` unable to load `libggml.so.1`: an A/B arm that never started read as a result of "alive no" and no tokens. Keep a binary's tree until its last run, and check `alive` before reading a number | finding 183 |
| A crash in one kernel caused by another | A batched prompt forward crashed in `cudaMemcpy2DAsync` and in `ggml_gallocr_alloc_graph` at random; compute-sanitizer passed a one-round run and flagged an f16 copy only with two changes on together. Bisect by switches, one change each, on the plain run: the cause was the cache writes of each conversation's first chunk in the same graph, found by turning them off (`MEMDOORLLM_INKLING_FIRST_CHUNK=0`) |
| A CPU test's tolerance on CUDA | `TestARelPoolReadsAsEachConversationsOwn` holds the unfused pool path to 4.6e-6 of the CPU; on CUDA its products are TF32 and it is 3.3e-4 off, a failure on main with no change. Run a ggml test on the CPU (`CUDA_VISIBLE_DEVICES=`) for the bits, on CUDA only with a tolerance for TF32 | finding 183 |
| An nsys capture started on a server mid-decode | `nsys start` and `stop` on a session launched with `--cuda-graph-trace=node`, during a steady 40-row decode: the 3 s report is whole, but the server stopped answering once the capture ended. Capture a decode on a server that is stopped after it, and read the steps from the batch stats taken before | 179 |
| A test model's window tied to its weights | Inkling 2's sliding layers take their bias table's extent from the window (`attention.go`); widening the tiny fixture's window to 128 for a test read rows 8 to 127 of an 8-row table and aborted in a gather. `loadTinyWindow` sets the layers' window after load and keeps the extent | Change a fixture's shape after load, field by field, and check what reads it |
