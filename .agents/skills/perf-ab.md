---
name: perf-ab
description: How a speedup is proven on a rented GPU host and landed - the ladder from a trace to the full comparison with vLLM, how a lead or gap against another engine is explained for any model (same weights first), the bench scripts in scripts/bench, the verdict before any change, the traps that cost runs, and what a gain's PR carries
user-invocable: true
disable-model-invocation: false
---

# Proving a speedup on a GPU host

A change is tried, measured against the path it replaces, given a verdict with numbers, and only then kept or dropped. A speedup is gated by a test against the old path, not by an accuracy eval. Principles and their evidence: `docs/playbook/02-measuring.md`, `06-kernels.md`. Every measurement: `docs/performance.md`.

## The host

| Item | How |
|---|---|
| One box, reused | Before renting, list the account's instances (`GET /api/v0/instances/?owner=me`) and start a stopped one that fits rather than rent another; between checks stop it, do not destroy it, and keep its checkout, built libraries and checkpoints. A stopped box still bills its disk ($0.06–0.11/h on 80–150 GB) and every download is billed ($12.29/TB): one RTX 5090 box for a day of model checks on 2026-12-16 cost $16.75 running, $3 for two older stopped boxes' disks, about $4–5 of downloads. A second box is for a check that needs another card, and is destroyed when it ends |
| Spending less | The smallest card that fits the step: correctness and debugging on a 24–32 GB card, a large card only for the short same-box comparison. Stop the box when no job runs on it (it bills $0.59/h of its $0.70/h for the GPU alone). Delete the account's other stopped boxes once nobody needs their disk (ask first: another session may). Keep the checkpoints a sweep will run again; delete only the ones done with (a 32B checkpoint is ~$0.21 to download again). Size the disk to the checkpoints at once, not the whole list: 150 GB billed $0.11/h. |
| Access | `ssh -p PORT root@HOST`; filter the vast banner from output |
| Checkout | `/root/fr`: `git fetch -q https://github.com/guregodevo/memdoorllm.git main && git checkout -q -f -B main FETCH_HEAD && git clean -qf scripts ggml inkling2 cmd engine`, then `git apply` the change's diff |
| CUDA library | `bash scripts/fetch-ggml.sh --cuda > build.log`; the flavor is `grep -o "cuda-[0-9]*" build.log \| tail -1`; the library is `ggml/third_party/build-cuda-FLAVOR-b13070/build/bin/libggml-cuda.so.1.2.0` |
| A binary to measure | its own directory: `go build -tags ggml -o DIR/bin ./cmd/memdoorllm`. Replace a file by a new name and `mv -f`, never `cp` over it |
| Which library a server runs | the binary loads `libggml.so.1` through its RUNPATH, `ggml/third_party/ubuntu-x64/lib`, which holds the flavor `fetch-ggml.sh` built last; ggml-cuda comes from there. A `libggml-cuda.so` beside the binary is not loaded (ggml's backend loader finds no `ggml_backend_init` in it). Two libraries in one A/B: each arm's env sets `LD_LIBRARY_PATH=ggml/third_party/build-cuda-FLAVOR-b13070/build/bin`. Check with `grep libggml-cuda /proc/PID/maps`. An env switch inside one library needs none of this |
| Disk | a CUDA flavor is ~1 GB: delete flavors no longer used before a build; traces are ~5 MB each |
| One job at a time | one measurement or one build on the GPU at a time; no build during a measurement |
| Long jobs | over 10 minutes: `nohup bash -c "...; echo DONE" > OUT 2>&1 < /dev/null &` on the host, then wait for `DONE`. A job tied to an ssh session dies with it |
| Kill | by pid (`ps -eo pid,comm`), never `pkill -f` |

## The ladder: cheapest discriminating test first

Scripts are in `scripts/bench/`; copy the directory to the host. They take a binary's path and an environment string, so one build measures off and on.

| Step | Script | Gives | Stop here when |
|---|---|---|---|
| 1. GPU test | `go test -tags ggml ./ggml -run NAME` with `MEMDOORLLM_GGML_DEVICE=gpu` | the new path against the old (and against an f64 sum where the old path rounds) | it parts by more than the old path's own error |
| 2. Replies | `replies.sh BIN...` (`REPLIES_ENV=...` for the switch) | greedy md5s of 4 prompts | a change meant to keep the bits does not; a change that reorders sums: read the replies, they must be sound |
| 3. Trace | `trace.sh BIN 12 TAG "ENV"`, then `excl.py ns-OLD.sqlite ns-TAG.sqlite` | the step's span and each kernel's exclusive time a step | the replaced kernels are not gone, or the new ones cost more |
| 4. Quick A/B | `short.sh BIN "X=0" "4 8 12"` and `"X=1"`, alternated off, on, off, on | tok/s, 6 runs a cell | no cell gains beyond its spread |
| 5. Cells | `cells.sh BIN "X=0"` then `"X=1"` (nohup) | 4 streams, burst of 8, 12 short, 40 short, burst of 40 | a cell loses more than 1–2% (try the knob that cell depends on: `burst40.sh` for splits at 40 rows) |
| 6. vLLM | `vs-vllm.sh BIN` (nohup, ~1 h) after the merge | 8 cells against vLLM, two rounds | — |

## Explaining a cell against another engine

These principles hold for any model and any engine compared (vLLM, llama.cpp, SGLang). Before saying why a cell leads or trails, check them in this order. Each check can end the question. The examples are Inkling 2 Mini against vLLM.

| Principle | How to check | Example |
|---|---|---|
| 1. Same weights before same engine. Compare every tensor family's dtype and bits in both checkpoints. A decode step at few rows is bound by the bytes it reads, so a lower-bit checkpoint wins those cells on its own. State the difference with any lead or gap | `stdt.py MODEL_DIR` reads any safetensors checkpoint's headers (edit its layer filter for another model's names) | memdoorllm's 4-bit checkpoint keeps the attention projections 4-bit, vLLM's official one BF16: most of the lead at 1 and 4 streams (finding 368) |
| 2. Find which side decides the step. Trace a steady decode on both servers. Idle near zero on both: the GPU work decides it, so compare kernel families (dense products, experts, attention, norms, launches). Large idle: the host decides it | `trace.sh BIN N TAG ""`, `vltrace.sh N TAG` (`VL_MODEL`, `VL_ARGS` for another model), then `stepcmp.py SQLITE MARKER`. A marker is any kernel run once a step: `memdoorllm_sample_rows`, vLLM's `_prepare_pos_seq_lens_kernel`. Without one it lists candidates | one stream: 4.75 against 5.72 ms a step, both 0.1 ms idle; dense 1.0 against 3.06 ms at 4 streams (finding 368) |
| 3. A kernel gap between two traces is not a kernel gap until both kernels are timed on the same inputs (shapes, routing, rows). A trace mixes the kernel with what it was fed | each engine's kernel alone at the model's shapes. For a MoE: `vl-experts.py T K [N [HOT]]` and `eb-nsys.sh T K` (Inkling's shapes: set E, N, K, top-k for another model); `xg/xg.cu` for a kernel of our own | the experts' 6.8% at 40 rows was 0% on the same routing, and a new kernel had nothing to win (finding 366) |
| 4. Price a schedule change from the part it can remove, not from the whole step. Work two paths already share is not saved by merging them | `agprice.py SQLITE` (stretches between decode runs and GPU busy in them), `readk.py SQLITE` (the reads' kernels) | decode rows mixed into a prompt read that already touches every expert save only the step's non-expert work: priced 3.4%, measured −3 to −6% (finding 367) |

## Reading the numbers

| Rule | Why |
|---|---|
| Exclusive time, never summed durations | with programmatic dependent launch a kernel's recorded time includes its wait on the one before (finding 344) |
| Compare a trace with a trace of the same build and switch | a cell's tok/s moves 1–2% between rounds on the same binary; one round is not a verdict |
| A low round is not a regression until it repeats | 8 agents read 549 then 595 tok/s on one binary; the first burst of 40 on a fresh server reads ~4% low in every setting (finding 348). Alternate off and on twice before calling a loss |
| Price before building | a kernel's share of the step bounds the gain: 0.8 ms of a 12.8 ms step is at most 6% |
| Count launches | a kernel of ~1 µs is its launch; a chain of them costs its count, not its arithmetic (6.22) |

## Verdict, then change

Write one line with numbers before keeping or dropping anything: "f32-vec: 4 streams −3.7%, 8 −3.2%, 12 +0.7%: dropped". A gain, even 0.5%, goes to main on by default with an env var to turn it off. A loss of 1–2% on one cell is acceptable for a gain overall. A dropped trial still gets a finding: what was tried and what it measured.

## Traps met

| Trap | What happened |
|---|---|
| A script that prefixes the binary's path | `cells.sh /root/b-x` ran `/root//root/b-x`: 80 minutes measured nothing. The scripts here take a path; check the first line of output before waiting |
| A kernel of ours under nsys's per-node graph trace | "unspecified launch failure" under `--cuda-graph-trace=node` only (cell-attn's first rewrite, depth-mix-split); the same build ran clean with graphs on, with `CUDA_LAUNCH_BLOCKING=1`, and under nsys with `GGML_CUDA_DISABLE_GRAPHS=1`. Trace such a build with graphs off and run `cells.sh` with graphs on; find the cause before landing. A patch applied by hand onto an already built source misses zz-pdl.py (it skips a file that has its mark): the new kernel has no PDL sync and is launched with `<<<>>>`, which fails this way and breaks the PDL chain (conv-taps, finding 361). Apply zz-pdl's conversion to that kernel too |
| `compute-sanitizer --kernel-name regex:X` | refused: the key is `kns=X`. Its error went to the log and the server never started |
| A test binary under `nsys profile` | no kernels: a Go test exits before CUPTI flushes. Capture a window while it runs (`--delay=3 --duration=4` with enough rounds, as `eb-nsys.sh` does), use `nsys launch` and `start`/`stop`, or time inside the test |
| A Go GPU test that times nothing | `Eval` does not hold its arguments: hold the results (`runtime.KeepAlive`) and read one back |
| A test whose fused path never ran | count the fused path in the test (an atomic counter) and assert it moved |
| ncu | not allowed on vast (`ERR_NVGPUCTRPERM`): time variants of the kernel instead |

## Landing a gain

| Item | Where |
|---|---|
| Default | `defaults.go` `fastPath{"MEMDOORLLM_...", "1", predicate}`, the name in the env list, `defaults_test.go`'s expected maps |
| Finding | a row in `docs/performance.md`: what changed, every version tried with its numbers, the host and main's hash |
| Principle | a row in `docs/playbook/0N-*.md` citing the finding |
| Flag | a row in `docs/flags.md`: what turning it off does, the gain, whether it changes output, the default |
| PR | `.github/PULL_REQUEST_TEMPLATE.md` as tables: what was replaced and its time, the versions, the test results that ran (CI builds the CPU library only; the release workflow builds CUDA with the patches), the A/B and cells tables |
| After merge | rebuild main into the comparison's binary directory, `vs-vllm.sh`, then the README rows and a new table in `docs/benchmarks.md` |
