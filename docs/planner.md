# The planner: explain, analyze, and an SLA

How a model is served on a card is a plan: its streams, its token budget, its cache and row settings, its kernels. `memdoorllm explain` prints the plan before anything loads; `memdoorllm analyze` keeps what was measured of a checkpoint on a card; the plan is counted from those statistics where they exist, and from the constants of `defaults.go` where they do not. Issue #500.

| SQL | memdoorllm |
|---|---|
| Schema | the model's description (`blocks.Model`, inferred from the checkpoint) |
| `ANALYZE`, the statistics | `llm.Analyze`: loads run in the process on this machine's GPUs, called by the planner (`memdoorllm explain`) and a server opening (`llm.OpenPlanned`) when they find no statistics, or by `memdoorllm analyze run`; kept beside the JIT's plans (`planstats-*.json`). The parameters' cells are still measured by `scripts/bench/analyze.sh params` |
| The query's `WHERE` | an SLA: `--load burst --max-first-token 2 --max-gap 0.3 --min-stream-tok-s 20 --max-kl 0.01`, and the limits `--fits`, `--recorded` |
| The planner | `llm.planFor`: the memory model, each parameter's value, the streams |
| A full scan and an index scan | a decode step computed as it comes and one recorded and replayed: the same tokens, 4.8 against 124.3 tok/s (Qwen4-35B, 2 streams, #498) |
| `EXPLAIN` | `memdoorllm explain MODEL` |
| `EXPLAIN ANALYZE` | `scripts/bench/planloop.sh`: the run's step counters and tok/s against the plan |

## What the statistics replace

| Constant (`defaults.go`) | Measured on | What replaces it |
|---|---|---|
| `workingBytes`, 4 GB beside the weights | the 27B at 8 agents (r90) | the memory model's working memory |
| `streamBytes`, a stream's share by architecture | the 27B, Inkling 2 Mini, Qwen4-35B, each on an RTX 5090 | the model's states and caches a stream |
| `heldState` (3.5 states), `hyperStateCopies` (2.5) | Granite 4.0-H Small; Qwen4-35B on an RTX 3090 | its states a stream |
| the token budget's three caches a token | the 27B | its caches a token a stream |

The memory model is `peak = base + working + streams × (states × state bytes + caches × cache bytes a token × tokens)`, fitted by least squares to the device's memory at the peak of loads of several streams and lengths. One model gives the streams and the token budget, which the constants count two ways (a plain model's default 40 streams pass its own budget of 31). A fit needs one load more than its unknowns, loads of more than one shape, and none out of memory; with no fit the constants stand, and `explain` says why. A server does the same: ANALYZE's loads that give no model (a small model's peaks need not grow with its loads: finding 479) leave it on the constants, with the reason in its log, and it does not analyze again at the next start. A server that finds a fit for its checkpoint and its card uses it (`resolveMeasured`); `MEMDOORLLM_PLAN_STATS=0` keeps the constants, and `MEMDOORLLM_PARALLEL` and `MEMDOORLLM_TOKEN_BUDGET` still decide their own.

## Parameters

`planParams` (`planstats.go`) are the settings whose value one model's measurement gave every model of an architecture: the keys' cache format, the prompt slice, the prompts begun a round, the few-row matmul's rows, the candidates a row, the kernels' fusion and tuning, rows in place, the row groups. Each has the values to measure.

| The query | How a value is chosen |
|---|---|
| No SLA | `AGENTS.md` rule 9 as a function: a value replaces main's when no load measured for both is worse past 2% (tok/s, first token, longest gap, plain steps, out of memory), one is better, and it gives the same bits or its KL was measured |
| An SLA | of the values whose cell of the SLA's load held it, the fastest; the streams are those of the cells that held it, no more |

A plan is refused, with why, when no measured cell holds the SLA, and when none was measured: a constant promises no first token. Each value was measured with the others at main's, so two values chosen together are not themselves a measurement.

`memdoorllm explain MODEL --env` prints what the plan sets that main does not, for a shell to export. A server applies the memory model by itself; the parameters' values are applied by exporting them, since several are read before the model's directory is known.

## Not there yet

| Missing | Why it matters |
|---|---|
| A GGUF measured by `llm.Analyze` | a server opens one (2026-12-31), so its loads can run on a card; none has. Until then `explain model.gguf` plans from the description (DeepSeek V4.1: its step and its prompt's chunk, `docs/deepseek-v41-flash.md`), the share and the fast paths another model's |
| A server reading the prompt's chunk a plan gives for compressed rows | it is printed; the engine asks the device for the scores' room (`Model.PromptBytes`) and waits |
| The parameters measured by `llm.Analyze` | they are still measured by a script against a server |
| A server applying the parameters it chose | today they are exported by hand from `explain --env` |
| Whether each parameter's values give the same bits | `docs/flags.md` says it in prose for about half of them |
| The remaining sizes of `docs/flags.md` as parameters | each is a row to add with the measurement that showed it matters |
