# 07 Correctness

A faster path is worth nothing if it changes the answers unnoticed. Every change states whether it keeps the bits, and is tested at the level that matches.

## Principles

| # | Principle | Evidence |
|---|---|---|
| 7.1 | One conversation alone stays bit-identical through a change to a model's forward, proven by the family's reference tests. | `AGENTS.md` rule 1 |
| 7.2 | A path that keeps each value's arithmetic order is tested for the same bits (tolerance 0). | `TestTheTiledGatedDeltaNetGivesWhatTheKernelGave`, layouts 1–5 |
| 7.3 | A path that changes the order is tested twice: the op against the old op within a tolerance, and the model's next-token distributions (mean KL, top token) over prefills and steps fed the same tokens. | layout 6: `TestAPromptReadWithTheTiledGatedDeltaNetGivesTheKernelsNextTokens` |
| 7.4 | Test inputs have the model's ranges. Random keys made the delta net's state grow to 1e18 over 70 tokens; a tolerance relative to the largest value then passed anything. Use unit q and k, as the model's. | r26b test log; finding 54 |
| 7.5 | A greedy reply can part on a near tie. When a numeric change breaks a greedy test, force the new tokens with the change off before blaming it. | `AGENTS.md` rule 16 |
| 7.6 | A change that alters bits ships opt-in, with a quality figure, until measured. | `AGENTS.md` rule 9; #104 |
| 7.7 | A reclaimed failure must leave the server serving: the engine recovers the panic, and the process stays up. | finding 49 |
| 7.8 | An op within rounding of the old one can still move a deep model's logits: the delta net's layout 6 is within 3.6e-7 of ggml's kernel, yet the 27B's next-token KL is 0.003–0.03 nats. Measure the model's noise floor (two other orders against each other) before reading a KL as a bug or as harmless. | finding 54 |
| 7.9 | A default is resolved from the host (backend, patches present, free memory against streams) and proven twice: a run with no flags set matches the run with them set, and the backends nothing was measured on are unchanged. | `docs/flags.md` |
| 7.10 | A running request's state is never dropped where its caller cannot see it. vLLM preempts a request and computes it again; dropping a row's caches under a reply that goes on decodes the reply without its prompt. Its output is wrong, and the batch, out of step with it, is rebuilt at every step. A drop is allowed where the reply has ended | finding 188 |
| 7.11 | Before a difference in tokens is called a fault of the state, compare the state: each layer's keys, values and carried tensors against a fresh read's, layer by layer. Equal state and a token-wise output that differs is rounding passing a discrete choice (an expert's score, a top-k), not a cache. A test that compares tokens across two orders of the same sums holds only where no choice is that close; pick such inputs and say so in the test. | finding 234: three visits' caches equal to the bit, the fourth's expert output 0.03 off |
| 7.12 | A fusion that depends on where the allocator put a result makes the arithmetic depend on the graph's other nodes. An unrelated change then moves a layer's rounding, and a comparison of replies blames the change. When two kernels are equal to the bit, each alone leaves the replies identical and both together do not, diff one step's kernels by name and shape: the count that moved names the fusion. Make that fusion run the same arithmetic wherever its result lies, then compare. | finding 237: 41 → 40 fused sums a step; 6 of 6 after |
| 7.13 | Before a difference in replies is charged to an engine, run the same weights in both. Two quantizations of one model are two models: compare the bits of every tensor family first. | finding 467: 5 of 8 long replies loop on memdoorllm, 0 of 16 on vLLM with its own 4-bit file, 3 of 4 on vLLM with ours; `.agents/skills/weights-or-engine.md` |
| 7.14 | A checkpoint is judged on replies as long as the ones it will serve. A fault that builds up over tokens does not show in a perplexity or in a short reply. | finding 467: the loops begin 66,000 to 150,000 characters in |
| 7.15 | Every piece of work queued on the device is recorded as in flight where it is queued, a copy as much as a graph. One that is not is read too early, and only sometimes: test the record, not the values, which come out right whenever the device was quick. | finding 468; `TestAResultPinnedAfterAReadKeepsItsValues` |
| 7.16 | What can be refused from the small files is refused before the device is opened and before the weights are fetched: the tokenizer, the chat template, the layout. | finding 469: a missing tokenizer was reported after the weights were loaded and measured; now in 0.2 s, and by `pull` before the first shard. `TestTextOpensFromThePublishedFiles` |
