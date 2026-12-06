# Qwen3.8-27B-4bit

| Item | Value |
|---|---|
| Model | mlx-community/Qwen3.8-27B-4bit, revision b935172e4bb5 |
| Harness | memdoorllm at 13dcaad (#114, think block opened), ggml CUDA, RTX 5090 (32 GB) |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, effort high; problem i asked with seed+i |
| Problems | `~/memdoor-coder/edit-27b`: gen2.py (chained bakery shops), gen3.py (subset sum, counting, knapsack; answers by brute force) |
| Run folder | `~/memdoor-coder/edit-27b/out` |

## Log

### 2026-12-01, which problems make the 27B run out? (pilot, unedited model, 16,384 cap)

| Family | Problems | Right | At cap | Tokens | Failure kind |
|---|---|---|---|---|---|
| Bakery chain, 1 shop | 24 | 24 | 0 | median 905, max 1,174 | none |
| Bakery chain, 3 shops | 24 | 23 | 0 | median 2,171 | finished wrong (the one read took "keeps the tax as income" as tax only: wording) |
| Bakery chain, 6 shops | 24 | 20 | 0 | median 3,836, max 4,969 | finished wrong, 4 (not read) |
| Counting under three conditions | 16 | 16 | 0 | mean 3,488 | none |
| Subset sum, 12 numbers | 16 | 11 | 5 | mean 11,823 | ran out; all 11 finished replies right |
| Knapsack, 10 items | 6 of 16 (stopped) | 3 | 3 | 5,728 to 16,384 | ran out |

| Field | Value |
|---|---|
| Verdict | subset sum and knapsack are the families where the 27B runs out at 16,384; arithmetic chains and counting are not |
| Subset sum, right by budget | 6% at 2,048, 19% at 4,096 and 8,192, 44% at 12,288, 69% at 16,384 |
| Device memory | 8 replies at a time ran out on 32 GB; 4 at a time still failed about every 6 to 18 minutes on long replies (memdoorllm #98); results kept in OUT.partial |
| Throughput | about 137 tok/s at 4 at a time on subset sum, restarts included |
| Cost | about $0.60; one host never came online (27 min, destroyed) |
| Next | an edit test on subset sum needs a host with more memory or a fix of #98; not started |

### 2026-12-01, dt_bias +0.5 on subset sum, 100 dev problems an arm (notes taken during the run, result below)

| Item | Value |
|---|---|
| Host | A100 PCIE 80 GB, $0.88/h, memdoorllm at 13dcaad, think block opened |
| Fixed before any score | edit: dt_bias +0.5 on every linear-attention dt_bias (48 on the 27B); problems: first 100 of `search-S-dev.jsonl`; seed 7000; cap 16,384; judge: `memdoorllm eval compare` (paired one-sided sign test) |
| Secondary reading | replies at the cap in each arm |
| What n=100 can show | a gain of about 10 points or more; the paper's +6.6 cannot be confirmed at this size |

Notes during the run. Each is a fact from the data; a reading is marked as a reading.

| Time (UTC) | Fact | Reading |
|---|---|---|
| 17:34 | 12 replies at a time: about 16 tok/s a reply, about 190 tok/s in all, 33 of 80 GB | |
| 17:49 | 20 at a time: about 12 tok/s a reply, about 240 tok/s in all, 43 GB | more replies at a time gains 25%, not 67% |
| 17:57 | device memory failure at 20 at a time, 58 of 80 GB used ("no room on the device for a batch of 2918 results, 769 of them held, 22,386.8 MiB without reuse"); the 20 replies in flight lost, 11 finished ones kept | the limit is not the card's 80 GB alone; a retry at 20 would fail each time replies get long, so only short replies would finish (a biased sample). Restarted at 14 |
| 18:09 | checkpoint arm: 17 finished, 17 right, 0 at cap; finished replies 2,242 to 13,557 tokens | not an accuracy: replies still being written are the long ones (partial tallies lean short) |
| 18:09 | 10 of the finished problems were also in the pilot (same problem, same seed, other host). Tokens pilot → now: 3,044 → 2,242; 13,455 → 9,253; 16,384 (cap, wrong) → 7,279 (right); 8,853 → 13,557; 16,384 (cap, wrong) → 10,957 (right); 3,367 → 8,765; 15,011 → 5,499; 1,525 → 7,724; 15,124 → 8,634; 12,230 → 6,437 | the length of a reply is not a property of the problem and seed on CUDA: two unedited runs give very different lengths, and 2 of the pilot's 5 run-outs finished right here. So unedited runs flip answers by themselves; the edit's gained/lost counts must be read against that, and only the paired test at the end counts |
| 18:28 | checkpoint arm: 29 finished, 23 right, 6 at cap; every finished reply right (23 of 23), every wrong one ran out; mean 10,593 tokens | same failure kind as the pilot; still partial (71 to come) |
| 19:51 | checkpoint arm complete: 65 of 100 right, 35 at cap, 0 finished wrong, mean 11,963 tokens; right by budget: 0 at 2,048, 5 at 4,096, 23 at 8,192, 46 at 12,288, 65 at 16,384 | on this family the 27B's only failure is running out; the testbed has room (35 run-outs) for an edit that shortens thinking |
| 19:51 | pilot vs this arm on the 16 shared problems (same seeds, unedited both): 11 and 12 right; 3 right only now, 2 right only in the pilot | 5 of 16 answers flip between two unedited runs: the noise level is high, first count only (n=16) |
| 19:51 | `weights shift` reported 48 weights shifted; the edit arm started on the same server as the last 89 checkpoint replies | |
| 20:41 | edit arm: 37 finished, 22 right, 13 at cap, 2 finished wrong, mean 11,710 tokens | partial; the checkpoint arm had 0 finished wrong in 100, so 2 already is a new failure kind to read at the end (were they right in the checkpoint, and what went wrong) |

Result.

| Measure | Checkpoint | dt_bias +0.5 (48 weights) |
|---|---|---|
| Right | 65 of 100 | 60 of 100 |
| At cap | 35 | 38 |
| Stopped before the cap with no answer | 0 | 2 |
| Mean tokens | 11,963 | 11,699 |
| Finished replies, median tokens | 9,306 (65) | 8,750 (62) |
| Right by budget: 2,048 / 4,096 / 8,192 / 12,288 / 16,384 | 0 / 5 / 23 / 46 / 65 | 2 / 9 / 30 / 48 / 60 |

| Field | Value |
|---|---|
| Verdict | FAIL: 21 gained, 26 lost, −5 pts, one-sided p 0.81 (two-sided 0.56); held-out not run |
| What it does not show | that the edit hurts, or that the paper's +6.6 pts is wrong: the 95% interval on the difference is −18 to +8 pts (calc) |
| Run-outs | not reduced: 35 → 38 |
| Same problems run out in both arms? | no more than chance: 14 at cap in both, 13.3 expected if the two arms were unrelated (calc) |
| Reply length, checkpoint against edit, same problem and seed | correlation 0.04; of 41 problems finished in both arms the edit is shorter in 20, median difference +31 tokens |
| Answers flipped by the edit | 47 of 100; two unrelated runs at 65% and 60% would flip 47 (calc). Two unedited runs (pilot against this checkpoint, 16 problems): 5 of 16 (n small) |
| Reading (inferred) | on this family, at 14 at a time on CUDA, whether a reply finishes is not tied to the problem and seed. Each reply is a fresh draw at about 60 to 65%. Pairing adds no power here, unlike the 4B on bakery problems (21 of 280 flipped unedited) |
| The 2 replies that stopped with no answer | problem 0: 16,270 tokens, ends inside an enumeration of 6-element subsets; problem 17: 13,914 tokens, the same six candidate lines repeated to the end (a loop). Both were right in the checkpoint (2,242 and 5,405 tokens). Why they stopped before the cap is not established |
| Small early gain | the edit has more right at 4,096 and 8,192 (9 and 30 against 5 and 23) and fewer in the last interval (12 against 19); not tested, could be chance at this size |
| Server starts | checkpoint: 11 replies from a start at 20 at a time, 89 from the start at 14; edit: all 100 on that second start |
| Size needed to settle +6.6 pts | about 670 problems an arm for 80% power when the arms are unrelated (calc): about 16M tokens, about 22 h at 200 tok/s, about $19 on this host |
| Cost | about $4.00 (4 h 35 at $0.88/h); host destroyed |
| Files | `~/memdoor-coder/edit-27b/out27` (o-base.json, o-edit.json, o-compare.txt, curves, go27.log, memdoorllm.log) |
