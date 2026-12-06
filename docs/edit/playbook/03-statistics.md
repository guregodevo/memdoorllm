# 03 Statistics

## Protocol

| Rule | Reason from a run |
|---|---|
| Fix the edit before any problem is scored | otherwise the dev set tunes it |
| Judge on dev with the paired one-sided exact sign test (`memdoorllm eval compare`) | counts problems gained against lost; ignores ties |
| Run held-out only on a dev PASS, and let it decide | dt_bias +0.5 at 16,384 passed dev (p 0.036) and failed held-out (p 0.24) |
| Problem i is asked with seed+i in every arm | makes the arms paired |
| Pair arms only from one server start | the checkpoint scored 9 and 11 of 24 on two starts |
| Do not pool dev and held-out after the fact | pooled, the same edit reads p 0.035; that is not the protocol |

## Sample size

| Fact | Number |
|---|---|
| +4 pts at p < 0.05 | about 560 problems an arm |
| The same at 80% power | about 1,300 an arm (calc) |
| What small samples said about one edit | −16.7 pts at 24, 0 at 144, within ±1.5 after 300, +1.4 at 560 |
| Two unedited runs on a CUDA host | differ on 21 of 280 answers (10 one way, 11 the other) |
| When the arms are unrelated (27B, subset sum) | 47 of 100 answers flip between checkpoint and edit; +6.6 pts at 80% power needs about 670 an arm (calc) |

## Is the edit a reseed?

Count how many answers the edit flips and compare with a new seed.

| Arm against the checkpoint | Answers flipped |
|---|---|
| dt_bias +0.5, 2,048 cap | 220 of 560 (39%), 114 gained and 106 lost |
| A new seed | 8 of 24 (33%) (n small) |
| Control, repetition penalty 1.1 | 18 of 560 |

An edit that flips as many answers as a reseed, evenly both ways, has changed the sampling path and nothing else.

## Check that pairing holds before sizing a run

| Check | 4B, bakery problems | 27B, subset sum |
|---|---|---|
| Answers that flip between two unedited runs | 21 of 280 (7.5%) | 5 of 16 (n small) |
| Reply length, arm against arm, same problem and seed | | correlation 0.04 |
| Problems at cap in both arms | | 14, against 13.3 expected by chance |
| Pairing | holds | adds nothing: size the run as two independent samples |

Run the checkpoint twice on a few dozen problems first. If right/wrong does not repeat, the paired test has no more power than an unpaired one and the run must be several times larger.

## Controls

| Rule | Detail |
|---|---|
| A control must change answers | penalty 1.1 changed 18 of 560, so it was the checkpoint again; pick a stronger one |
| Requiring a PASS against every control | an intersection-union test, no correction needed |

## Reading a run

| Rule | Detail |
|---|---|
| Interpret at the end | a mid-run tally over-represents short replies |
| Report gained, lost, the difference in points and p | not the two percentages alone |
| A FAIL at a small n is not a refutation | 27B, 100 an arm: −5 pts, interval −18 to +8; report the interval with the verdict |
| Check the mechanism repeats | on dev the edit finished more slow replies (126 against 101); on held-out it did not (105 against 102) |
