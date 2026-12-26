# 09 Serving with gpudoor

A person who rents a card never logs in to it. gpudoor rents it, installs memdoorllm, downloads the model, starts the server, and sends the requests to it: memdoor → gpudoor → memdoorllm. Work done by hand on a host finds causes. It does not show that this path works.

## Principles

| # | Principle | Evidence |
|---|---|---|
| 9.1 | A change is done when gpudoor alone gives it: a host it set up, the versions it resolved, requests through its pool. A server started by hand skips the steps that fail. | an A40 on 2026-12-25: a hand-started server took over 15 minutes to its first answer and was waited for; gpudoor's setup would have failed at 10 (gpudoor #102) |
| 9.2 | A checkpoint is supported when memdoorllm loads it as published. gpudoor downloads a model by its name and revision and changes nothing in it. A copy rearranged by hand is for a test. | the setup recipe; `../../.agents/skills/weights-or-engine.md`. Finding 469: a copy rearranged by hand answered for an hour with another checkpoint's tokenizer and template; the published file had neither, and did not start |
| 9.3 | A wait for a server is bound by its process, not by a clock. It ends when the server answers or has ended for good. A fixed limit turns a slow start into a failure, or, in a test, into a pass that tested nothing. | gpudoor #102; the crash test of 2026-12-25 waited 15 minutes, then would have gone on without a server |
| 9.4 | The first start with a model on a card is a cost a person sees: memdoorllm measures the model there before it answers. Report it with the speed, on a card that has no statistics yet. | over 18 minutes for Qwen4-35B-A3B-4bit-text on an A40. Later starts read what was kept (`../planner.md`) |
| 9.5 | What a first start measured belongs to the card and the model, not to the host: keep it, and give it to the next host of that card. Its files name what they were measured for, so one that does not apply is not read. | the A40 above, its server started again from 164 KB of JSON files: 62 s against more than 18 minutes. gpudoor #103 carries them |
| 9.6 | Drive gpudoor itself on a real host before its change is called done. | #103's unit tests passed while it kept no file and said nothing, then sent an archive the host's `tar` refused. Both showed on the first real host |
| 9.7 | A crash that gpudoor restarts is still a fault. The replies in flight are lost, and the model loads again. | Qwen4-35B-A3B-4bit on an RTX 3090: 63 s to start again |
| 9.8 | Prove which server answered, on one request, before a run. | a run meant for memdoorllm sent 94 of 100 problems to another provider's key |
| 9.9 | A long run does not depend on one tunnel. Run the client on the host, or read the results as they are written. | a tunnel that ended 15 times in 36 minutes: 98 of 100 problems failed with 502 |
| 9.10 | Where gpudoor has a command for a step, use it: a login is `gpudoor ssh ID`, not an address copied into `ssh`. Where it has none, the step by hand is written down as a gap in gpudoor. | a run of 100 problems on an RTX 5090, 2026-12-26: its speed, pauses and cost were first read by scripts over plain `ssh`, and `gpudoor stats` came of it (gpudoor #107). Two steps are still by hand there: the tunnel that lets a client on the host reach a pool elsewhere, and the record of the replies |

## A change, from branch to proof

| Step | Command | Notes |
|---|---|---|
| The ceiling | `gpudoor speed MODEL --batch N --context C --gpu "CARD"` | before renting (01) |
| A host with the branch | `gpudoor up --gpu "CARD" --with memdoorllm --model M --memdoorllm-ref COMMIT --slots S` | pin the commit, not the branch (finding 56). Returns once the server answers on the GPU |
| The branch on a host already rented | `gpudoor deploy ID --with memdoorllm --memdoorllm-ref COMMIT --model M --slots S` | only what changed is installed |
| Speed | `gpudoor bench ID --cells SPEC --seed N` | tok/s with its counter-metrics |
| How a run goes | `gpudoor stats ID` | speed, first token, longest gap, pauses and $/M, now and since the server started. It sends the model nothing |
| The same replies | `gpudoor bench ID --greedy` | length and md5 of four replies, to compare two builds |
| Long replies | `scripts/ref/long_replies.py`, then `loop_ratio.py` | through the pool's address |
| The pool | `gpudoor pool serve`, then `gpudoor pool add --slots S ID` | `http://127.0.0.1:18900/v1`, the address memdoor is given |
| Log and setup | `gpudoor ssh ID 'tail /root/memdoorllm-8093.log'`, `/root/gpudoor-setup.log` | the versions installed: `/root/gpudoor-manifest` |
| A script on the host | `gpudoor ssh ID 'bash -s' < script.sh` | nothing to quote, and no address to keep: gpudoor looks the host up by its id |
| The end | `gpudoor stop ID --keep` or `gpudoor stop ID` | the second destroys the host and its disk |

`--slots` starts a guard: the host destroys itself after 30 minutes with no model call. A host to keep needs `--guard 0`, at each `up` and each `deploy`.

## What by hand is for

| By hand on the host | Then, through gpudoor |
|---|---|
| Unit tests on the GPU, traces, a build compared with another | `bench` on the merged commit |
| A checkpoint rearranged to test an idea | the published file, loaded as it is |
| A crash reproduced | the same requests through the pool, after the fix |
