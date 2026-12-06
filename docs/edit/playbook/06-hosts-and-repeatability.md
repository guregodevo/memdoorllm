# 06 Hosts and repeatability

## Mac (MLX) against a CUDA host (ggml)

| Property | Mac | CUDA host |
|---|---|---|
| Same seeds, batched | 23 of 24 replies identical at 4 in flight; 6 of 8 long thinking replies identical | 0 of 8 identical at 8 in parallel |
| Same seeds, one at a time | | 8 of 8 identical across fresh servers |
| Right/wrong between two unedited runs | | differs on 21 of 280 |
| Pairing for the sign test | holds | still holds: right/wrong mostly repeats |

## Revert on CUDA does not restore replies (memdoorllm #110, open)

| Comparison (8 problems, one at a time) | Identical replies |
|---|---|
| Fresh server against fresh server | 8 of 8 |
| Fresh against shifted | 0 of 8 |
| Fresh against reverted | 0 of 8 |
| Weights read back after revert | equal to the checkpoint |

Cause not established. Rule: restart the server after a revert on a CUDA host; run the checkpoint arm before the edit arm.

## Renting

| Rule | Reason |
|---|---|
| On-demand only | a bid host was preempted mid-run |
| Check the credit against every running host on the account before a long run | at $0 every host stops, and a stopped host's GPU can be rented away |
| Destroy the host when the run ends | |
| Verify the GPU is in use after start | `nvidia-smi` memory; a wrong libcuda put memdoorllm on the CPU once |
| A model download can come up short | on 2026-12-01 two installs stopped at 2.4 of 3.0 GB; fetch in ranges, retry each range, check the size |
| `memdoorllm eval` keeps results in OUT.partial | the same command asks only what is missing |

## Replies at a time on a CUDA host (27B, replies of about 12,000 tokens)

| Card | At a time | Result |
|---|---|---|
| RTX 5090, 32 GB | 8 | device memory failure |
| RTX 5090, 32 GB | 4 | fails now and then; about 137 tok/s |
| A100, 80 GB | 20 | about 240 tok/s, then failed after 23 min at 58 GB used |
| A100, 80 GB | 12 | about 190 tok/s (11 min only) |
| A100, 80 GB | 14 | 3 h 50, no failure, up to 44 GB; about 0.8 problems a minute |

A script that retries at the failing setting loses every long reply each time, so only short replies finish and the sample is biased. Lower the count instead (memdoorllm #98).

## Shell traps met

| Trap | Fix |
|---|---|
| `pkill -f name` over ssh matches the ssh command itself | kill by PID, or keep the pattern out of your own command line |
| zsh does not split a variable into arguments | run under `bash -c` |
| `scp host:/dir/{a,b}` copied nothing | fetch files one by one |
| A background shell is cut at 10 minutes | detach with `setsid -f` or `nohup`, watch by log |
