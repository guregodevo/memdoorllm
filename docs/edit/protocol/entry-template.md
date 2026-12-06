# Run record

One entry per run in the model's case file.

```markdown
### [date], [question in one line]

| Field | Value |
|---|---|
| Model, quant | |
| Harness | memdoorllm revision, backend, host, parallel, thinking setting |
| Problems | file, count, seed, cap |
| Arms | checkpoint, control, edit (exact command of the edit) |
| Hypothesis | which failure kind should drop; what would refute it |
| Result | right, at cap, mean tokens per arm; gained / lost, points, p |
| Mechanism seen | yes / no, with the count |
| Verdict | PASS / FAIL / not confirmed, and the decision taken |
| Cost | time, dollars |
| Files | folder with the score files |
```
