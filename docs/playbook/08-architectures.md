# 08 Architectures

What each kind of layer costs, what it needs to batch, and the checklist for a new model.

## Layer kinds

| Kind | State a conversation | Batched decode | Prefill | Measured on |
|---|---|---|---|---|
| Full attention (GQA) | 2 · kv heads · head dim · bytes a token | pool of B rows, a mask a row; read each key once for the heads that share it (4.4) | flash attention for long chunks (5.6) | 27B: 16 layers, 4 kv heads × 256, 64 KiB a token |
| Sliding attention | up to the window | a ring of the window's slots (finding 16) | | Inkling: 20 layers, window 1,024 |
| Gated delta net (linear attention) | heads × Dv × Dk f32, fixed; conv tail | states stacked [B, ...], written in place (4.5) | token-serial scan: keep per-token work small, or chunk (5.5, 6.3) | 27B: 48 layers, 48 heads × 128 × 128, 149.6 MiB |
| Recurrent prefix cache (a mark) | one more full state a mark | | | 27B: +149.6 MiB (finding 46); Inkling: windows 160 MiB (finding 30) |
| Mixture of experts | none | experts touched grow with B, u(B); past 8 rows ggml-cuda drops CUDA graphs (finding 22) | | Inkling: 128 experts, 8 a token |
| Looped layers | none | weights read once a pass | | Inkling: layers 6–17, 3 passes |

## Checklist for a new architecture

| Step | Check | Chapter |
|---|---|---|
| 1 | Bytes a step and the ceiling at 1, 8, 32 streams (`hyperscalr speed`) | 01 |
| 2 | State a stream from the config, in the one place the fit and the estimate read; recurrent marks counted | 03 |
| 3 | Reference test (MLX) and ggml test on a tiny synthetic model | 07 |
| 4 | Batched step: node count flat in B, recorded, alone equals batched on both backends | 04 |
| 5 | The model's own sampling from `generation_config.json` | `AGENTS.md` rule 8 |
| 6 | On a GPU host: warm-up, then 1 / 12 / 20 streams, the same sweep on vLLM on the same box | 02 |
| 7 | Memory a stream against the formula; peak at the most streams | 03 |
| 8 | nsys of one prefill and one step against vLLM's, by kernel kind | 05, 06 |
| 9 | Each fast path's switch in [flags](../flags.md) tried on the new model before new work on the same op | 04 (4.52) |
| 10 | Copy free, read once: the copies of one prefill and one step counted by call site, confirmed in the trace, removed and tested bit for bit | [README rule 1](README.md#rule-1-copy-free-read-once) |
