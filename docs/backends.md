# Backends

The model code is written against one tensor interface (`engine.Backend`,
about fifty ops); a backend is an implementation of it. Three exist:

| Flavor | Backend | Where | How |
|---|---|---|---|
| memdoorllm | MLX | Apple Silicon | the default build (`make build`) |
| memdoorllm-cuda | ggml, llama.cpp's tensor library: CUDA, Metal or CPU kernels | Linux with an NVIDIA GPU; also Metal and CPU on a Mac | `-tags ggml` (`MEMDOORLLM_BACKEND=ggml` on a Mac; the default on Linux), `MEMDOORLLM_GGML_DEVICE=gpu` |
| memdoorllm-cpu | pure Go | anywhere | `CGO_ENABLED=0`, or `MEMDOORLLM_BACKEND=cpu` |

The ggml backend (package `ggml`, 2026-10-25) links ggml at llama.cpp's
pinned tag (`scripts/fetch-ggml.sh`: the prebuilt libraries on a Mac; on
Linux built with cmake, about a minute for the CPU, `--cuda` about 20 minutes
once for the GPU present, `--static` for the one-file release; the
release's CUDA archive, `make dist-cuda`, holds that build for five GPU
architectures). Ops are
recorded and flushed as one graph per step, tensors stay on the device, and
the engine's pin/sweep protocol frees each step's temporaries. MLX's 4-bit
weights are repacked once: on a GPU into ggml's Q4_1 (the same affine
formula); on the CPU into Q4_K in ggml's repack buffer, the tiled int8 matmul
llama.cpp runs a Q4_K_M model with, read straight off the MLX codes (a
sub-block of 32 holds sixteen values at most, so each code maps to its new one
through a table; 2026-10-29). Every op matches the pure-Go backend to float
precision; the quantized matmul within llama.cpp's own 8-bit-activation
precision.

Measured, Qwen3 4-bit, 160 to 512 tokens generated:

| Machine | Model | MLX | ggml Metal | ggml CUDA | ggml CPU | pure Go |
|---|---|---|---|---|---|---|
| Mac M4 | 0.6B | 169 tok/s | 69 | | 66 (4 threads) | 17 |
| Mac M4 | 8B | 18.8 | 13.0 | | 14 (4 threads, Q4_K; 5.6 on Q4_1); prefill 56 tok/s | |
| GitHub runner `ubuntu-latest`, 4 vCPU (AMD EPYC 7763) | 8B | | | | 5.6, prefill 12 tok/s (Ollama on the same CPU: 4.45 and 12.6) | |
| Google g2-standard-4, 1× L4 | 0.6B | | | 52 to 56 (about 100 steady) | 9.4 | |
| Google g2-standard-4, 1× L4 | 8B | | | 10 to 12 (about 38 steady) | 1.1 | |
| Google g2-standard-4, 1× L4 | Qwen3-Coder-30B-A3B (MoE, 128 experts, 8 active) | | | 11 steady, after a 2-minute load | | |
| Google g2-standard-16, 1× L4 | Qwen3.8-27B (the Qwen3.5 hybrid: Gated DeltaNet + attention) | | | 5.3 decode; prefill 250 to 265 tok/s, a 9.8K-token prompt in 37 s at 21.9 GB peak | | |
| vast.ai, 1× H100 SXM 80 GB | Qwen3.8-27B | | | 55.5 to 56.4 decode with recorded steps (`MEMDOORLLM_GGML_REPLAY=1`), 10.7 to 11.5 without (256 tokens after a 30-token prompt) | | |

The two CUDA figures per row are the whole run, which includes the one-time
Q4_1 repack of every weight on the host (about 19 s for the 8B on four
vCPUs), and the steady rate the per-step compute timings give once that is
done. On a vast.ai L4 (2026-11-26, the 1,510-token prompt below, two runs
each) the 8B's steady decode is 43.3 and 43.2 tok/s on memdoorllm and 47.2 and
46.8 on llama.cpp (e087c6c); with the model's sampling 42.6 and 42.8 against
46.8 and 46.7.

memdoorllm against llama.cpp on one A100 80 GB (vast.ai, 2026-11-26), one stream,
a 1,510-token prompt. Decode is the steady rate: the time of a 1,100-token
reply less that of a 100-token reply. Two runs each where two figures are
given.

| | memdoorllm | llama.cpp (b671865) |
|---|---|---|
| Qwen3.8-27B 4-bit, decode, greedy | 55.3, 55.1 tok/s | 51.2, 51.1 tok/s |
| Qwen3.8-27B 4-bit, decode, the model's sampling (top-k 20, top-p 0.95) | 53.8, 55.3 tok/s | 51.2, 51.1 tok/s |
| Qwen3.8-27B 4-bit, prefill | 1,106 tok/s | 1,170 tok/s |
| Qwen3.8-27B 4-bit, GPU memory | 20.7 GB | 20.2 GB |
| Qwen3.8-27B 8-bit, decode, greedy | 33.4, 33.2 tok/s | 39.6 tok/s |
| Qwen3-8B 4-bit, decode, greedy | 145.9, 146.0 tok/s | 139.2, 138.7 tok/s |
| Qwen3-8B 4-bit, decode, the model's sampling | 138.6, 138.2 tok/s | 138.6, 137.6 tok/s |

memdoorllm runs `mlx-community`'s 4-bit and 8-bit weights, llama.cpp unsloth's
Q4_K_M and Q8_0 GGUF. llama.cpp's prefill is by its own timing, memdoorllm's is
the prompt over the time of a one-token reply. memdoorllm's 8-bit keeps the
checkpoint's codes as they are (Q8_0) and writes each group's offset as
three more columns of the same matrix, to 2^-21 of the row's largest: one
multiply a weight. memdoorllm's two Qwen3-8B rows are over a 2,000-token
stretch of a longer reply (the prompt's reply ends at 242 tokens),
llama.cpp's over the 200 tokens its reply runs.

```sh
MEMDOORLLM_PARALLEL=1 MLX_ENABLE_THINKING=0 memdoorllm serve --model Qwen3.8-27B-4bit
llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf -ngl 999 -c 8192 -np 1 --jinja
```

memdoorllm against Ollama on one RTX 5000 Ada 32 GB (vast.ai, 2026-11-27),
Inkling 2 Mini, one stream. Decode is the steady rate: the time of a
750-token reply less that of a 50-token reply, three runs. Ollama 0.40.18
runs the model on llama.cpp (b12734).

| | memdoorllm | Ollama |
|---|---|---|
| Decode, greedy | 62.3, 62.0, 61.9 tok/s | 58.4, 58.3 tok/s (58.5, 58.1 by its own timer) |
| Decode, temperature 0.7 | 59.5 tok/s | 58.0 tok/s |
| Decode after an 820-token prompt | 57.8 tok/s | 56.0 tok/s |
| Decode after a 3,250-token prompt | 55.6 tok/s | 53.3 tok/s |
| Decode after a 12,970-token prompt | 51.1 tok/s | 49.9 tok/s |
| Prefill, 820 tokens | 1,013 tok/s | 1,405 tok/s |
| Prefill, 3,250 tokens | 1,041 tok/s | 1,219 tok/s |
| Prefill, 12,970 tokens | 807 tok/s | 1,147 tok/s |
| GPU memory | 23.0 GB | 21.9 GB |

memdoorllm runs `mlx-community/Inkling-2-Mini-4bit`: nvfp4 experts as ggml's
NVFP4, the four layers of mxfp8 experts decoded to f16 (4 GB more than
their 8 bits). Ollama runs `inkling-2-mini` (IQ4_NL). Ollama's prefill is by
its own timer, memdoorllm's is the prompt over the time of the request less its
reply. The three "decode after" rows are a 330-token reply to a prompt
already cached, memdoorllm's by the whole request, Ollama's by its own timer.
With a 64k context Ollama puts 4% of the model on the CPU of this card and
decodes at 51.8 tok/s: its rows here are with `OLLAMA_CONTEXT_LENGTH=16384`,
where `ollama ps` says 100% GPU. memdoorllm keeps no fixed context; its caches
are 196 KB a token by count (48 visits' keys and values in f16).

A decode step of this model is 48 layer visits. memdoorllm records it once and
runs the same graph for the tokens after (CUDA graphs replay): 9,400 nodes,
about 16 ms. `MEMDOORLLM_GGML_PROF=1` times a forward pass by backend method: a
1,024-token chunk of a prompt was 28% its attention, 12% the experts'
matmuls and 9% the depth mixes, measured one change before these figures. ggml b8640's CUDA flash attention takes no
mask per head, which this model's bias is; llama.cpp's newer one does. Built every token from the model's own operations it was 19,100
nodes and 110 ms, 9 tok/s.

```sh
memdoorllm serve --model Inkling-2-Mini-4bit
OLLAMA_CONTEXT_LENGTH=16384 ollama serve    # ollama pull inkling-2-mini
```

With `MEMDOORLLM_PARALLEL=N` the replies decode in one forward. By default a
batched step reads each conversation's caches on their own and is built
every step: about 1,350 nodes a conversation on the tiny test model, and on
an RTX 5090 slower than one stream (42 tok/s at 4, out of memory at 16).
`MEMDOORLLM_INKLING_ROWS=1` pools the rows (`inkling2/rows.go`): for each layer
visit the conversations' keys and values are rows of one buffer, every
row's next token at the same slot, and their convolution windows one
[B, C, K] tensor. The attention, the cache writes and the convolutions are
then a few nodes a visit for all the rows, and the step is recorded and
replayed. Off by default until it is measured on a GPU.

| Tiny model, CPU, a batched step | B=4 | B=8 | B=16 | B=32 |
|---|---|---|---|---|
| nodes, each conversation's caches | 6,411 | 10,751 | 19,466 | 36,884 |
| nodes, pooled rows | 2,970 | 2,969 | 2,968 | 2,968 |
| host ms, built every step, each conversation's caches | 5.9 | 10.8 | 22.4 | 46.7 |
| host ms, pooled rows, replayed | 0.07 | 0.12 | 0.31 | 0.54 |

MoE runs resident (`MEMDOORLLM_MOE_RESIDENT=1`): every expert of a layer is
stacked once on the device and the gather picks them by index
(`ggml_mul_mat_id`), the shape of MoE on a GPU with room for the whole
model; the 30B-A3B takes 18 GB of the L4. Its 11 tok/s is overhead, not
kernels: the router's top-k runs on the host, one sync per layer per token
(the GPU sits at 13%), and the 16 GB repack on load is what the two minutes
are. Both are the next changes, with a cached repack. The Qwen3.5 hybrid's
two ops are ggml's own (`ggml_gated_delta_net`, `ggml_ssm_conv`, one node
each, a CUDA kernel for head sizes 16 to 128), so the 27B runs on CUDA since
2026-10-26. A flush lays its batch out with ggml's graph allocator: results
the model dropped share memory in the order they die (the pending list holds
them weakly, a batch over 64 MB asks the collector first), results it still
holds get their own; a 32-token prefill chunk of the 27B that held 2.2 GB of
temporaries holds a few tens of MB, and the prefill chunk can be 64 on a
24 GB card (`MLX_PREFILL_CHUNK`).

On CUDA a decode step is recorded once and run again for the tokens
after it (`ggml/replay.go`): the 27B on an RTX 5090 decodes at 60.6 tok/s
with it and 38.5 without. `MEMDOORLLM_GGML_REPLAY=0` turns it off; on Metal,
not measured, `MEMDOORLLM_GGML_REPLAY=1` turns it on. ggml
replays a graph as a CUDA graph only when its nodes, addresses, shapes and
parameters are the last run's, so what moves from token to token is an
input the step writes before each run: the token's embedding row (read
from the weight's rows, no readback of the graph), the RoPE position, the
cache rows a token is written to (`set_rows`, the transposed value cache
element by element), and a mask over the caches read padded to a bucket
of 256 tokens; a Gated DeltaNet layer's conv tail and state are written
in place. On the H100 the 27B's step was 34 ms of GPU work and about
32 ms of recording, building and laying out a graph of 5,464 nodes; the
same graph run again is 14.9 ms. A step reads the caches padded, so its
sums are not in the order of an exact read: the logits part by rounding,
about a logit, and the greedy replies after a few dozen tokens. Where
steps are recorded, a plain step reads the caches padded too, and the two
give the same logits bit for bit (`TestReplayedStepsLive`): a reply is the
same whichever of its steps were replayed. `MEMDOORLLM_GGML_PADDECODE=0` turns
the padded reads off, `=1` on where no step is recorded.


`MEMDOORLLM_KV=q8_0` keeps the key and value caches in ggml's Q8_0, as
llama.cpp's `-ctk q8_0 -ctv q8_0` do: 34 bytes for 32 values, where f16
takes 64. The default is f16, and any other value stops the backend at its
start. It is not measured on a GPU yet. A cache is Q8_0 where its read
takes it and its head dimension is a multiple of 32:

| Cache | Under `MEMDOORLLM_KV=q8_0` | Why |
|---|---|---|
| Keys, every cache and pool | Q8_0 | k·q is a matmul (or flash attention), which reads Q8_0 |
| Values, with flash attention (`MEMDOORLLM_GGML_FLASH=1`; the CPU on x86 by default) | Q8_0 | flash attention reads Q8_0 values |
| Values, without flash attention (a GPU unless `MEMDOORLLM_GGML_FLASH=1`) | f16 | kept transposed, tokens innermost; a Q8_0 block would span 32 tokens, a step writes one |
| Values of a batched step's pool | f16 | v·scores reads them transposed |
| Inkling 2's values (`AppendValuesT`) | f16 | kept transposed for RelAttend |
| A head dimension that is not a multiple of 32 | f16 | a Q8_0 block is 32 values |

On a GPU without flash attention that is the keys alone: a quarter of the
bytes less, not half. `MEMDOORLLM_GGML_FLASH=1` turns flash attention on for a
GPU too (off by default until measured there): the values are then kept as
the keys are, and Q8_0 under `MEMDOORLLM_KV=q8_0`.

| Model | Bytes a token, f16 | Keys Q8_0 | Keys and values Q8_0 |
|---|---|---|---|
| Qwen3.5-0.8B (6 attention layers, 2 key heads of 256), its buffers (`MEMDOORLLM_GGML_MEMLOG=1`) | 12,288 | 9,408 (-23%) | 6,528 (-47%) |
| Inkling 2 Mini (48 visits, 1,024 values a token), by count | 196,608 | 150,528 (-23%) | 104,448 (-47%) |

Fed the same tokens, Qwen3.5-0.8B's next-token distributions over Q8_0
keys are a mean KL of 0.001 to 0.003 nats a token from f16's, with the same
top token at 95 of 96 steps (`TestTheNextTokenOverQ8CachesIsTheNextTokenOverF16OnesOnGGML`).
A write into a Q8_0 cache is `set_rows` from the f16 values, on every path
(a step alone, a batched step's pool, a recorded step): a token's blocks
are the same whichever path wrote it, and a batched reply is the reply
decoded alone. A snapshot (`Session.Save`) reads a Q8_0 cache as f16. The
room a cache is made with is counted at f16's bytes a token, so a layer's
keys and values get the same room; Inkling 2's prefill window
(`cachedBytes`) counts the caches in f16 too, which under `MEMDOORLLM_KV=q8_0`
is more than they take.
