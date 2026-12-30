# DeepSeek V4.1 Flash: the forward pass

What the model computes for a token, part by part, and what memdoorllm has of each.
For #560, step 2. Written 2026-12-30.

**Read, not run.** The source is llama.cpp at the tag memdoorllm pins (b13070):
`src/models/deepseek41.cpp` and `deepseek4.cpp`, which follow the publisher's
`inference/model.py` and `engram.py`; and the metadata and tensor list of
`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`, folder `UD-IQ2_XXS`, read with `gguf.OpenSet`.
No reply of this model has been produced by memdoorllm. A name in `code` is a GGUF
tensor or metadata key.

## Sizes

| | | Key |
|---|---|---|
| Layers | 40 | `block_count` |
| Hidden width | 5,120 | `embedding_length` |
| Streams | 4, each 5,120 wide | `hyper_connection.count` |
| Vocabulary | 129,280 | `token_embd` |
| Attention heads | 64 of 512; one key a token, shared by the heads, which is its value too | `attention.head_count`, `key_length`, `head_count_kv` = 1 |
| Rotated part of a head | the last 64 of 512 | `rope.dimension_count` |
| Query rank | 1,280 | `attention.q_lora_rank` |
| Output projection | 8 groups of 8 heads, rank 1,024 each | `attention.output_group_count`, `output_lora_rank` |
| Window | the last 128 tokens | `attention.sliding_window` |
| Indexer | 32 heads of 128; a query reads 512 compressed rows at most | `attention.indexer.*` |
| Experts | 384 a layer, 6 a token, 1 shared; 2,304 wide; weights renormalized, times 1.5 | `expert_*` |
| SwiGLU clamp | 10, experts and shared | `swiglu_clamp_exp`, `swiglu_clamp_shexp` |
| Lookup table | 768,022,850 rows of 256, one tensor, Q5_K, 135 GB | `per_layer_token_embd.weight` |
| Context | 1,048,576 | `context_length` |

## The layers are of three kinds

`attention.compress_ratios` gives each layer a ratio. A layer attends over its window
of 128 raw keys and, when its ratio is not 0, over compressed rows too.

| Layers | Ratio | Attends over | A compressed row is |
|---|---|---|---|
| 0, 1 | 0 | the window | none |
| 2 to 19 | 2 | the window and 512 compressed rows | 2 tokens, weighed by a softmax of a gate |
| 20 to 39 | 1 | the window and 512 compressed rows | 1 token |

Compressed rows are made in 4 layers only, and the scores that pick them in 8. A layer
reads those of the nearest such layer at or before it.

| | Layers | Key |
|---|---|---|
| Make compressed rows | 2, 8, 14, 20 | `attention.kv_source_layers` |
| Score and pick the 512 | 2, 8, 14, 20, 24, 28, 32, 36 | `attention.indexer.source_layers` |
| Pick candidate blocks | 20: the 2,048 best blocks of 8 rows; 24 to 36 score inside them | `attention.indexer.candidate_*` |
| Add a lookup of the last 4 tokens | 1, 14 | `ple.layers` |

## A token's pass

1. **Embed.** The token's row of `token_embd`, copied into each of the 4 streams.
2. **For each layer:**
   1. **Lookup** (layers 1 and 14). Below.
   2. **Attention.** The 4 streams are mixed into one, 5,120 wide; normed (`attn_norm`);
      attention gives 5,120; that is written back into the 4 streams.
   3. **Experts.** The streams mixed into one again; normed (`ffn_norm`); the routed
      experts' sum and the shared expert's output, added; written back into the 4.
3. **Head.** The streams mixed into one with the last layer's weights, `output_norm`,
   `output`.

### Mixing the streams (hyper-connections)

Before each of a layer's two blocks, 24 numbers a token are computed from the 4 streams
laid end to end (20,480 values): an RMS norm with no weight, then `hc_attn_fn` or
`hc_ffn_fn`, then a scale and a base (`hc_*_scale`, 3 values; `hc_*_base`, 24).

| Of the 24 | They become | Used as |
|---|---|---|
| 4, **pre** | sigmoid + 1e-6 | the block's input: Σ stream × pre |
| 4, **post** | 2 × sigmoid | how much of the block's output each stream takes |
| 16, **comb** | a 4 × 4 matrix: softmax over its rows, + 1e-6, then columns and rows normalized in turn, 20 passes (Sinkhorn) | how the streams are remixed: stream′ = output × post + Σ stream × comb |

The **pre** a block reads lags one block: a layer's attention is mixed with the pre the
layer before computed for its experts, its experts with the pre computed for its own
attention. The first layer's attention reads stream 0. The head reads with the last
experts' pre.

### Attention

| Step | |
|---|---|
| Query | `attn_q_a` to 1,280, RMS norm (`attn_q_a_norm`), `attn_q_b` to 64 heads of 512; the last 64 of each rotated by position, each value with the one after it |
| Key | `attn_kv` to 512, RMS norm (`attn_kv_norm`), the last 64 rotated. One a token. Written to the layer's window |
| Scores | each head's query against the window's keys and the picked compressed rows, times 1/√512, a learned sink a head in the softmax (`attn_sinks`) |
| Values | the keys themselves; so each head's output has its last 64 rotated back by the query's position |
| Out | the 64 heads in 8 groups of 4,096; each group through its own `attn_output_a` to 1,024; the 8,192 through `attn_output_b` to 5,120 |

Layers 2 to 39 rotate with their own base, 160,000, and YaRN's long-context scaling
(`attention.compress_rope_freq_base`, `rope.scaling.*`); layers 0 and 1 with 10,000 and
none.

**A compressed row** (layers 2, 8, 14, 20), 640 values:

- 512: the layer's input through `attn_compressor_wkv`; for ratio 2, two tokens' added
  by the softmax of `attn_compressor_wgate`'s scores, value by value; RMS norm
  (`attn_compressor_norm`); the last 64 rotated by the position of its first token.
- 128, its index key: the 512 before rotation through `indexer_attn_k`, RMS norm
  (`indexer_k_norm`), the last 64 rotated.

For ratio 2 a token whose pair is not complete waits in a small state a conversation
keeps.

**Picking the 512** (the 8 index layers): 32 index queries of 128 from the query's
rank-1,280 values (`indexer_attn_q_b`), rotated; a row's score is Σ over the 32 of
relu(query · index key) × a weight a head (`indexer_proj` of the layer's input, times
1/√4,096); rows the token may not see get −∞; the 512 highest. Under 512 visible rows,
all of them.

### Experts

The router (`ffn_gate_inp`, computed in f32) scores the 384 experts: √softplus of each
score. The 6 are chosen with a bias added (`exp_probs_b`), weighed without it, the 6
weights divided by their sum and multiplied by 1.5. An expert is SwiGLU, 5,120 →
2,304 → 5,120, clamped at 10. The shared expert is the same shape, always run.

### Lookup (the engram, layers 1 and 14)

On the host, a token:

1. The token and the 3 before it, each mapped to one of 99,092 ids (`engram.token_map`,
   which folds tokens together). Before a conversation's start, the pad id.
2. A rolling hash: the id × a multiplier, XOR the next × its multiplier, and so on
   (`ple.layer_multipliers`, 4 a layer). After the 2nd, 3rd and 4th token, the hash
   modulo each of 8 primes of about 16,000,000, plus that head's offset
   (`ple.head_vocab_sizes`, `ple.head_offsets`): 24 rows of the table a layer.
3. The 24 rows read from disk, 176 bytes each: **48 rows a token, 8.4 KB**.

On the device: the 24 rows, 6,144 values, through `engram_kv` to 25,600: a key for each
stream and one value. A stream's gate is the sigmoid of the signed square root of
(RMS-normed stream · RMS-normed key · `engram_gate`, summed, over √5,120). Each stream
adds value × its gate.

## What a conversation keeps

Counted from the graph, in values; the bytes depend on the cache's type, not chosen yet.

| | Values |
|---|---|
| The window, every layer | 40 × 128 × 512 = 2,621,440, whatever the length |
| Compressed rows, a token | layers 2, 8, 14: half a row each; layer 20: one. 2.5 × 640 = 1,600 |
| Its last 3 tokens, and the unpaired token of layers 2, 8 and 14 | small |

At 2 bytes a value: 5.2 MB a conversation and 3.2 KB a token; 100,000 tokens, 325 MB.
The publisher's card says 890 bytes a token: not reconciled with this count (a cache of
fewer bits would do it).

## What memdoorllm has of it

| Part | Has | Missing |
|---|---|---|
| Reading the build | the 8 weight types, shards, rows of the table (`gguf`); a weight on the device as stored and its matmuls (`ggml.GGUFWeight`) | a model opened from a GGUF: every family opens safetensors by Hugging Face names, and these tensors carry llama.cpp's |
| Embedding, RMS norms, head | yes | |
| Routed experts | top-K, a selection bias, renormalizing, a scale, a clamped SwiGLU (gpt-oss's) | √softplus scoring; this clamp's form (`ggml_swiglu_clamp`) against gpt-oss's |
| Shared expert | Qwen's, gated | this one, not gated |
| Latent attention | DeepSeek V3's (`MLAttention`): a rank for the query, a latent for keys and values | one key a token that is its value too, the rotation undone on the output, the output in groups, sinks in this attention (Inkling 2's has them) |
| Window of 128 | sliding windows a layer (Gemma's, `layerWindows`) | not checked against this attention's one key a token |
| Compressed rows and their state | no | the largest part: a second store a layer, rows made of 1 or 2 tokens, read by other layers |
| Indexer | Qwen4's (`Indexer`): scores blocks of keys' mean | this one: relu scores weighed a head, a top-512 of rows, candidate blocks. ggml has `ggml_lightning_indexer` and `ggml_top_k` on CUDA |
| Streams | Qwen4's (`HyperConnection`): a low-rank mix, a mixer at the end | this form: 24 numbers a block, Sinkhorn, the lagging pre. ggml has `ggml_dsv4_hc_pre`, `_comb`, `_post` on CUDA |
| Lookup | Qwen4's (`NGramEmbedding`): hashed n-grams, tables read on the host, a gated add | this hash, one table with 48 ranges, the token map, no convolution |
| Tokenizer and chat template | from `tokenizer.json` | from the GGUF's arrays, or the publisher's files fetched beside the build |
| Several conversations in one step (rule 3) | for every family | for this one: the window pooled over the rows; the picked rows differ a conversation |

The reference fuses the stream mixes and the indexer into single CUDA kernels; without
them it builds the same from small ops. memdoorllm can call either.

## Order of work

**Decided 2026-12-30 (the maintainer): the model goes through the description path**,
as every model but Inkling 2 does: `blocks` describes it from what its file says, and
the description's stack (`qwen35.LoadDescribed`) runs it. No pass of its own on the
device.

The reason: the stack's optimizations are already there and are reused, not written
again for one model: several conversations decoded in one step, the store of cached
keys and values, the memory budget at launch, the experts' and attention's kernels.
Which of them hold for this model's attention (a window, and rows picked a
conversation) is checked at steps 6 and 7, not assumed.

The pass on the host (`deepseek41.Host`, below) stays as what the description's
forward is held to, beside llama.cpp's logits. It is not extended into a second engine.

How the description path runs today, read in the source:

| Step | Where | Reads |
|---|---|---|
| Describe: config keys and tensor shapes to typed blocks | `blocks.Infer(cfg, shapes)` | `config.json`'s keys, Hugging Face tensor names |
| Refuse what no block reads | `describe` in `described.go` | config keys unread, layers of a kind that does not run |
| Load and run | `qwen35.LoadDescribed(backend, checkpoint, cfg, description)` | a `*safetensors.File` (`Info`, `Get`, `Names`, `Rename`, `Stack`, rows) |

What it needs for this model, in order. Each step ends with a test on the tiny models
(rule 2), held to llama.cpp's logits and to the host pass; none needs a GPU.

| # | Step | Done when |
|---|---|---|
| 1 | A tiny model and llama.cpp's logits as the reference | **done** |
| 2 | The arithmetic written once on the host and held to the reference, f32 and the build's weight types | **done for the window-only layers** |
| 3a | A GGUF read as a description: the metadata as the config's keys, llama.cpp's tensor names mapped to the ones the description reads (`Model.Renames`), this model's blocks as kinds in `blocks` | **done**: `blocks` describes `window/`, `quant/` and `tiny/` with no key unread and no tensor but the one the text model does not read |
| 3b | A GGUF's tensors as the checkpoint the loaders read (`safetensors.File`), under the description's names, none read at open | **done**: the checkpoint of `window/`, `quant/` and `tiny/` holds every tensor the description names, with the GGUF's bytes |
| 4 | The blocks this model has in another form, each a kind or a variant in `blocks` and its forward in the stack: the streams' mix (24 numbers a block, Sinkhorn, the lagging read); the attention (one key that is the value, the rotation undone, the output in groups, sinks); the router's √softplus and this clamp; a shared expert with no gate | the described forward of `window/` and `quant/` gives the host pass's logits on ggml's CPU backend |
| 5 | The lookup: this hash, one table with a range a head, the token map | the same with the lookup's layers, host pass extended to match first |
| 6 | Compressed rows and their state, this indexer, candidate blocks | all 36 tokens of `tiny/` |
| 7 | Several conversations in one step (rule 3) | each gets the logits it gets alone |
| 8 | The real build on two cards | #560's own list |

Step 6 is the largest. Steps 3 and 4 change `blocks` and the stack every other model
runs on: every family's tests run with each.

### The description from a GGUF (step 3a)

`blocks.InferGGUF(metadata, shapes)` gives the same `blocks.Model` a checkpoint's
`config.json` and tensors give, so one description serves both. `blocks.FromGGUF`
translates: llama.cpp's metadata keys become the publisher's config keys
(`hc_mult`, `compress_ratios`, `kv_source_layer_ids`, `index_topk`, `engram_layer_ids`,
... as llama.cpp's converter reads them), its tensor names become names under
`model.layers.N.` (`blk.3.attn_q_a.weight` is `model.layers.3.self_attn.wq_a.weight`),
and each shape is turned round (a GGUF's is [in, out]). `blocks/rows.go` then reads the
model's own blocks:

| Kind | What it is | Sized by |
|---|---|---|
| `rank_attention` | the attention: ranked queries, one key that is the value, sinks, the output in groups | `Model.Rank` |
| `sinkhorn_hyper_connection` | a block's read of the streams and write back | `Model.HC`, `HCSinkhorn`, `HCEps` |
| `compressor` | makes a layer's compressed rows | `Layer.Ratio`, `Model.Rows` |
| `row_indexer` | picks the rows a query reads | `Model.Rows` |
| `engram` | the lookup before a layer | `Model.Engram`, `Model.EngramTable` |

The experts are the library's `routed_experts`, with two variants: `ExpertSqrtSoftplus`
and `SwiGLUClamp`. Each layer says its ratio, whose rows it reads (`RowsFrom`) and whose
choice of them (`PickFrom`). Every tensor's shape is checked against the config's sizes.

| Check (2026-12-30) | Result |
|---|---|
| `window/`, `quant/`, `tiny/` described | no config key unread; every tensor a block's, but `exp_probs_b_vl`, named as unread |
| `tiny/`: rows and lookup by layer | as its config says (which layers make rows, pick them, read another's; lookups before 1 and 4) |
| 14 changes to `tiny/` (a tensor missing, a wrong shape, an unknown tensor, a clamp differing by layer, another architecture, ...) | each refused, the tensor or key named |
| The real build's metadata and its 1,043 tensor shapes (not in the repo) | described: 40 layers (2 of ratio 0, 18 of 2, 20 of 1), 1,003 tensors renamed, 40 unread |
| Every other family | `go vet` and `go test ./...` pass |

A description is not a forward: outside the tests nothing runs it yet, and a checkpoint
with these blocks is still refused at load, by name. llama.cpp gives the shared expert a
clamp of its own; the publisher's config has one key, so the translation carries it as
`swiglu_limit_shared`, a key of this repo's. A clamp that differs by layer is refused.

### The checkpoint from a GGUF (step 3b)

`blocks.OpenGGUF(path)` gives the description, the config and a `safetensors.File`: the
type all 84 loader functions already take, so none of them changes and nothing of a
family's loading is written a second time. `gguf.Set.Checkpoint` lists each tensor with
its row-major shape and where its bytes lie in the GGUF's files (`safetensors.FromLocated`);
no byte is read or copied at open, and `Get`, `Map` and `ReadStackedRow` then read them
as they read a safetensors file's. A float tensor keeps its dtype (`F32`, `BF16`). A
quantized one has the dtype `GGUF/` and its type (`GGUF/IQ2_XXS`, `gguf.TypeOf`), its
bytes the packed blocks `ggml.GGUFWeight` takes; ggml quantizes each row by itself, so
one expert of a stack is read alone, as the families read theirs.

| Check (2026-12-30) | Result |
|---|---|
| Every tensor the description names, in `window/` (147), `quant/` (75, 35 quantized) and `tiny/` (167) | in the checkpoint under that name; shape, type, bytes (read and mapped) and, for floats, values are the GGUF reader's |
| The last row of each tensor of two dimensions or more (86, 44, 102) | the GGUF's bytes for that row |
| One expert of an `IQ2_XXS` stack read as a row and decoded | the values the GGUF reader gives for that expert |
| A tensor past its file's end, of a size its shape does not give, of an unknown dtype, named twice, in a missing file | each refused |

Not checked: the real build through `OpenGGUF` (it needs all six files, 165 GB; its
description was checked from the metadata and shapes alone). The loaders that decode a
weight refuse a `GGUF/` dtype until step 4 gives them the quantized weight.

## The tiny models and their reference

`deepseek41/testdata/reference.sh` writes them; `deepseek41/testdata/` holds them.
Measured 2026-12-30 on this repo's CPU build of llama.cpp b13070.

| | `tiny/` | `window/` |
|---|---|---|
| Sizes | 6 layers, hidden 32, 4 streams, vocabulary 40, 6 experts (2 a token) | the same |
| Layers | ratios 0, 2, 2, 1, 1, 1; rows made in layers 1 and 3; picked in 1, 3 and 5; candidate blocks from 3; lookups in 1 and 4 (a table of 364 rows) | every layer of ratio 0, no lookup: the streams, the window's attention, the experts, the head |
| Limits | window 4, 3 rows a query, 3 candidate blocks of 2 rows, YaRN's context 16, clamps 1.5 and 1 (low enough to bite) | window 4, the same clamps |
| Tensors | 168, all f32, 676 KB | 147, 660 KB |
| Tokens | 36, fixed (`tokens.txt`): past every limit | the same |
| Reference | `logits.f32`: llama.cpp's 40 logits after each token | the same |

The reference is the model's arithmetic in f32: the cached keys kept in f32, and the
attention as plain ops. With llama.cpp's defaults (an f16 cache, ggml's fused
attention kernel, which computes in f16 on the CPU whatever the cache's type) the same
logits moved by 2e-3. A cache's type and a fused kernel are choices made on top of
the arithmetic, to be measured as such when the pass runs on a device.

What was checked:

| Check | Result |
|---|---|
| llama.cpp loads each model and decodes | yes; logits finite, within ±11.5 |
| The reference against itself: one batch, 1 token at a time | the same to 1.2e-5 |
| Each kind of tensor reversed in turn | the logits change every time, 47 kinds in `tiny/`, 27 in `window/`: no part is idle in the reference |
| The script run twice | the same models, byte for byte |
| `Config.Check` on the real build: its metadata and its 1,043 tensors' names and shapes | none missing, none of another shape, none unclaimed; 40 named as unread (`exp_probs_b_vl`, the router's bias for image tokens) |

Not checked: that numpy of another version writes the same weights (the fixtures are
committed, so the tests do not depend on it), and anything on a GPU.

## The pass on the host

`deepseek41.Host` is the model with its weights decoded to f32 and its pass in plain
Go, one token at a time (`pass.go`): hand-written for this model, not built from a
description. It is the pass written to be read and held to llama.cpp, and what the
described forward will be held to. It is no way to serve: the
real build does not fit decoded.

It runs the window-only layers. `OpenHost` refuses a model with a layer of ratio 1 or
2, or a lookup, saying that part is not written.

| Check | Result |
|---|---|
| `window/`, 36 tokens through a window of 4, against llama.cpp | largest difference 6.7e-6 of logits within ±11.5 (limit 1e-4); the highest logit the same at every token |
| `quant/`: the same pass on a model in the real build's weight types (experts IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q2_K; projections Q8_0; head Q6_K), against llama.cpp on those weights decoded to f32 | largest difference 5.7e-6 (limit 1e-4); the highest logit the same at 36 of 36 tokens |
| The same, against llama.cpp running the file with ggml's quantized kernels on the CPU | largest difference 0.33 of logits within ±11; the highest logit the same at 36 of 36. The kernels round the activations too: this is what a kernel adds, not an error in the arithmetic |
| The IQ2_XXS decoder broken on purpose | caught: 5.7 away, another highest logit at 13 tokens |
| The pass broken 15 ways, one at a time (the mix's lag, a Sinkhorn pass, the sink, the rotation undone, the window's length, the clamp, the experts' scale, bias and weights, the output's groups, the mix's 1e-6) | 14 caught; the 1e-6 dropped from the mix is not, being under the limit |

`quant/` is 3 window-only layers, hidden 256 (the 256-value types need rows of 256),
2.3 MB; ggml quantized its weights, with every value's importance 1. Its experts are
random, not trained: how far 2 bits move a real model's replies is step 4's score, not
this.

What the 0.33 means for a GPU: CUDA's kernels for these types are other code than the
CPU's, so their distance from the arithmetic is still to be measured, on a GPU.

What the reference settled, that the source alone left open: the rotation pairs each
value with the one after it, not with the one half a head away.
