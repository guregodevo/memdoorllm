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

memdoorllm keeps more than this count (2026-12-31): a source layer's rows and index keys
are a slot a token, so that they are cut and lent as every cache of keys, and with two
tokens a row the first's slot holds its 512 values and 512 scores until the second comes.
Layers 2, 8 and 14: 1,024 values a token each; layer 20: 640. 3,712 values a token where
the count above is 1,600: 7.4 KB a token at 2 bytes, 742 MB at 100,000 tokens.
`blocks.Model.SlotWidths` is the one place the caches and the estimate read it from.
Half of it is the waiting token's slots, which a small state would replace.

## What memdoorllm has of it

| Part | Has | Missing |
|---|---|---|
| Reading the build | the 8 weight types, shards, rows of the table (`gguf`); a weight on the device as stored and its matmuls (`ggml.GGUFWeight`) | a model opened from a GGUF: every family opens safetensors by Hugging Face names, and these tensors carry llama.cpp's |
| Embedding, RMS norms, head | yes | |
| Routed experts | top-K, a selection bias, renormalizing, a scale, a clamped SwiGLU (gpt-oss's) | √softplus scoring; this clamp's form (`ggml_swiglu_clamp`) against gpt-oss's |
| Shared expert | Qwen's, gated | this one, not gated |
| Latent attention | DeepSeek V3's (`MLAttention`): a rank for the query, a latent for keys and values | one key a token that is its value too, the rotation undone on the output, the output in groups, sinks in this attention (Inkling 2's has them) |
| Window of 128 | sliding windows a layer (Gemma's, `layerWindows`) | not checked against this attention's one key a token |
| Compressed rows and their state | yes (`qwen35/rows.go`, 2026-12-31): two caches of keys a source layer, a slot a token | the attention over the window and the rows is scores in f32 under a mask, which grow with a prompt's context; a conversation at a time |
| Indexer | this one (`Rows.pick`): relu scores weighed a head, the top rows, candidate blocks, picked on the device with ggml's top-k and its mask of the picks (2026-12-31), on the host on a backend without them | the scores in one kernel (ggml has `ggml_lightning_indexer` on CUDA) |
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
| 2 | The arithmetic written once on the host and held to the reference, f32 and the build's weight types | **done** for every kind of layer (2026-12-31) |
| 3a | A GGUF read as a description: the metadata as the config's keys, llama.cpp's tensor names mapped to the ones the description reads (`Model.Renames`), this model's blocks as kinds in `blocks` | **done**: `blocks` describes `window/`, `quant/` and `tiny/` with no key unread and no tensor but the one the text model does not read |
| 3b | A GGUF's tensors as the checkpoint the loaders read (`safetensors.File`), under the description's names, none read at open | **done**: the checkpoint of `window/`, `quant/` and `tiny/` holds every tensor the description names, with the GGUF's bytes |
| 4 | The window-only layers run in the stack, on the description: the streams' mix, the attention, the router's √softplus and this clamp, the shared expert, the build's weight types | **done on ggml's CPU backend**: `window/` and `quant/` give llama.cpp's top token for all 36 tokens, a token at a time, as a prompt, and three conversations on the batch decoder; `window/` on the block store too |
| 5 | The lookup: this hash, one table with a range a head, the token map | **done on ggml's CPU backend and Metal** (2026-12-31): `lookup/`, below. The host pass first, then the stack, the table's rows read where they lie in the file |
| 6 | Compressed rows and their state, this indexer, candidate blocks | **done on ggml's CPU backend and Metal** (2026-12-31): all 36 tokens of `tiny/` and `rows/`, below. A conversation at a time; the picks on the device |
| 7 | Several conversations in one step (rule 3) | **done on ggml's CPU backend and Metal** (2026-12-31): one forward of every row, recorded and replayed, below. On a card too (an RTX 3090 Ti, below). Not timed |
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

### The forward in the stack (step 4)

`qwen35.LoadGGUF` loads the model on its description (`blocks.OpenGGUF`, then
`LoadDescribed`, the loader every described model takes). No model code is written for
DeepSeek: each block is a variant of one the stack has.

| Block | In the stack |
|---|---|
| The streams | Qwen4's stream stack (`hyperstack.go`): the same caches, sessions, batch decoder. A `SinkhornHC` stands where Qwen4's hyper-connection does; the head reads the streams by the last block's weights, then the final norm |
| The attention | the stack's `Attention`, its projections from a `Rank` as a latent attention's come from an `MLA`: one key head, the stack's RoPE, window, sinks, KV caches, pools and block store. The value is the key as rotated; the output is turned back with RoPE between two sign flips |
| The experts | `Experts`, with `SqrtSoftplus`, `Clamp` and `SharedClamp` |
| The weights | on the device in the file's types (`engine.NativeWeights`): a projection is read by the dense matmul, a stack of experts by `GatherWeightMatmul`, the embedding's rows by ggml's decoder |

Qwen4 runs 4-bit weights the stack packs itself. This model's 1- and 2-bit types are
ggml's own, multiplied by ggml's kernels for them: that part is new, and `quant/` is
its test.

Measured 2026-12-30 on this repo's CPU build of ggml (`-tags ggml`), 36 tokens. The
stack keeps keys as half floats, as llama.cpp does by default; the reference logits are
with f32 keys. So the stack is held to the host pass keeping half keys
(`Host.HalfKeys`), which is the same arithmetic.

| Run | `window/` (f32 weights) | `quant/` (the build's types) |
|---|---|---|
| A token at a time | 29 of 36 tokens within 5e-5 of the host pass, the furthest 1.3e-3; 6.9e-3 from llama.cpp | 0.26 from llama.cpp on the quantized weights, 0.35 from the host pass on them decoded |
| One prompt | 28 of 36, the furthest 4.3e-4; 7.3e-3 | 0.26 and 0.35 |
| A prompt of 11, then a reply | 32 of 36, the furthest 5.1e-4; 6.9e-3 | 0.26 and 0.35 |
| Three sessions, 20 steps of the batch decoder | the furthest 1.3e-3; 7.0e-3 | 0.26 and 0.33 |
| The same on the block store (`SetCells`) | the furthest 3.8e-4; 7.3e-3 | not run |
| Top token against llama.cpp | the same for every token of every run | the same for every token of every run |

Logits range over ±11. Three things explain the differences:

- **Half keys.** The host pass with half keys is 6.9e-3 from llama.cpp's f32 logits on
  `window/`: the cache's precision, not the forward's.
- **A rounding boundary.** A key value that lies on a half float's boundary rounds the
  other way after a difference of 1e-6, and the logits move by up to 1.3e-3 while that
  key is in the window (found by comparing the streams after each layer: layers 0 to 2
  agree to 1e-6 where layers 3 to 5 differ, for the 4 to 7 tokens after such a key).
- **Quantized kernels.** ggml's kernels for a quantized weight round the activations
  too; llama.cpp's own logits on `quant/` are 0.33 from the arithmetic.

Ten deliberate breaks of the new code (the value not the rotated key, no turning back,
the lag of the read taken away in either block, one Sinkhorn pass fewer, no square
root, either clamp ignored, the output's groups in another order, the write's factor
1.99) were each caught by these tests.

Every other family: `go vet` and `go test ./...` pass. With `-tags ggml`, `./ggml` and
`./qwen` pass; in `./qwen35` one test fails (`TestASplitModelGivesTheReplyOfOneDevice`)
and in `./inkling2` four (`TestGGMLAStepPastABucketStaysRight` and three
`TestGGMLOnFixedRows...`), the same five on this machine with this step's changes taken
out. These DeepSeek tests are not in GitHub's CI, which runs `./inkling2` and `./ggml`
with the tag.

Found and fixed on the way: taking rows of an embedding stored `Q8_0` read the packed
bytes as half floats (logits 3.5 off, 5 top tokens wrong); it now goes through ggml's
decoder.

Not done, and open:

- On a GPU (2026-12-31, one RTX 3090) each weight type's products are right, and three
  of the stack's tests fail: the table under "What the 0.33 means for a GPU". The row
  lookup for the real build's embedding type is not checked there.
- Every batched step ran as a plain step: the decoder's recorded steps (replay) are not
  taken by this path yet.
- The Sinkhorn mix is 40 passes of small operations a block. It is correct; its cost is
  not measured, and Qwen4's mix has a kernel of its own where this has none.
- A window-only layer keeps every key of a conversation, as the stack's windows do; the
  real model needs only the last 128.
- Compressed rows are read since 2026-12-31 (step 6, below).
- The engine does not open a GGUF yet (`memdoorllm serve` on one): step 8's start.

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

### The lookup (`lookup/`, 2026-12-31)

`lookup/` is `window/` with the two lookup layers (before layers 1 and 4) and nothing
else new: 2.7 MB. Its table is as the real build's: 364 rows of 256 values in Q5_K,
176 bytes a row. Token 30 has no id in its token map, so the n-grams that reach it
stop there. `reference.sh` on Cloud Shell wrote it and its logits, and wrote `tiny/`,
`window/` and `quant/` again byte for byte.

| Check | Result |
|---|---|
| The host pass against llama.cpp, 36 tokens | largest difference 1.3e-5 (limit 1e-4), the highest logit the same at every token |
| The host pass broken 5 ways (the pad before the first token, a token with no id, a multiplier, a head's offset, the gate) | each caught |
| The stack on ggml's CPU backend: a token at a time, a prompt, a prompt and a reply, three conversations in one step | within 5.1e-4 of the host pass, 9.8e-3 of llama.cpp (limits 5e-3 and 2e-2), every top token the same; the same on the block store |
| The same with the batched step recorded and run again (`MEMDOORLLM_GGML_REPLAY=cpu`, rule 3a) | 18 of 20 steps from the recording, the same logits: the rows are an input each run fills for its tokens |
| On an M4's Metal | passes by the device's limits (0.0193 from the host pass); the store skipped, a head of 16 |
| A row read in place against `gguf.Rows` of the file, all 364 | the same bits |

The table is never on a device and never decoded whole: its rows are mapped where they
lie in the file (`safetensors.File.MapRows`) and decoded a row at a time
(`qwen35/engram.go`). `HostTables` and `HostBytes` count it as staying on the host, by
its bytes in the file, so no budget gives it room on a card.

**The table's cost a step**, the host's part: hashing and decoding the real model's 48
rows a token (2 layers of 24) is 10.7 µs on one core of an M4 (`go test ./qwen35 -bench
LookupRows`), rows already in memory. For 40 conversations in a step that is 0.4 ms on
one core, and the rows are read on a goroutine a head. **Not measured:** a row not yet
in memory, which is a read of the disk (the real table is 135 GB), and anything on
CUDA: run on 2026-12-31, "The card, after the rows" below.

### Compressed rows (`tiny/`, 2026-12-31)

`tiny/` is the whole model in 6 layers: ratios 0, 2, 2, 1, 1, 1, rows made in layers 1
and 3, picked in 1, 3 and 5, candidate blocks from 3, the lookups before 1 and 4.

| Check | Result |
|---|---|
| The host pass against llama.cpp, 36 tokens | largest difference 8.6e-6 (limit 1e-4), the highest logit the same at every token |
| The host pass broken 12 ways (YaRN's factor and ramp, the rows' own base, the rows a query reads, the candidate blocks' size and count, a pair's weights, a row's values, norm and index key, the index queries, the heads' weights) | each caught |
| The stack on ggml's CPU backend: a token at a time, a prompt, a prompt and a reply, three conversations in a step | within 2.5e-3 of the host pass, 5.6e-3 of llama.cpp (limits 5e-3 and 2e-2), every top token the same; the same on the block store |
| The stack broken 5 ways (candidate blocks ignored, the newest block not kept, no YaRN stretch, a row rotated at another position, one row fewer picked) | each caught |
| A conversation cut back to 13 tokens (the first of a pair) and to 20, then read on | the same bits as the tokens read once |
| The caches' widths against `blocks.Model.SlotWidths` and the bytes a token | the same |
| On an M4's Metal | passes by the device's limits: 0.0228 from the host pass for a prompt, 2e-4 a token at a time; the store skipped, a head of 16 |

**How it is kept.** A source layer has two caches of keys past the layers', a slot a
token: its rows, and their index keys. With two tokens a row the first token's slots
hold its values and its scores until the second comes, so a conversation is cut at any
token and a pair is the same bits whether its tokens came in one forward or two (both
are rounded to the cache's half floats first).

**How it is read.** The rows are picked on the device, below. A prompt's attention is
the scores in f32 over the window's keys and every slot under a mask, the sink a column
of the softmax: its working memory grows with the chunk times the context, and the plan
counts it (below). A decode step reads the window's keys and the picks alone (the
batched step, below).

**Two things the tiny model has and the real one does not.** Equal index scores: with 2
index heads a row no head matches scores exactly 0, and which of two such rows is
picked is the C++ library's partial sort in llama.cpp. `engine.HostTopK` takes the
same; a device's top-k need not, and the real model's 32 heads leave no such ties. And
a key on a half float's rounding boundary (layer 2, token 2: 1.0332031 a token at a
time, 1.0341797 in a prompt of 4, 8 or 36 tokens): compressed rows are made of what
read it and stay, so a prompt's later tokens are 1e-4 to 2.5e-3 from the host pass
where a window forgets in 4 tokens. Until that token the prompt is within 4e-6, and its
earlier tokens do not move when a later one changes.

CUDA: run on 2026-12-31, "The card, after the rows" below.

### The pick on the device (`rows/`, 2026-12-31)

An index layer's pick reads no score back: the rows' scores go to the backend's pick of
blocks wholly in a query's past (`engine.BlockPicker`, ggml's top-k), which a row of 1
or 2 tokens is, and to its mask of the picks' tokens, of which a row's slot is the
last. Candidate blocks are a max pool of the scores (`engine.MaxPooler`, new), the
newest block raised by an input of the queries' positions, and the same pick over
blocks; a row outside them scores 1e30 lower. No C was written: these are the ops
Qwen4's indexer runs on a card. A backend without them picks on the host as before.

`rows/` is `tiny/` with 24 index heads. `tiny/`'s 2 heads leave rows that score exactly
0, and which of two is picked is a sort's order: the host takes llama.cpp's
(`engine.HostTopK`), a device's top-k any, so `tiny/` is held with the picks on the
host (`qwen35.HostRowPicks`) and the device's pick on `rows/`. 24 and not 12 or 16
heads: at seed 41 those have a pick so close that keys kept as half floats take the
other row (the host pass moves 4.1 and 2.2); with 24, 0.01.

| Check | Result |
|---|---|
| The host pass on `rows/` against llama.cpp | 8.1e-6; with equal scores taken in index order, the same to 1e-4 (on `tiny/` that order is caught) |
| Every pick on the device against the host's of the same scores: 110 picks, 215 queries, a token at a time and a prompt | the same mask, slot for slot |
| A prompt's forward, graphs computed | 1 with the picks on the device, 4 on the host (one more an index layer) |
| The stack on `rows/`, ggml's CPU backend, picks on the device: a token at a time, a prompt, a prompt and a reply, three conversations in a step | within 9.4e-4 of the host pass, 9.7e-3 of llama.cpp (limits 5e-3 and 2e-2), every top token the same; it passes with the picks on the host too |
| The device pick broken 5 ways (candidate blocks ignored, the newest block not raised, one row fewer, one block fewer, the waiting token's slot read) | each caught |
| On an M4's Metal | passes: the device's picks are the host's of its own scores; read as a prompt, 2 of 554 queries take another row than the CPU, a near tie its rounding moves (the logits 0.79 away), so the test sets a device's rows as the CPU's and holds the scores they are picked by to the CPU's: within 0.022 (limit 0.03) |

### The plan: `explain` (2026-12-31)

How this model's prompt and step run is the planner's to say (`docs/planner.md`), from
the description, by the functions the stack itself runs by. `memdoorllm explain
model.gguf` now reads a GGUF.

| | The rule, read by the plan and the stack | What the plan says |
|---|---|---|
| The decode step | `qwen35.RowsBatched` (what the backend must have: `Model.RecordsAt`) and `qwen35.RowKeys` (the window and the picks) | "N rows in one step, recorded once and replayed; a row attends over K keys at any length" |
| A prompt's chunk | `qwen35.RowsPromptBytes(chunk, context)`: a layer's attention scores (heads × chunk × (window keys + every slot), 12 bytes each) and its index scores (index heads × chunk × rows, 8 bytes); `Model.PromptBytes` adds it to what the engine asks the device for (rule 19) | the largest chunk, a power of two up to the engine's 2,048, whose scores fit the room the streams leave; a note when it is smaller, or none fits |
| The lookup's table | `qwen35.HostBytes` | counted on the host, not the device |

The bytes a score are measured, not counted from the graph: a forward's layout on
ggml's CPU backend, `tiny/` (2 index heads) and `rows/` (24) telling the two kinds
apart: 10.8 and 5.3 bytes. A test holds the formula to the layout at 512 and 1,024
tokens (0.86 and 0.74 of it), and to 4 times the memory for twice the tokens. Broken
6 ways (rows not alone, either score's bytes, the index scores dropped, the window's
keys taken as the window), each is caught.

By the formula the real model's attention scores (64 heads, window 128) are 9.9 GB
for a chunk of 2,048 tokens at 4,096 of context, 1.9 GB for 512; at 32,768 of context
a chunk of 128 is 3.2 GB. A decode step holds no such scores (below); a prompt's
still does, until the masked flash attention takes a sink (`SDPAMasked` refuses one).

**Not there:** nothing of this model was measured by `analyze` (a server opens a GGUF
now, below; its loads need the card), so the streams' share and the fast paths in this
plan are Qwen4's, and the plan says so. No server reads the chunk the plan gives: it is
printed. The bytes a score were measured on the CPU backend alone.

### A server opens the GGUF (2026-12-31)

`llm.Open` takes a GGUF's file, or the directory an installed model is when it holds
one build (the first file of a split one; a `mmproj-*` file is not a build; two builds
are an error that names them). The config, the description and the weights are the
file's (`qwen35.DescribeGGUF`). The tokenizer and the chat template are the
publisher's `tokenizer.json` and `tokenizer_config.json` beside it: the file's own
tokenizer is not read, and an opening without them says so. No self-check runs: a
GGUF's conventions are its converter's, which the description reads.

| Check (`rows/` with a tokenizer of one word a token, an M4) | Result |
|---|---|
| A greedy reply of 24 tokens through `Engine.Chat` against the host pass's tokens, picked one by one | the same 24; the closest top token leads by 0.063, the stack is within 1e-3 |
| Three requests of 5, 2 and 8 tokens begun at once on 3 streams, 24 tokens each | each reply the host pass's; 23 steps held all three |
| The same with the batched step's sink removed | the three replies fail, the one alone passes: the server steps them in one forward |
| ggml's CPU backend and Metal | both pass |

This is #560's step 3 and the start of its step 4 on the tiny model. On the real
build they need the cards.

**Not done:** `memdoorllm serve` was not run on a GGUF (it serves installed models;
none in GGUF is installed here), `pull` fetches no build in GGUF, and `analyze` was not
run on one.

### The batched step (2026-12-31)

B conversations' next tokens are one forward whose nodes do not grow with B, with no
host-made value but inputs filled from the rows' positions, so it is recorded and
replayed (rules 3 and 3a). No C was written: two calls of ggml ops were added to the
backend (`engine.SlotGatherer`: a batched `get_rows` over a view of a pool, and a
rotation at given positions with given frequencies).

| Part | In a step of B rows |
|---|---|
| The window's keys, the rows, their index keys | pools, a slot a token, written at each row's position |
| A row of two tokens | every row computes the pair it would end with the slot before its own; an input says which rows keep it (odd positions), the others write their values and scores to wait |
| The pick | the index queries against a strided view of the pool's keys (`StridedScores`), the pick of blocks and the candidate blocks as in a prompt, each row's picks [B, TopK] and their mask |
| The attention | the window's W slots and the TopK picked slots gathered, W + TopK keys a row whatever the conversation's length (the real model: 128 + its `index_topk`), scores in f32, the sink a column of the softmax |

| Check (kilobyte fixtures, an M4) | Result |
|---|---|
| `rows/`, three conversations at odd and even positions, one shorter than the window, 20 steps, the CPU backend recording | 2 steps recorded, 18 replayed; within 1.0e-3 of the host pass and 7.5e-3 of llama.cpp (limits 5e-3, 2e-2), every top token the same |
| Three conversations stepped 150 tokens together (to 162), pools of 16 spare slots | 12 recorded as the pools are made again, 138 replayed; within 2.3e-3 of each conversation read as one prompt, every top token the same |
| A step's nodes, 2 and 4 conversations | 5,112 and 5,104 (a conversation at a time: 10,019 and 20,039) |
| The step broken 9 ways (the window's slots, its mask before the first token, which rows end a pair, the slot before, the picked slots, the picks' mask, a row's rotation, the sink, the index keys' slots) | each caught |
| On an M4's Metal | passes; Metal records a step and does not replay it, as for the lookup |

A step's logits are not the bits of the conversation read alone on the CPU backend:
the keys are gathered and summed in another order (1.0e-3 against 2.5e-4 from the host
pass). Rule 15's claim is per backend and to rounding here.

**Not done:** nothing was timed (CUDA ran: "The card, after the rows" below). The layer's window keeps its
keys twice (keys and values, as every rank attention's cache; the step reads the keys
alone): 2 × head bytes a token a layer to take back. A prompt's attention still holds
dense scores.

## The pass on the host

`deepseek41.Host` is the model with its weights decoded to f32 and its pass in plain
Go, one token at a time (`pass.go`): hand-written for this model, not built from a
description. It is the pass written to be read and held to llama.cpp, and what the
described forward will be held to. It is no way to serve: the
real build does not fit decoded.

It runs every kind of layer: the window, the lookup, and compressed rows with their
picks and candidate blocks (`tiny/`: 8.6e-6 from llama.cpp, above).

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
CPU's. Measured 2026-12-31 on one RTX 3090 (ggml b13070, the tests of #561):

| On the GPU | Result |
|---|---|
| A weight of each type times 1, 4, 12 and 32 rows, plain and as an expert stack (`go test ./ggml -run GGUF`, 64 products) | every one within 1% of its decoded numbers' product (limit 2%), the furthest 0.97% |
| `window/`, the stack (`TestDeepSeek41Window`) | 0.0124 to 0.015 from the host pass (the CPU's limit is 0.005), 0.0104 to 0.0174 from llama.cpp (limit 0.02); the top token the same everywhere: **fails by its CPU limit** |
| `window/` on the block store | `SetCells` refuses on CUDA: **fails** |
| `quant/`, the stack (`TestDeepSeek41OnTheBuildsWeightTypes`) | 2.6 to 2.68 from the host pass (limit 0.5), the top token other at 2 or 3 of 36; 0.28 to 0.30 when a prompt is followed by a reply: **fails** |

So each weight's product is right on the card. The three failures were explained the
same day, 2026-12-31, on an M4's Metal device, which fails the same three ways (ggml's
CPU backend passes all), and then run on an RTX 3090 (United Kingdom, $0.22/h, ggml
b13070 built with `fetch-ggml.sh --cuda`, `MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml
./qwen35 -run DeepSeek41`, twice, the same figures). **None is a wrong kernel, each is
the tiny models' own.**

| Failure | Cause | Shown by | On the RTX 3090, with the tests as they now are |
|---|---|---|---|
| `quant/`, 2.6 to 2.68 (3.35 on Metal) | picks of the random router that are near ties: block 0's token 32 takes expert 5 at 1.0695 over expert 0 at 1.0652, a device's rounding moves that score by 0.006, expert 0 is taken, and every later token reads it through the window | on Metal: prompts of 1 to 32 tokens within 0.0185 of the host pass, the 33rd brings 3.35; each stage of block 0 agrees with the CPU's until the experts; the router's logits agree at token 32 and the picks do not; with the picks set as the CPU's, 0.0185. `TopK` alone is right at 1 to 80 rows | of the 40 picks within 0.02 of the next expert, 4 were other on the card. With them set as the CPU's: **0.28 to 0.43 from the host pass** (limit 0.5; the CPU backend 0.33 to 0.35), 0.30 to 0.41 from llama.cpp: **passes** |
| the same test, 1 or 2 top tokens of 36 other | the tiny model's random head: the reference holds those tops by 0.02 to 0.23, less than the 0.28 to 0.43 the card's low-bit kernels move the logits | the margins, printed by the test | a top held by less than the limit is named and not counted, on a device (AGENTS.md rule 16) |
| `window/`, 0.0124 to 0.015 (0.0191 on Metal) | the card's f32 arithmetic is not the CPU's (cuBLAS in TF32, AGENTS.md): on the card a token at a time is 0.0124 too. On Metal it comes with several rows: a token at a time within 3.4e-5, a prompt of 9 or more 0.013 | the gap by prompt length on Metal; the test's three ways on the card | 0.0124 to 0.015, 0.0104 to 0.0174 from llama.cpp, every top token the same; the limit on a device is 0.03 (rule 15): **passes** |
| `window/` on the block store, refused | the tiny model's head is 16 wide, and ggml-cuda compiles its attention for heads of 40, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512 and 576 (`fattn.cu`, b13070); Metal has none for 16 either | `ReadsCells` asks the device for that kernel | skipped with that reason. The real model's 64 query heads on one key head of 512 (`TestDeepSeek41sHeadReadsAStore`): **the card has the kernel** |

On the box's CPU backend the four tests pass as before, the store included, and the 64
products of `go test ./ggml -run GGUF` pass on the card again.

Left: the store itself has not run on a card, only been asked for: a tiny model with a
head of 64 would run it (its reference is `reference.sh`'s to make again). Picks and
tops with a margin in `gen_fixture.py`, so no test sets or excuses any. The products'
rows stop at 32: 33, 40 and 64 were run on Metal only.

### The card, after the rows (2026-12-31)

One RTX 3090 Ti (24 GB, $0.251/h, driver 525.78), main at 09ee42c, b13070 built with
`fetch-ggml.sh --cuda`, `MEMDOORLLM_GGML_DEVICE=gpu`. `go test -tags ggml ./qwen35 -run
TestDeepSeek41` (21 tests), `. -run TestAServer` and the masks' and strided views'
tests in `./ggml`: **all pass**, none changed for the card.

| On the card | Result |
|---|---|
| The lookup (`engram/`), alone, as a prompt, 3 conversations in a step | within 1.1e-3 of the host pass, 9.8e-3 of llama.cpp; the recorded step: 2 recorded, 18 replayed, 172 reads of the table |
| Compressed rows (`tiny/`), picked on the host | within 3.2e-4 of the host pass, 5.5e-3 of llama.cpp |
| Rows picked on the device (`rows/`) | within 1.6e-3 and 9.9e-3; 110 picks of 215 queries the host's; a prompt in 1 graph against 4 |
| 3 conversations in one recorded step (`rows/`) | 2 recorded, 18 replayed, within 1.1e-5 of the host pass |
| 150 steps of 3 conversations to 162 tokens | 12 recorded, 138 replayed; within 4.3e-3 of each read as one prompt (the CPU: 2.3e-3), no top token other |
| A step's nodes for 2 and 4 conversations | 5,104 and 5,104 (alone: 10,004 and 20,011) |
| A prompt's layout against the plan's bytes | 0.87, 0.86 (`tiny/`), 0.74, 0.74 (`rows/`): the CPU's shares |
| A server on the GGUF: a greedy reply of 24 tokens; three replies together | the host pass's tokens; 23 steps held all three |

No top token differs from llama.cpp's in any row. **Not run:** the real build,
`analyze`, anything timed. Whether the store tests ran the store on this card or fell
back was not read.

What the reference settled, that the source alone left open: the rotation pairs each
value with the one after it, not with the one half a head away.

### The real build on two cards (2026-12-31 and 2027-01-01)

Two RTX PRO 6000 Blackwell Max-Q (96 GB each), 251 GB of host memory, rented and set up by
`gpudoor up --offer ... --gpus 2 --onstart examples/deepseek-v41-flash.sh` (gpudoor #143):
300.5 GB fetched in 17 minutes. `MEMDOORLLM_GGML_DEVICES=2`, `MEMDOORLLM_PLAN_STATS=0`.

| | Result | Finding |
|---|---|---|
| Loads | 165.3 GB on the devices, the table on the host, ~4 minutes | 480 |
| Right replies, repeated requests, three turns, four at once | after #584 | 480 |
| The table in the host's memory at load | one stream 12-14 -> 25.5 tok/s | 481 |
| ggml's ops for the Sinkhorn streams, the grouped output, the clamp; one batch | one stream 25 -> 57 tok/s, four 50 -> 128 | 482 |
| llama.cpp on the same box | ahead in every cell: 64.8 and 143.2 tok/s, a 2,262-token prompt in 2.64 s against 3.37 | 483 |
| A prompt's rank attention as flash attention, rows picked by index, the window's mask made once | first token 1.69, 7.26, 18.1 s at 2.5k, 10k, 30k tokens; llama.cpp 2.94, 8.85, 22.3 s | 487 |
| The step's attention as one op, the head on the last card, direct copies between cards | one stream 64.3 -> 69.1 tok/s; llama.cpp 76-78 | 488 |
| 2, 4, 8 streams | 115, 119-126, 163 tok/s; llama.cpp 130, 197-204, 272 | 488 |
| A repeated 10k prompt | 7.36 s, then 0.11 and 0.10 s (llama.cpp 0.04 s): cut back and reused since #598 | 489, 492 |
| The store of cells on two devices (`MEMDOORLLM_CELLS=auto`) | tiny models on two CPU devices. On the cards it takes card 1 whole and a batched step of compressed rows fails (`rows.go:820`): opt-in | 490, 492 |
| The Sinkhorn mixer's f32 products of 4 to 8 rows by ggml-cuda's vector kernel, not cuBLAS without TF32 | 4 streams 122-126 -> 165-171 tok/s, 8 streams 163-167 -> 231-245; llama.cpp 197-204 and 272 | 491 |
| A step's rows rotated where they lie, no slice nobody reads, a pool's write without a copy | the tiny step of 4 conversations: 178 -> 135 copies; not run on the cards | 493 |

**Open, by what it costs against llama.cpp:**

1. Several streams: 84% of llama.cpp at 4 and 87% at 8 (finding 491). The cards are as
   busy as llama.cpp's, 22.3 ms of a step against 18.8. By exclusive time on steps of 4
   rows (finding 494), ms a step: the mixer's f32 products 1.6 against 0.7, row copies
   0.7 against 0, the experts 6.9 in 121 kernels against 6.4 in 81
   (`MEMDOORLLM_GGML_GLU_FUSE=1` builds llama.cpp's nodes, which ggml-cuda fuses; not run
   on the cards), the window's keys
   cast and gathered 0.9 against 0.1 (`MEMDOORLLM_STEP_HALF_KEYS=1` gathers them in f16,
   not run on the cards), rms norms 1.3 against 0.9 (the mixer's norm by ones; now the
   norm alone, not run on the cards), flash attention's fixup 0.2 against 0. The
   quantized vector products are llama.cpp's; `MEMDOORLLM_JOIN_INPUTS=1` joins those of
   one input, to measure. When replies end and others begin the cards idle
   (a buffer allocated for each layer's cache): it delays first tokens, not the rate.
   The store of cells does not yet run this model's batched step: on it each
   conversation steps by itself (#603).
2. One stream: 67.5 against 76. 0.9 ms between steps (the n-gram table is read on the host)
   and 1.1 ms of kernels not attributed.
3. Four 64k-token prompts at once end the server, card 1 out of memory (#600).
4. `analyze` with several streams (#597), not run on the cards.
5. The drift on these cards and the `0, 10` reply (finding 484).
