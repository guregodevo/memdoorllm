#!/usr/bin/env python3
"""deepseek41/testdata/gen_fixture.py GGUF_PY OUT.gguf [window | lookup LIBGGML_BASE | quant LIBGGML_BASE [decoded]]

Writes a tiny model of DeepSeek V4.1 Flash's architecture ("deepseek41") as a
GGUF: every kind of layer the real one has (window only, compressed rows of
two tokens and of one, layers that make rows, layers that only pick them, a
candidate-block layer, two lookup layers), every tensor under the name and
shape llama.cpp reads, all f32, from a fixed seed. Its metadata keys are the
real build's (unsloth/DeepSeek-V4.1-Flash-1214-GGUF, read 2026-12-30), with
small values. GGUF_PY is llama.cpp's gguf-py directory at the pinned tag
(ggml/third_party/build-*/llama.cpp-*/gguf-py after scripts/fetch-ggml.sh).
reference.sh runs this.

With "window", the model is the same sizes with every layer of ratio 0 and no
lookup: the streams, the attention over the window, the experts and the head,
and nothing else. The pass is written in that order, and held to each.

With "lookup", the model is the window's with the two lookup layers and
nothing else new: the hash of a token and the three before it, the rows of
the one table, their projection and the gate on each stream. Its table is as
the real build's: rows of 256 values in Q5_K, quantized by ggml (LIBGGML_BASE
is its libggml-base.so). One token of tokens.txt is folded to no id (-1 in
the token map), which stops the n-grams that reach it.

With "quant", the model is window-only layers again, wide enough (256) for
the 256-value weight types, its weights stored in the types the real build
(UD-IQ2_XXS) stores them in: the experts in IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS and Q2_K, the projections in Q8_0, the head in Q6_K, the rest f32.
ggml quantizes them (LIBGGML_BASE is its libggml-base.so). With "decoded",
the same quantized weights are written decoded to f32: the same model, with
no quantized kernel between it and the logits.

The sizes are chosen so that tokens.txt (36 tokens) passes the window
(4), the rows a query may read (3), the candidate blocks (3 of 2 rows) and
YaRN's original context (16).
"""
import struct
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import gguf  # noqa: E402

A = "deepseek41"
VOCAB, D, HC = 40, 32, 4
HEADS, HD, ROT = 4, 16, 8
QR, GROUPS, OR = 12, 2, 6
IH, ID, TOPK = 2, 12, 3
E, EK, FF = 6, 2, 24
RATIOS = [0, 2, 2, 1, 1, 1]
KV_SRC, IDX_SRC = [1, 3], [1, 3, 5]
CAND_SRC, CAND_BLOCKS, CAND_BS = 3, 3, 2
PLE_LAYERS, NGRAM, PER, PD = [1, 4], 4, 2, 4
PRIMES = [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
if sys.argv[3:] == ["window"]:
    RATIOS, KV_SRC, IDX_SRC, CAND_SRC, PLE_LAYERS = [0] * 6, [], [], -1, []
if sys.argv[3:] == ["rows"]:
    # The whole model with 24 index heads: with 2 a row no head matches
    # scores exactly 0, and which of two such rows is picked is a sort's
    # order, not the model's. A device's pick is held to this one. 24 and
    # not 12 or 16: those have a pick so close that keys kept as half
    # floats take the other row (the logits 4.1 and 2.2 away); with 8, 24
    # or 32 heads half floats move the logits 0.01.
    IH = 24
LOOKUP = sys.argv[3:4] == ["lookup"]
if LOOKUP:
    RATIOS, KV_SRC, IDX_SRC, CAND_SRC, PD = [0] * 6, [], [], -1, 256
QUANT = sys.argv[3:4] == ["quant"]
DECODED = sys.argv[5:6] == ["decoded"]
# A layer's experts' types (gate and up, down), as the real build mixes them.
EXPERT_TYPES = [("IQ1_S", "Q2_K"), ("IQ2_XXS", "IQ2_XS"), ("IQ2_S", "IQ3_XXS")]
if QUANT:
    RATIOS, KV_SRC, IDX_SRC, CAND_SRC, PLE_LAYERS = [0] * 3, [], [], -1, []
    D, FF, QR, OR = 256, 256, 32, 16
L = len(RATIOS)
MIX = (2 + HC) * HC

rng = np.random.default_rng(41)


class Writer(gguf.GGUFWriter):
    """GGUFWriter, and an array of no elements, which the format has and gguf-py refuses."""

    def _pack_val(self, val, vtype, add_vtype, sub_type=None):
        if vtype == gguf.GGUFValueType.ARRAY and len(val) == 0 and sub_type is not None:
            head = struct.pack("<I", vtype) if add_vtype else b""
            return head + struct.pack("<IQ", sub_type, 0)
        return super()._pack_val(val, vtype, add_vtype, sub_type=sub_type)


w = Writer(sys.argv[2], A)


def lin(out, inp, gain=1.0):
    return (rng.standard_normal((out, inp)) * gain / np.sqrt(inp)).astype(np.float32)


def norm(n):
    return (1 + 0.2 * rng.standard_normal(n)).astype(np.float32)


def quantized(a, typ):
    """a's rows in a ggml type, by ggml; then, for "decoded", back to f32."""
    import ctypes
    lib = ctypes.CDLL(sys.argv[4])
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    qt = gguf.GGMLQuantizationType[typ]
    block, size = gguf.GGML_QUANT_SIZES[qt]
    a = np.ascontiguousarray(a, dtype=np.float32)
    per_row = a.shape[-1]
    assert per_row % block == 0, (typ, a.shape)
    out = np.zeros(a.size // block * size, dtype=np.uint8)
    # The 1- and 2-bit types ask for an importance of each value of a row: all 1.
    ones = np.ones(per_row, dtype=np.float32)
    n = lib.ggml_quantize_chunk(int(qt), a.ctypes.data, out.ctypes.data, 0, a.size // per_row, per_row, ones.ctypes.data)
    assert n == out.size, (typ, n, out.size)
    return out.reshape(*a.shape[:-1], per_row // block * size), qt


def put(name, a, typ=None):
    """A tensor, in a ggml type when the model is the quantized one."""
    if not QUANT or typ is None:
        w.add_tensor(name, a)
        return
    raw, qt = quantized(a, typ)
    if DECODED:
        w.add_tensor(name, gguf.quants.dequantize(raw, qt).reshape(a.shape).astype(np.float32))
    else:
        w.add_tensor(name, raw, raw_dtype=qt)


def arr(key, vals, typ):
    """An array with the element type the real build stores it with."""
    w.add_key_value(key, list(vals), gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType[typ])


w.add_name("deepseek41-tiny")
w.add_uint32(f"{A}.block_count", L)
w.add_uint32(f"{A}.context_length", 256)
w.add_uint32(f"{A}.embedding_length", D)
w.add_uint32(f"{A}.embedding_length_out", D * HC)
w.add_uint32(f"{A}.vocab_size", VOCAB)
w.add_uint32(f"{A}.attention.head_count", HEADS)
w.add_uint32(f"{A}.attention.head_count_kv", 1)
w.add_uint32(f"{A}.attention.key_length", HD)
w.add_uint32(f"{A}.attention.value_length", HD)
w.add_uint32(f"{A}.attention.q_lora_rank", QR)
w.add_uint32(f"{A}.attention.sliding_window", 4)
w.add_float32(f"{A}.attention.layer_norm_rms_epsilon", 1e-20)
w.add_uint32(f"{A}.attention.output_group_count", GROUPS)
w.add_uint32(f"{A}.attention.output_lora_rank", OR)
arr(f"{A}.attention.compress_ratios", RATIOS, "INT32")
w.add_float32(f"{A}.attention.compress_rope_freq_base", 160000.0)
arr(f"{A}.attention.kv_source_layers", KV_SRC, "UINT32")
w.add_uint32(f"{A}.attention.indexer.head_count", IH)
w.add_uint32(f"{A}.attention.indexer.key_length", ID)
w.add_uint32(f"{A}.attention.indexer.top_k", TOPK)
arr(f"{A}.attention.indexer.source_layers", IDX_SRC, "UINT32")
if CAND_SRC >= 0:
    w.add_int32(f"{A}.attention.indexer.candidate_source_layer", CAND_SRC)
    w.add_uint32(f"{A}.attention.indexer.candidate_top_k_blocks", CAND_BLOCKS)
    w.add_uint32(f"{A}.attention.indexer.candidate_block_size", CAND_BS)
w.add_uint32(f"{A}.rope.dimension_count", ROT)
w.add_float32(f"{A}.rope.freq_base", 10000.0)
w.add_string(f"{A}.rope.scaling.type", "yarn")
w.add_float32(f"{A}.rope.scaling.factor", 16.0)
w.add_uint32(f"{A}.rope.scaling.original_context_length", 16)
w.add_float32(f"{A}.rope.scaling.yarn_beta_fast", 32.0)
w.add_float32(f"{A}.rope.scaling.yarn_beta_slow", 1.0)
w.add_uint32(f"{A}.expert_count", E)
w.add_uint32(f"{A}.expert_used_count", EK)
w.add_uint32(f"{A}.expert_gating_func", 4)
w.add_uint32(f"{A}.expert_feed_forward_length", FF)
w.add_uint32(f"{A}.expert_shared_count", 1)
w.add_float32(f"{A}.expert_weights_scale", 1.5)
w.add_bool(f"{A}.expert_weights_norm", True)
# Low enough that the tiny model's activations reach them (the real build's are 10).
arr(f"{A}.swiglu_clamp_exp", [1.5] * L, "FLOAT32")
arr(f"{A}.swiglu_clamp_shexp", [1.0] * L, "FLOAT32")
w.add_uint32(f"{A}.hyper_connection.count", HC)
w.add_uint32(f"{A}.hyper_connection.sinkhorn_iterations", 20)
w.add_float32(f"{A}.hyper_connection.epsilon", 1e-6)
w.add_uint32(f"{A}.hash_layer_count", 0)
if PLE_LAYERS:
    arr(f"{A}.ple.layers", PLE_LAYERS, "UINT32")
    w.add_uint32(f"{A}.ple.ngram_size", NGRAM)
    w.add_uint32(f"{A}.ple.heads_per_ngram", PER)
    w.add_uint32(f"{A}.embedding_length_per_layer_input", PD)
    arr(f"{A}.ple.layer_multipliers",
        [76632096046245, 4839876093313, 35959672319349, 73987337458391,
         67716810739261, 51510806800915, 30921347202721, 82619226485591], "UINT64")
    arr(f"{A}.ple.head_offsets", [sum(PRIMES[:i]) for i in range(len(PRIMES))], "UINT64")
    arr(f"{A}.ple.head_vocab_sizes", PRIMES, "UINT64")
    w.add_uint32(f"{A}.engram.pad_token_id", 2)
    w.add_uint32(f"{A}.engram.compressed_vocab_size", 23)
    # In the lookup's model token 30 has no id: the n-grams reaching it stop there.
    arr(f"{A}.engram.token_map", [-1 if LOOKUP and t == 30 else t % 23 for t in range(VOCAB)], "INT32")
w.add_string("tokenizer.ggml.model", "no_vocab")

put("token_embd.weight", lin(VOCAB, D, np.sqrt(D)), "Q8_0")
w.add_tensor("output_norm.weight", norm(D))
put("output.weight", lin(VOCAB, D, 3.0), "Q6_K")
table = rng.standard_normal((sum(PRIMES), PD)).astype(np.float32)
if LOOKUP:
    raw, qt = quantized(table, "Q5_K")
    w.add_tensor("per_layer_token_embd.weight", raw, raw_dtype=qt)
elif PLE_LAYERS:
    w.add_tensor("per_layer_token_embd.weight", table)

n_cols = (NGRAM - 1) * PER
for i in range(L):
    b = f"blk.{i}."
    t = lambda name, a, typ=None: put(b + name, a, typ)  # noqa: E731
    gate_up, down = EXPERT_TYPES[i % len(EXPERT_TYPES)]
    t("attn_norm.weight", norm(D))
    t("attn_sinks.weight", rng.standard_normal(HEADS).astype(np.float32))
    t("attn_q_a.weight", lin(QR, D), "Q8_0")
    t("attn_q_a_norm.weight", norm(QR))
    t("attn_q_b.weight", lin(HEADS * HD, QR, 2.0), "Q8_0")
    t("attn_kv.weight", lin(HD, D), "Q8_0")
    t("attn_kv_a_norm.weight", norm(HD))
    # each group's heads to its rank, the groups' rows one after another
    t("attn_output_a.weight", lin(OR * GROUPS, HEADS * HD // GROUPS), "Q8_0")
    t("attn_output_b.weight", lin(D, OR * GROUPS), "Q8_0")
    for blk in ("attn", "ffn"):
        t(f"hc_{blk}_fn.weight", lin(MIX, D * HC, 2.0))
        t(f"hc_{blk}_base.weight", rng.standard_normal(MIX).astype(np.float32))
        t(f"hc_{blk}_scale.weight", (0.5 + rng.random(3)).astype(np.float32))
    if i in KV_SRC:
        t("attn_compressor_kv.weight", lin(HD, D))
        t("attn_compressor_norm.weight", norm(HD))
        if RATIOS[i] > 1:
            t("attn_compressor_gate.weight", lin(HD, D, 3.0))
        t("indexer.attn_k.weight", lin(ID, HD))
        t("indexer.k_norm.weight", norm(ID))
    if i in IDX_SRC:
        t("indexer.attn_q_b.weight", lin(IH * ID, QR, 2.0))
        t("indexer.proj.weight", lin(IH, D, 2.0))
    if i in PLE_LAYERS:
        t("engram_kv.weight", lin(D * (HC + 1), n_cols * PD))
        t("engram_gate.weight", (rng.standard_normal((HC, D)) * 3).astype(np.float32))
    t("ffn_norm.weight", norm(D))
    t("ffn_gate_inp.weight", lin(E, D, 2.0))
    t("exp_probs_b.bias", (0.3 * rng.standard_normal(E)).astype(np.float32))
    t("ffn_gate_exps.weight", (rng.standard_normal((E, FF, D)) / np.sqrt(D)).astype(np.float32), gate_up)
    t("ffn_up_exps.weight", (rng.standard_normal((E, FF, D)) / np.sqrt(D)).astype(np.float32), gate_up)
    t("ffn_down_exps.weight", (rng.standard_normal((E, D, FF)) / np.sqrt(FF)).astype(np.float32), down)
    t("ffn_gate_shexp.weight", lin(FF, D), "Q8_0")
    t("ffn_up_shexp.weight", lin(FF, D), "Q8_0")
    t("ffn_down_shexp.weight", lin(D, FF), "Q8_0")

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
