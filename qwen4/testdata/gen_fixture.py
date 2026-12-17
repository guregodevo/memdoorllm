"""Builds the tiny Qwen4 models memdoorllm's port is checked against.

Run with the mlx-lm that has models/qwen4_exp, here at commit
c99e51b51c2914022b053df4c9dab71de7cfe123 with mlx 0.32.5:

    pip install "git+https://github.com/ml-explore/mlx-lm.git@c99e51b51c2914022b053df4c9dab71de7cfe123"
    python gen_fixture.py

Writes, for each of f32 and bf16, a model directory (config.json,
model.safetensors, in the layout of the published MLX conversions: affine
4-bit projections, experts and n-gram tables, the router in floats) and
expected.safetensors: a token row, the logits of one full forward pass, the
streams after every layer, and a greedy continuation of the first tokens.

The token row is longer than the indexer's budget (16), so the full
attention layers read picked blocks of keys from token 17 on.
"""

import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm.models import qwen4_exp
from mlx_lm.utils import quantize_model

TEXT = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 64,
    "num_hidden_layers": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.5, "rope_type": "default"},
    "eos_token_id": 120,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "full_attention_interval": 4,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "hc_count": 4,
    "hc_lowrank": 64,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 1000,
    "ple_embed_dim": 256,
    "ple_layer_ids": [2],
    "ple_conv_kernel_size": 4,
    "output_gate_type": "sigmoid",
    "hidden_act": "silu",
    "tie_word_embeddings": False,
}
CONFIG = {
    "model_type": "qwen4_moe",
    "eos_token_id": [121, 120],
    "tie_word_embeddings": False,
    "text_config": TEXT,
}
PROMPT, GREEDY = 8, 40
# 120 (the end of sequence) is in the row: the n-grams do not read past it.
TOKENS = [5, 17, 3, 99, 42, 7, 7, 64, 110, 1, 28, 56, 91, 12, 0, 33, 75, 118, 2, 60,
          9, 120, 44, 44, 13, 87, 101, 6, 31, 77, 5, 17, 3, 58, 23, 119, 80, 15, 66, 4,
          92, 38, 71, 10, 27, 114, 49, 8]


def build(dtype) -> qwen4_exp.Model:
    mx.random.seed(0)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(CONFIG))
    weights = []
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(("norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
                       "q_layernorm.weight", "k_layernorm.weight")):
            v = 1 + 0.1 * mx.random.normal(v.shape)
        elif k.endswith(("A_log", "dt_bias")):
            v = 0.5 * mx.random.normal(v.shape)
        else:
            fan_in = v.shape[-1] if v.ndim > 1 else 16
            if k.endswith("conv1d.weight"):
                fan_in = v.shape[1]
            v = mx.random.normal(v.shape) * fan_in**-0.5
        weights.append((k, v.astype(dtype)))
    model.update(tree_unflatten(weights))
    quantize_model(model, {}, 64, 4, quant_predicate=model.quant_predicate)
    mx.eval(model.parameters())
    return model


def streams(model, tokens):
    """The streams after the embedding and after every layer, and the logits."""
    core = model.model
    out = {}
    h = core.embed_tokens(tokens)
    out["embed"] = h
    h = mx.tile(h, (1, 1, core.hc))
    for i, layer in enumerate(core.layers):
        h = layer(h, mask="causal", conv_mask=None, cache=None, ids=tokens)
        out[f"layer.{i:02d}"] = h
    out["mixed"] = core.hyper_connection_mixer(h)
    return out


def main() -> None:
    here = Path(__file__).parent
    for name, dtype in (("f32", mx.float32), ("bf16", mx.bfloat16)):
        model = build(dtype)
        out = here / f"tiny-{name}"
        out.mkdir(exist_ok=True)
        config = {**CONFIG, "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}
        (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        mx.save_safetensors(str(out / "model.safetensors"), dict(tree_flatten(model.parameters())))

        tokens = mx.array([TOKENS])
        expected = {"tokens": tokens[0].astype(mx.int32)}
        for k, v in streams(model, tokens).items():
            expected[k] = v[0].astype(mx.float32)
        expected["logits"] = model(tokens)[0].astype(mx.float32)

        # A greedy continuation of the first tokens, one token a step on the
        # caches, past the indexer's budget.
        cache = model.make_cache()
        logits = model(tokens[:, :PROMPT], cache=cache)
        tok = mx.argmax(logits[:, -1], axis=-1)
        greedy, steps = [], []
        for _ in range(GREEDY):
            greedy.append(tok.item())
            logits = model(tok[:, None], cache=cache)
            steps.append(logits[0, -1].astype(mx.float32))
            tok = mx.argmax(logits[:, -1], axis=-1)
        expected["greedy"] = mx.array(greedy, dtype=mx.int32)
        expected["greedy_logits"] = mx.stack(steps)
        mx.save_safetensors(str(out / "expected.safetensors"), expected)
        print(name, expected["logits"].shape, greedy)


if __name__ == "__main__":
    main()
