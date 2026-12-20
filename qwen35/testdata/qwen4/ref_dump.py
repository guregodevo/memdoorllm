"""The reference on a published checkpoint: the streams after each layer and
the logits of one prompt, for TestLiveMatchesTheReference.

    python ref_dump.py MODEL_DIR OUT.safetensors

mlx-lm at c99e51b51c2914022b053df4c9dab71de7cfe123 (mlx_lm/models/qwen4_exp).
"""
import sys

import mlx.core as mx
from pathlib import Path

from mlx_lm.models import qwen4_exp
from mlx_lm.utils import load_model, load_tokenizer

path, out = sys.argv[1], sys.argv[2]
# mlx-lm does not find qwen4_exp by the checkpoint's model_type (qwen4_moe).
model, _ = load_model(Path(path), get_model_classes=lambda config: (qwen4_exp.Model, qwen4_exp.ModelArgs))
tok = load_tokenizer(Path(path))
print("device", mx.default_device(), file=sys.stderr)
core = model.model
text = (
    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
    "Write a Python function that returns the n-th Fibonacci number.<|im_end|>\n"
    "<|im_start|>assistant\n<think></think>Here is a simple iterative version:\n\n"
    "```python\ndef fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n"
)
ids = tok.encode(text, add_special_tokens=False)
tokens = mx.array([ids])
exp = {"tokens": tokens[0].astype(mx.int32)}
h = core.embed_tokens(tokens)
exp["embed"] = h[0].astype(mx.float32)
h = mx.tile(h, (1, 1, core.hc))
for i, layer in enumerate(core.layers):
    h = layer(h, mask="causal", conv_mask=None, cache=None, ids=tokens)
    mx.eval(h)
    exp[f"layer.{i:02d}"] = h[0].astype(mx.float32)
exp["mixed"] = core.hyper_connection_mixer(h)[0].astype(mx.float32)
logits = model(tokens)[0].astype(mx.float32)
exp["logits"] = logits
mx.save_safetensors(out, exp)
top = mx.argmax(logits, axis=-1).tolist()
print(len(ids), "tokens; the reference's next token after each of the last 12:", repr(tok.decode(top[-12:])))
