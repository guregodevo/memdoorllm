#!/usr/bin/env python3
"""mlx_hidden.py REPO OUT.safetensors: MLX's residual stream after each decoder layer over one prompt (the chat
template's opening of a user's message and a short text), for TestADescribedModelsLayersAgainstAReference
(MEMDOORLLM_REF_HIDDEN): ids, and h0, h1, … of [tokens, hidden] in f32. MLX_F32=1 as in mlx_logits.py. A reference
tool for a GPU host, not part of memdoorllm: it needs mlx and mlx-lm."""
import os
import sys
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

model, tok = load(sys.argv[1])
if os.environ.get("MLX_F32") == "1":
    model.set_dtype(mx.float32)
mark = "⁣MARK⁣"
full = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False, add_generation_prompt=False)
text = full[:full.index(mark)] + ("The river rises in the hills to the north of the town and runs south through farmland "
                                  "for about forty miles before it reaches the sea.")
ids = tok._tokenizer.encode(text, add_special_tokens=False)

# The decoder layers: the longest list of modules of one class.
best = []
for _, m in model.named_modules():
    for v in m.values():  # an mlx Module is a dict of its children
        if isinstance(v, list) and v and isinstance(v[0], nn.Module) and all(type(x) is type(v[0]) for x in v) and len(v) > len(best):
            best = v
layers = best
seen = []
cls = type(layers[0])
call = cls.__call__
def record(self, *a, **k):
    out = call(self, *a, **k)
    i = next(j for j, l in enumerate(layers) if l is self)  # by identity: == compares a Module's arrays
    seen.append((i, out[0] if isinstance(out, tuple) else out))
    return out
cls.__call__ = record
model(mx.array([ids]), cache=make_prompt_cache(model))
out = {"ids": mx.array(ids, dtype=mx.int32)}
for i, h in seen:
    out[f"h{i}"] = h.reshape(-1, h.shape[-1]).astype(mx.float32)
mx.save_safetensors(sys.argv[2], out)
print(f"{len(ids)} tokens, {len(seen)} layers of {len(layers)}")
