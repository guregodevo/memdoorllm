#!/usr/bin/env python3
"""mlx_logits.py REPO OUT.safetensors [PROMPT_FILE...]: MLX's logits of every position of each prompt, for
TestADescribedModelsReadingsAgainstAReference (MEMDOORLLM_REF_LOGITS). A prompt file's text is tokenized as it is,
special tokens included ("<bos>…"); with none given, the chat template's opening of a user's message around three
texts. MLX_F32=1 runs the unquantized weights and the activations in f32 (MLX runs them in the checkpoint's bf16): a
reference whose own rounding is below a 4-bit forward's. A reference tool for a GPU host, not part of memdoorllm: it
needs mlx and mlx-lm."""
import os
import sys
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

model, tok = load(sys.argv[1])
if os.environ.get("MLX_F32") == "1":
    model.set_dtype(mx.float32)
if len(sys.argv) > 3:
    texts = [open(p).read() for p in sys.argv[3:]]
else:
    mark = "⁣MARK⁣"
    full = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False, add_generation_prompt=False)
    opening = full[:full.index(mark)]
    texts = [opening + t for t in (
        "The river rises in the hills to the north of the town and runs south through farmland for about forty miles "
        "before it reaches the sea. In the spring the water is high and fast, and the old stone bridge near the market "
        "has been closed more than once when the current carried branches against its arches.",
        "Write a Python function that returns the n-th Fibonacci number, iteratively, with a docstring.",
        "Remember this: the secret code word is MARMALADE. Now, what is the capital of France? Answer in one sentence, "
        "then repeat the code word.")]
out = {}
for i, t in enumerate(texts):
    ids = tok._tokenizer.encode(t, add_special_tokens=False)
    # With its cache: Gemma 3n's shared layers read their source's keys and values only through it.
    logits = model(mx.array([ids]), cache=make_prompt_cache(model))[0].astype(mx.float32)
    out[f"ids{i}"] = mx.array(ids, dtype=mx.int32)
    out[f"logits{i}"] = logits
    print(f"prompt {i}: {len(ids)} tokens")
mx.save_safetensors(sys.argv[2], out)
