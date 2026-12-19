#!/usr/bin/env python3
"""recorded_nll.py CHECKPOINT OUT.json NAME=PERPLEXITY...: a MEMDOORLLM_REF_NLL file without vLLM, from the perplexities
vllm_nll.py printed for its texts on an earlier host (docs/performance.md keeps them): the same texts, tokenized the
same way, each scored token given its text's perplexity, so TestADescribedModelReadsTextsAsVLLM holds a model on
another card to vLLM's figures, and its JIT's steps to ggml's. Only the texts named are written. Needs transformers and
jinja2, not vllm. A reference tool for a GPU host, not part of memdoorllm."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texts import TEXTS, encode  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(sys.argv[1])
ppl = dict((k, float(v)) for k, v in (a.split("=", 1) for a in sys.argv[3:]))
unknown = set(ppl) - set(TEXTS)
if unknown:
    sys.exit(f"no text {sorted(unknown)}: the texts are {sorted(TEXTS)}")
out = []
for name, text in TEXTS.items():
    if name not in ppl:
        continue
    ids, from_ = encode(tok, text)
    lp = -math.log(ppl[name])
    out.append({"name": name, "ids": ids, "from": from_, "logprobs": [None if i < max(from_, 1) else lp for i in range(len(ids))]})
    print(f"{name}: {len(ids)} tokens, vLLM's recorded perplexity {ppl[name]}")
json.dump(out, open(sys.argv[2], "w"))
