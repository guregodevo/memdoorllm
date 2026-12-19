#!/usr/bin/env python3
"""vllm_nll.py CHECKPOINT OUT.json [vLLM engine args as key=value...]: vLLM's log-probability of each token of a few
texts after the first, for TestADescribedModelReadsTextsAsVLLM (MEMDOORLLM_REF_NLL). Each text is tokenized by vLLM's
tokenizer as the chat template opens a user's message around it, and its ids are written with the log-probabilities,
so memdoorllm reads the same ids. The checkpoint may be another quantization of the model than memdoorllm's: the
perplexities then differ by the two quantizations' error. A reference tool for a GPU host, not part of memdoorllm: it
needs vllm."""
import json
import math
import sys

from vllm import LLM, SamplingParams

from texts import TEXTS, encode

kw = {"max_model_len": 4096, "enforce_eager": True, "gpu_memory_utilization": 0.9}
for a in sys.argv[3:]:
    k, v = a.split("=", 1)
    kw[k] = int(v) if v.isdigit() else float(v) if v.replace(".", "", 1).isdigit() else v
llm = LLM(model=sys.argv[1], **kw)
tok = llm.get_tokenizer()
out = []
for name, text in TEXTS.items():
    ids, from_ = encode(tok, text)
    res = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, prompt_logprobs=0))[0]
    # prompt_logprobs[i] holds token i's own log-probability (and none of the first token's).
    lps = [None] + [res.prompt_logprobs[i][ids[i]].logprob for i in range(1, len(ids))]
    out.append({"name": name, "ids": ids, "from": from_, "logprobs": lps})
    scored = [-lp for lp in lps[max(from_, 1):]]
    print(f"{name}: {len(ids)} tokens, vLLM perplexity {math.exp(sum(scored) / len(scored)):.4f}")
json.dump(out, open(sys.argv[2], "w"))
