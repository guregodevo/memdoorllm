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

TEXTS = {
    "prose": "The river rises in the hills to the north of the town and runs south through farmland for about forty "
             "miles before it reaches the sea. In the spring the water is high and fast, and the old stone bridge near "
             "the market has been closed more than once when the current carried branches against its arches. Most of "
             "the year, though, the river is calm. Children fish from the banks in the summer, and in the autumn the "
             "fields on either side are full of people bringing in the harvest.",
    "code": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number, iteratively.\"\"\"\n    a, b = 0, 1\n"
            "    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n\ndef is_prime(n):\n"
            "    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n"
            "            return False\n    return True\n",
    "facts": "Water boils at 100 degrees Celsius at sea level. The Earth orbits the Sun once a year, and the Moon "
             "orbits the Earth about once a month. Paris is the capital of France, Berlin the capital of Germany, and "
             "Madrid the capital of Spain. A triangle's angles add up to 180 degrees.",
    "long": " ".join(f"Paragraph {i}: the river rises in the hills north of town {i} and runs south for {i + 40} miles "
                     "through farmland, past a stone bridge and a market held every Saturday." for i in range(30)),
}

kw = {"max_model_len": 4096, "enforce_eager": True, "gpu_memory_utilization": 0.9}
for a in sys.argv[3:]:
    k, v = a.split("=", 1)
    kw[k] = int(v) if v.isdigit() else float(v) if v.replace(".", "", 1).isdigit() else v
llm = LLM(model=sys.argv[1], **kw)
tok = llm.get_tokenizer()
mark = "⁣MARK⁣"
full = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False, add_generation_prompt=False)
opening = full[:full.index(mark)]
out = []
for name, text in TEXTS.items():
    ids = tok.encode(opening + text, add_special_tokens=False)
    from_ = len(tok.encode(opening, add_special_tokens=False))
    res = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=1, prompt_logprobs=0))[0]
    # prompt_logprobs[i] holds token i's own log-probability (and none of the first token's).
    lps = [None] + [res.prompt_logprobs[i][ids[i]].logprob for i in range(1, len(ids))]
    out.append({"name": name, "ids": ids, "from": from_, "logprobs": lps})
    scored = [-lp for lp in lps[max(from_, 1):]]
    print(f"{name}: {len(ids)} tokens, vLLM perplexity {math.exp(sum(scored) / len(scored)):.4f}")
json.dump(out, open(sys.argv[2], "w"))
