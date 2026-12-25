#!/usr/bin/env python3
"""long_replies.py BASE_URL MODEL OUT_DIR PROMPT.txt...: long sampled replies from any OpenAI-compatible server, all sent at once
and each written to OUT_DIR as it arrives, so a host that goes away loses nothing. loop_ratio.py then reads them. Every
engine compared gets the same prompts, seeds and sampling. Options (key=value, before or after): seeds=4 tokens=70000
temperature=1.0 top_p=0.95 top_k=20 effort=high; an empty value leaves the field out."""
import json
import os
import sys
import threading
import urllib.request

opt = {"seeds": "4", "tokens": "70000", "temperature": "1.0", "top_p": "0.95", "top_k": "20", "effort": "high"}
args = []
for a in sys.argv[1:]:
    k, _, v = a.partition("=")
    if k in opt:
        opt[k] = v
    else:
        args.append(a)
url, model, out, prompts = args[0].rstrip("/"), args[1], args[2], args[3:]
os.makedirs(out, exist_ok=True)


def ask(p, seed):
    name = f"{out}/{os.path.splitext(os.path.basename(p))[0]}.{seed}"
    d = {"model": model, "messages": [{"role": "user", "content": open(p, encoding="utf-8").read()}], "stream": True,
         "stream_options": {"include_usage": True}, "max_tokens": int(opt["tokens"]), "seed": seed}
    d.update({k: float(opt[k]) for k in ("temperature", "top_p") if opt[k]})
    if opt["top_k"]:
        d["top_k"] = int(opt["top_k"])
    if opt["effort"]:
        d["reasoning_effort"] = opt["effort"]
    why, used, chars = None, None, 0
    try:
        q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(d).encode(), {"Content-Type": "application/json"})
        with open(name + ".txt", "w", encoding="utf-8", buffering=1) as f, urllib.request.urlopen(q, timeout=1800) as r:
            for line in r:
                if not line.startswith(b"data: {"):
                    continue
                e = json.loads(line[6:])
                used = (e.get("usage") or {}).get("completion_tokens") or used
                for c in e.get("choices", []):
                    m = c.get("delta") or {}
                    t = (m.get("reasoning_content") or m.get("reasoning") or "") + (m.get("content") or "")
                    f.write(t)
                    chars += len(t)
                    why = c.get("finish_reason") or why
    except Exception as x:  # the text so far is kept, and the reply is not taken for a whole one
        why = f"FAILED {x}"
    print(f"{name}: {why}, {used} tokens, {chars} characters", flush=True)


ts = [threading.Thread(target=ask, args=(p, s)) for s in range(int(opt["seeds"])) for p in prompts]
for t in ts:
    t.start()
for t in ts:
    t.join()
