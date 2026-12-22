#!/usr/bin/env python3
"""streams.py PORT MODEL N [PROMPT_WORDS] [MAX_TOKENS] [usage|nousage] [SEED]: N streamed requests at once, each its own
prompt of PROMPT_WORDS words, temperature 1 (TEMP another). With "usage" the stream's usage
(vLLM) counts the tokens, not the chunks."""
import os, json, random, sys, threading, time, urllib.request

port, model, n = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
words = int(sys.argv[4]) if len(sys.argv) > 4 else 1100
max_tok = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
usage = len(sys.argv) > 6 and sys.argv[6] == "usage"
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
W = ("time year people way day man thing woman life child world school state family student group "
     "country problem hand part place case week company system program question work government number").split()


def one(i, out):
    rng = random.Random(seed * 100000 + 1000 * n + i)
    prompt = (f"{rng.choice(W)} {seed} request {i}. Notes: " + " ".join(rng.choice(W) for _ in range(words))
              + "\n\nWrite a very long, detailed story about these notes. Do not stop early.")
    req_body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tok, "temperature": float(os.environ.get("TEMP", "1")), "stream": True,
            **({"ignore_eos": True} if os.environ.get("IGNORE_EOS") == "1" else {})}
    if usage:
        req_body["stream_options"] = {"include_usage": True}
    body = json.dumps(req_body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; toks = 0; finish = None; counted = None; text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                counted = d["usage"].get("completion_tokens")
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                text.append(delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"))
                now = time.time(); toks += 1
                first = first or now; last = now
            finish = ch.get("finish_reason") or finish
    if counted is not None:
        toks = counted
    out[i] = dict(ttft=(first or t0) - t0, e2e=(last or t0) - t0, toks=toks, rate=(toks - 1) / (last - first) if toks > 1 else 0,
                  start=first, end=last, finish=finish, text="".join(text))


out = [None] * n
th = [threading.Thread(target=one, args=(i, out)) for i in range(n)]
t = time.time()
for x in th:
    x.start()
for x in th:
    x.join()
wall = time.time() - t
if os.environ.get("TEXT_OUT"):  # the replies, to compare two servers' (TEMP=0)
    with open(os.environ["TEXT_OUT"], "w") as f:
        json.dump([o["text"] for o in out], f)
rates = [o["rate"] for o in out]
both = max(o["start"] for o in out), min(o["end"] for o in out)
print(json.dumps(dict(n=n, wall=round(wall, 2), mean_stream=round(sum(rates) / n, 1), sum_streams=round(sum(rates), 1),
                      min_stream=round(min(rates), 1), toks=sum(o["toks"] for o in out),
                      overlap_s=round(both[1] - both[0], 1), max_ttft=round(max(o["ttft"] for o in out), 2),
                      finishes=sorted(set(str(o["finish"]) for o in out)),
                      box_tok_s=round(sum(o["toks"] for o in out) / wall, 1),
                      ttfts=sorted(round(o["ttft"], 2) for o in out),
                      e2es=sorted(round(o["e2e"], 2) for o in out))))
