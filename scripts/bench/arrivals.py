#!/usr/bin/env python3
"""arrivals.py PORT MODEL N INTERVAL [PROMPT_WORDS] [MAX_TOKENS] [usage|-] [JITTER]: N streamed requests, request i
sent at i*INTERVAL s plus a seeded uniform(-JITTER, JITTER) s (0: periodic, as stagger.py), each its own prompt.
Also: the gaps of 0.3 s or more a stream sees (mean a stream), and the p90 of the streams' longest gap. Per stream: time to first token and the gaps between its streamed chunks once
it has begun. Prints one JSON line: wall, tokens, box tok/s, time to first token (median, max), the gaps' p50, p99
and max, and the streams' longest gap (median, max): how long a running stream froze while others arrived."""
import os, json, random, sys, threading, time, urllib.request

port, model, n, interval = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
words = int(sys.argv[5]) if len(sys.argv) > 5 else 1100
max_tok = int(sys.argv[6]) if len(sys.argv) > 6 else 512
usage = len(sys.argv) > 7 and sys.argv[7] == "usage"
jitter = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
_j = random.Random(4242)
offs = [0.0] + [_j.uniform(-jitter, jitter) for _ in range(n - 1)]
W = ("time year people way day man thing woman life child world school state family student group "
     "country problem hand part place case week company system program question work government number").split()


def one(i, t_start, out):
    time.sleep(max(0.0, t_start + i * interval + offs[i] - time.time()))
    rng = random.Random(7000 + i)
    prompt = (f"Request {i}. Notes: " + " ".join(rng.choice(W) for _ in range(words))
              + "\n\nWrite a very long, detailed story about these notes. Do not stop early.")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tok, "temperature": 1.0, "stream": True,
            **({"ignore_eos": True} if os.environ.get("IGNORE_EOS") == "1" else {})}
    if usage:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); stamps = []; counted = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                counted = d["usage"].get("completion_tokens")
            delta = ((d.get("choices") or [{}])[0].get("delta")) or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                stamps.append(time.time())
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    out[i] = dict(ttft=(stamps[0] - t0) if stamps else None, toks=counted if counted is not None else len(stamps),
                  gaps=gaps, end=stamps[-1] if stamps else t0)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


out = [None] * n
t = time.time()
th = [threading.Thread(target=one, args=(i, t, out)) for i in range(n)]
for x in th:
    x.start()
for x in th:
    x.join()
wall = max(o["end"] for o in out) - t
gaps = [g for o in out for g in o["gaps"]]
longest = [max(o["gaps"]) for o in out if o["gaps"]]
ttfts = [o["ttft"] for o in out if o["ttft"] is not None]
toks = sum(o["toks"] for o in out)
r = lambda x: round(x, 3) if x is not None else None
print(json.dumps(dict(n=n, interval=interval, wall=round(wall, 1), toks=toks, box_tok_s=round(toks / wall, 1),
                      ttft_p50=r(pct(ttfts, 0.5)), ttft_max=r(max(ttfts)), gap_p50=r(pct(gaps, 0.5)),
                      gap_p99=r(pct(gaps, 0.99)), gap_max=r(max(gaps)), stream_longest_gap_p50=r(pct(longest, 0.5)),
                      stream_longest_gap_max=r(max(longest)), stream_longest_gap_p90=r(pct(longest, 0.9)),
                      long_gaps_a_stream=round(sum(1 for g in gaps if g >= 0.3) / max(len(longest), 1), 2),
                      gaps_02_a_stream=round(sum(1 for g in gaps if g >= 0.2) / max(len(longest), 1), 2))))
