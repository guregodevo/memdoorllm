#!/usr/bin/env python3
"""agents.py PORT MODEL N TURNS [MAX_TOKENS] [SEED]: replies that reach the token limit, tokens from /metrics.
agents.py: N conversations at once, each TURNS turns one after another (a
closed loop: a turn is sent when the reply before it came), streamed. Each first prompt is its own ~300 words; a
follow-up is one short question. Prints one JSON line: wall, tokens, tok/s, turns/s, a turn's time (median, max)."""
import json, random, sys, threading, time, urllib.request
port, model, n, turns = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
max_tok = int(sys.argv[5]) if len(sys.argv) > 5 else 96
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1
W = "time year people way day man thing woman life child world school state family student group country problem hand part place case week company system program question work government number night point home water room mother area money story fact month lot right study book eye job word business issue side kind head house service friend father power hour game line end member law car city community name".split()
Q = ["Continue the story at length.", "Go on, with more details.", "Continue, and add a new character.", "Keep writing the next part at length."]
import re
def gen_tokens():
    m = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    return sum(float(x) for x in re.findall(r"^(?:memdoorllm_generation_tokens_total|vllm:generation_tokens_total|llamacpp:tokens_predicted_total)(?:\{[^}]*\})? ([0-9.e+]+)$", m, re.M))
toks, times, lock = [0], [], threading.Lock()
g0 = gen_tokens()
def run(i):
    rng = random.Random(seed * 1000 + i)
    msgs = [{"role": "user", "content": "Here are some words: " + " ".join(rng.choice(W) for _ in range(300)) + ". Write a very long story that uses all of them, with many details."}]
    for t in range(turns):
        body = json.dumps({"model": model, "messages": msgs, "max_tokens": max_tok, "temperature": 0, "stream": True}).encode()
        t0 = time.time(); text = ""; k = 0
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=900) as r:
            for line in r:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
                d = json.loads(line[6:])["choices"][0]["delta"]
                c = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if c: text += c; k += 1
        with lock: toks[0] += k; times.append(time.time() - t0)
        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": rng.choice(Q)}]
t = time.time(); th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
[x.start() for x in th]; [x.join() for x in th]; wall = time.time() - t; times.sort()
g = gen_tokens() - g0
print(json.dumps(dict(n=n, turns=turns, wall=round(wall, 2), tokens=int(g), tok_s=round(g / wall, 1), tok_turn=round(g / (n * turns), 1), turns_s=round(n * turns / wall, 2), turn_p50=round(times[len(times) // 2], 2), turn_max=round(times[-1], 2))))
