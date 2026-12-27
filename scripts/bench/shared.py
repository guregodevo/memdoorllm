#!/usr/bin/env python3
"""shared.py PORT MODEL N TURNS PREFIX_WORDS [OWN_WORDS] [MAX_TOKENS] [SEED] [PAUSE_S]: agents of one team.
N conversations that begin with the same system prompt of PREFIX_WORDS words, each with a first message of its own
of OWN_WORDS, TURNS turns one after another, PAUSE_S between a reply and the next turn (the tool an agent runs).
Two short conversations on the same prefix go first, one after the other: the second is where the next ones start
from (Engine.startFromShared). Greedy, streamed. One JSON line: tok/s, first token and turn times (median, p90),
prompt tokens the caches did not hold, and an md5 of each conversation's replies, to compare two servers.
SHARED_TURNS=FILE appends a JSON line a turn: when it was sent, its first token and its end (seconds from the start),
and the replies being written while it was (mean over its own first token to end), to tell a turn that waited from one
that was written slowly beside more replies."""
import hashlib, json, os, random, re, sys, threading, time, urllib.request
A = sys.argv
port, model, n, turns, prefix = int(A[1]), A[2], int(A[3]), int(A[4]), int(A[5])
own, max_tok, seed, pause = (int(A[6]) if len(A) > 6 else 300), (int(A[7]) if len(A) > 7 else 128), (int(A[8]) if len(A) > 8 else 1), (float(A[9]) if len(A) > 9 else 1.0)
W = "time year people way day man thing woman life child world school state family student group country problem hand part place case week company system program question work government number night point home water room mother area money story fact month lot right study book eye job word business issue side kind head house service friend father power hour game line end member law car city community name".split()
Q = ["Go on, with more details.", "Continue, and add a new character.", "Keep writing the next part at length.", "What happens after that?"]
words = lambda rng, k: " ".join(rng.choice(W) for _ in range(k))
system = "You write stories. These are the notes the whole team works from: " + words(random.Random(seed), prefix)
def metrics():
    m = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    g = lambda k: float(re.search(rf"^{k} ([0-9.e+]+)$", m, re.M).group(1))
    return g("memdoorllm_generation_tokens_total"), g("memdoorllm_prefix_cache_queries_total"), g("memdoorllm_prefix_cache_hits_total")
lock, firsts, times, sums, errors, spans = threading.Lock(), [], [], {}, [], []
def turn(msgs, k):
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": k, "temperature": 0, "stream": True, "reasoning_effort": "none"}).encode()
    t0, first, text = time.time(), None, ""
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
            d = json.loads(line[6:])
            if "error" in d: raise RuntimeError(d["error"])
            if not d.get("choices"): continue
            c = d["choices"][0]["delta"]; c = (c.get("content") or "") + (c.get("reasoning_content") or "")
            if c: first = first or time.time(); text += c
    return text, (first or time.time()) - t0, time.time() - t0
def run(i):
    rng = random.Random(seed * 1000 + i)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": f"Story {i}, with these words: {words(rng, own)}."}]
    h = hashlib.md5()
    try:
        for t in range(turns):
            sent = time.time(); text, a, b = turn(msgs, max_tok)
            h.update(text.encode())
            with lock: firsts.append(a); times.append(b); spans.append((i, t, sent, sent + a, sent + b))
            msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": rng.choice(Q)}]
            if t < turns - 1: time.sleep(pause)
    except Exception as e:
        with lock: errors.append(f"{i}: {e}")
    sums[i] = h.hexdigest()[:8]
for i in (900, 901):
    turn([{"role": "system", "content": system}, {"role": "user", "content": f"Say hello {i}."}], 4)
g0, q0, h0 = metrics(); t = time.time()
th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
[x.start() for x in th]; [x.join() for x in th]
wall = time.time() - t; g1, q1, h1 = metrics(); firsts.sort(); times.sort()
at = lambda x, p: round(x[min(len(x) - 1, int(len(x) * p))], 2) if x else None
print(json.dumps(dict(n=n, turns=turns, wall=round(wall, 1), tok_s=round((g1 - g0) / wall, 1), first_p50=at(firsts, .5), first_p90=at(firsts, .9), turn_p50=at(times, .5), turn_p90=at(times, .9), prompt=int(q1 - q0), read_again=int(q1 - q0 - h1 + h0), errors=errors, md5=" ".join(sums[i] for i in range(n)))))
if os.environ.get("SHARED_TURNS"):
    with open(os.environ["SHARED_TURNS"], "a") as f:
        for i, k, sent, first, end in sorted(spans, key=lambda x: x[2]):
            beside = sum(max(0, min(end, e) - max(first, a)) for _, _, _, a, e in spans) / max(end - first, 1e-9)
            f.write(json.dumps(dict(agent=i, turn=k, sent=round(sent - t, 2), first=round(first - t, 2), end=round(end - t, 2), wait=round(first - sent, 2), write=round(end - first, 2), beside=round(beside, 1))) + "\n")
