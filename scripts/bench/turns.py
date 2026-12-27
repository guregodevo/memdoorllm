#!/usr/bin/env python3
"""turns.py PORT MODEL [PREFIX_WORDS] [SEED]: conversations on one prefix, one request at a time, greedy.
Four conversations take turns, so each goes on after the others have written; then the first is rewound to its first
message and asked something else, and all go on once more. No two requests run together: a reply does not depend on
timing or on the kernels a batch takes. One line a reply (md5, first words): two servers that hold the same caches
print the same lines."""
import hashlib, json, random, sys, urllib.request
port, model = int(sys.argv[1]), sys.argv[2]
prefix, seed = (int(sys.argv[3]) if len(sys.argv) > 3 else 2500), (int(sys.argv[4]) if len(sys.argv) > 4 else 1)
W = "time year people way day man thing woman life child world school state family student group country problem hand part place case week company system program question work government number night point home water room mother area money story fact month lot right study book eye job word business issue side kind head house service friend father power hour game line end member law car city community name".split()
rng = random.Random(seed)
words = lambda k: " ".join(rng.choice(W) for _ in range(k))
system = "You write stories. These are the notes the whole team works from: " + words(prefix)
def ask(name, msgs):
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": 48, "temperature": 0, "reasoning_effort": "none"}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=300))
    text, u = r["choices"][0]["message"]["content"], r["usage"]
    print(name, hashlib.md5(text.encode()).hexdigest()[:10], "cached", (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "of", u["prompt_tokens"], repr(text[:50]))
    msgs.append({"role": "assistant", "content": text})
C = [[{"role": "system", "content": system}, {"role": "user", "content": f"Story {i}: {words(150 + 37 * i)}. The secret number of this story is {rng.randrange(1000, 9999)}."}] for i in range(4)]
for i, c in enumerate(C): ask(f"c{i} t1", c)
for t in (2, 3):
    for i, c in enumerate(C):
        c.append({"role": "user", "content": ["Go on.", "What is the secret number of this story?"][t - 2]}); ask(f"c{i} t{t}", c)
C[0] = C[0][:2]; C[0][1] = {"role": "user", "content": C[0][1]["content"][:200] + " Now write a poem instead."}
ask("c0 rewound", C[0])
for i, c in enumerate(C):
    c.append({"role": "user", "content": "And the ending?"}); ask(f"c{i} t5", c)
