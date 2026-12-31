#!/usr/bin/env python3
"""lookup-replay.py SESSIONS_DIR TOKENIZER_JSON [NGRAM] [STEP_MS]: what prompt lookup would give in the batched step.
No model call and no GPU. SESSIONS_DIR holds stored coder sessions, a file a session, a JSON line a message
({"message": {"role", "content": [text | tool_use | tool_result]}}). A reply is a text block or a tool call (its name
and its input as JSON); its prompt is every block before it. The reply's own tokens stand for what the model samples:
a proposed token is kept when it is the reply's next one. The proposer is qwen/lookup.go's: the last NGRAM tokens
(default 3) at their latest earlier occurrence in the prompt or the reply, the tokens that followed proposed.
Prints (1) one stream alone, tokens a forward by tokens proposed; (2) S replies decoding together, the rows past S
carrying proposals shared among the streams that have one, a proposed token costed as one more row of the step.
STEP_MS is the step's time by its rows, "rows:ms,..." (default: Qwen4-35B-A3B on an RTX 5090, finding 369); "plain"
is S rows at that time, decode only, so it is a model and not a measurement. The second table of (2) adds the read
a recurrent state needs after a refusal: the kept tokens read again from the mark, as rows of the next step.
Needs the `tokenizers` package (pip install tokenizers) and the model's tokenizer.json."""
import json, os, random, sys
from tokenizers import Tokenizer

KMAX = 16  # MEMDOORLLM_PROMPT_LOOKUP_TOKENS' default
STEP_MS = [(1, 5.5), (4, 8.5), (8, 9.1), (40, 19.0)]


def step_ms(rows):
    """The step's time at these rows: a line between the measured points, the last slope past them."""
    pts = STEP_MS
    if rows <= pts[0][0]:
        return pts[0][1]
    for (r0, m0), (r1, m1) in zip(pts, pts[1:]):
        if rows <= r1:
            return m0 + (m1 - m0) * (rows - r0) / (r1 - r0)
    (r0, m0), (r1, m1) = pts[-2], pts[-1]
    return m1 + (m1 - m0) / (r1 - r0) * (rows - r1)


def blocks(path):
    """(role, kind, text) of every content block of a session, in order."""
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        m = json.loads(line).get("message") or {}
        role, content = m.get("role"), m.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for b in content or []:
            t = b.get("type")
            if t == "text":
                yield role, "prose", b.get("text") or ""
            elif t == "tool_use":
                yield role, "tool", b.get("name", "") + " " + json.dumps(b.get("input"), ensure_ascii=False)
            elif t == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                yield role, "result", c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


def traces(sessions, tok, n):
    """A reply's kind and, at each of its positions, the tokens proposed and the tokens of them kept (up to KMAX)."""
    out = []
    for path in sessions:
        bl = [b for b in blocks(path) if b[2]]
        if not bl:
            continue
        enc = tok.encode_batch([b[2] for b in bl], add_special_tokens=False)
        hist, idx, upto = [], {}, n - 1  # grams ending at e <= upto are indexed, as lookup.upTo
        for (role, kind, _), e in zip(bl, enc):
            ids = e.ids
            start = len(hist)
            hist.extend(ids)
            if role != "assistant" or not ids:
                continue
            prop, acc = [0] * len(ids), [0] * len(ids)
            for i in range(len(ids)):
                p = start + i + 1  # the history when token i is the reply's last
                while upto < p - 1:  # never a gram ending at p: the reply's future is not in the index
                    upto += 1
                    if upto >= n:
                        idx[tuple(hist[upto - n:upto])] = upto
                if p < n + 1:
                    continue
                e0 = idx.get(tuple(hist[p - n:p]))
                if e0 is None:
                    continue
                k = min(KMAX, p - e0, len(ids) - 1 - i)
                a = 0
                while a < k and hist[e0 + a] == hist[p + a]:
                    a += 1
                prop[i], acc[i] = min(KMAX, p - e0), a
            out.append((kind, prop, acc))
    return out


def one_stream(tr, k, kinds):
    """Reply tokens, forwards, tokens proposed and kept, for replies decoded alone proposing up to k."""
    toks = fwd = proposed = kept = 0
    for kind, prop, acc in tr:
        if kind not in kinds:
            continue
        toks += len(prop)
        fwd += 1  # the reply's first token is the prompt's forward
        i = 1
        while i < len(prop):
            proposed += min(prop[i - 1], k)
            kept += min(acc[i - 1], k)
            i += min(acc[i - 1], k) + 1
            fwd += 1
    return toks, fwd, proposed, kept


def batched(tr, S, cap, reread, seed=1):
    """S replies decode together in steps of at most cap rows, a reply that ends replaced by the next.
    Returns tok/s plain and with lookup, and the rows and the tokens a step."""
    order = [t for t in tr if len(t[1]) >= 8]
    random.Random(seed).shuffle(order)
    cur = [[order[j], 1, 0] for j in range(S)]  # the reply, its position, rows owed to a read after a refusal
    nxt = S
    ms = toks = rows_sum = steps = 0
    while nxt < len(order):
        want = [0 if owed else min(t[1][i - 1], KMAX) for t, i, owed in cur]
        owed_rows = sum(s[2] for s in cur)
        spare = max(0, cap - S - owed_rows)
        give = [0] * S
        live = [j for j in range(S) if want[j]]
        while spare > 0 and live:  # the spare rows in equal shares, what a stream cannot use to the others
            share, left = max(1, spare // len(live)), []
            for j in live:
                g = min(share, want[j] - give[j], spare)
                give[j] += g
                spare -= g
                if give[j] < want[j]:
                    left.append(j)
                if spare == 0:
                    break
            live = left
        rows = S + owed_rows + sum(give)
        ms += step_ms(rows)
        rows_sum += rows
        steps += 1
        for j, s in enumerate(cur):
            (kind, prop, acc), i, _ = s
            a = min(acc[i - 1], give[j])
            s[2] = a if reread and a < give[j] else 0
            toks += min(a + 1, len(prop) - i)
            s[1] = i + a + 1
            if s[1] >= len(prop):
                cur[j] = [order[nxt % len(order)], 1, 0]
                nxt += 1
    return S / step_ms(S) * 1000, toks / ms * 1000, rows_sum / steps, toks / steps


def main():
    global STEP_MS
    d, tokpath = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    if len(sys.argv) > 4:
        STEP_MS = sorted((int(r), float(m)) for r, m in (p.split(":") for p in sys.argv[4].split(",")))
    cap_max = STEP_MS[-1][0]
    tok = Tokenizer.from_file(tokpath)
    tok = tok.compile() if hasattr(tok, "compile") else tok  # tokenizers 1.0 encodes from a compiled tokenizer
    sessions = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json"))
    tr = traces(sessions, tok, n)
    count = lambda kind: sum(len(t[1]) for t in tr if t[0] == kind)
    print(f"sessions {len(sessions)}  replies {len(tr)}  reply tokens {count('tool') + count('prose')} "
          f"(tool calls {count('tool')}, prose {count('prose')})  ngram {n}")

    print("\nOne stream alone: tokens a forward (share of the proposed tokens kept)")
    for k in (1, 2, 4, 8, 16):
        row = []
        for name, kinds in (("tool calls", ("tool",)), ("prose", ("prose",)), ("all", ("tool", "prose"))):
            toks, fwd, proposed, kept = one_stream(tr, k, kinds)
            row.append(f"{name} {toks / fwd:.2f} ({kept / max(1, proposed):.0%})")
        print(f"  proposed {k:<2}  " + "   ".join(row))

    for reread in (False, True):
        print("\nBatched step" + (", the kept tokens read again after a refusal (a recurrent state)" if reread else ", nothing read again after a refusal"))
        print("  streams  row cap  rows/step  tok/step  plain tok/s  lookup tok/s   gain  a stream tok/s")
        for S in (1, 4, 8, 12, 20):
            for cap in sorted({min(cap_max, S * m) for m in (2, 3, 5)} | {cap_max}):
                if cap <= S:
                    continue
                plain, look, rows, tps = batched(tr, S, cap, reread)
                print(f"  {S:>7}  {cap:>7}  {rows:>9.1f}  {tps:>8.1f}  {plain:>11.0f}  {look:>12.0f}  {look / plain - 1:>+5.0%}  {plain / S:.0f} -> {look / S:.0f}")


if __name__ == "__main__":
    main()
