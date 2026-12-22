#!/usr/bin/env python3
"""cellmetrics.py PORT BILLED_DOLLARS_PER_HOUR LABEL -- COMMAND...: runs COMMAND (a load) and
reports the cell from the server's own /metrics, read before and after it (AGENTS.md
rule 20): the box's tok/s, one stream's, time to first token and a request's end-to-end
time at the median and p90, the longest gap, prompt and reply tokens a request, $/M,
and the decode steps by how they ran (replay, record, plain) with why those not recorded
were not: a load whose steps ran plain gives the same tokens many times slower and no
failure (finding 434), and this is the line that says so.

The quantiles are read from the histograms' buckets as Prometheus's histogram_quantile
reads them, linear within a bucket. The dollars are at the box's billed $/h, not its
listing (rule 20)."""
import json, os, subprocess, sys, time, urllib.request


def scrape(port):
    m = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    vals = {}
    for line in m.splitlines():
        if not line or line.startswith("#"):
            continue
        k, v = line.rsplit(" ", 1)
        vals[k] = float(v)
    return vals


def hist(before, after, name):
    """The buckets (bound, count) of name's observations between the two scrapes."""
    out = []
    for k, v in after.items():
        if k.startswith(name + "_bucket{le="):
            le = k.split('le="', 1)[1].rstrip('"}')
            out.append((float("inf") if le == "+Inf" else float(le), v - before.get(k, 0)))
    out.sort()
    n = after.get(name + "_count", 0) - before.get(name + "_count", 0)
    s = after.get(name + "_sum", 0) - before.get(name + "_sum", 0)
    return out, n, s


def quantile(buckets, n, q):
    """As Prometheus's histogram_quantile: linear within the bucket the rank falls in;
    past the last bound, that bound with ">"."""
    if n <= 0:
        return "-"
    rank, lo, below = q * n, 0.0, 0.0
    for le, c in buckets:
        if c >= rank:
            if le == float("inf"):
                return f">{lo:g}"
            inside = c - below
            return f"{lo + (le - lo) * ((rank - below) / inside if inside > 0 else 1):.2f}"
        lo, below = le, c
    return f">{lo:g}"


def labelled(before, after, name):
    """name's counts by label between the two scrapes, the largest first."""
    out = []
    for k, v in after.items():
        if k.startswith(name + "{"):
            n = v - before.get(k, 0)
            if n > 0:
                out.append((n, k.split('="', 1)[1].rstrip('"}')))
    return sorted(out, reverse=True)


def steps_line(before, after):
    """The steps by path and those not recorded by why; "" from a server that does not
    count them."""
    paths = dict((p, n) for n, p in labelled(before, after, "memdoorllm_decode_steps_by_path_total"))
    total = sum(paths.values())
    if total <= 0:
        return ""
    line = "; steps " + ", ".join(f"{p} {int(paths.get(p, 0))}" for p in ("replay", "record", "plain"))
    plain = paths.get("plain", 0)
    if plain:
        line += f" ({plain / total * 100:.0f}% plain)"
    why = labelled(before, after, "memdoorllm_steps_not_recorded_total")
    if why:
        line += "; not recorded: " + ", ".join(f"{int(n)}x {r}" for n, r in why)
    sl = labelled(before, after, "memdoorllm_prompt_slices_total")
    if sl:
        line += "; prompt slices: " + ", ".join(f"{int(n)} {r}" for n, r in sl)
    return line


def main():
    if "--" not in sys.argv or len(sys.argv) < 6:
        sys.exit(__doc__)
    i = sys.argv.index("--")
    port, dph, label = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    cmd = sys.argv[i + 1:]
    a = scrape(port)
    t0 = time.time()
    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL)
    wall = time.time() - t0
    b = scrape(port)
    gen = b.get("memdoorllm_generation_tokens_total", 0) - a.get("memdoorllm_generation_tokens_total", 0)
    prompt = b.get("memdoorllm_prompt_tokens_total", 0) - a.get("memdoorllm_prompt_tokens_total", 0)
    hit = b.get("memdoorllm_prefix_cache_hits_total", 0) - a.get("memdoorllm_prefix_cache_hits_total", 0)
    ft, n, _ = hist(a, b, "memdoorllm_time_to_first_token_seconds")
    rq, nr, _ = hist(a, b, "memdoorllm_request_seconds")
    gp, ng, _ = hist(a, b, "memdoorllm_longest_token_gap_seconds")
    pt, npt, spt = hist(a, b, "memdoorllm_time_per_output_token_seconds")
    tps = gen / wall if wall > 0 else 0
    one = 1 / (spt / npt) if npt > 0 and spt > 0 else float("nan")
    per_m = dph / (tps * 3600) * 1e6 if tps > 0 else float("nan")
    print(f"{label}: {int(nr)} requests in {wall:.1f} s; box {tps:.1f} tok/s, one stream {one:.1f} tok/s; "
          f"first token p50 {quantile(ft, n, .5)} s p90 {quantile(ft, n, .9)} s; "
          f"request p50 {quantile(rq, nr, .5)} s p90 {quantile(rq, nr, .9)} s; "
          f"longest gap p90 {quantile(gp, ng, .9)} s; "
          f"prompt {prompt / max(nr, 1):.0f} tokens ({hit / max(prompt, 1) * 100:.0f}% cached), reply {gen / max(nr, 1):.0f}; "
          f"${per_m:.3f}/M at ${dph}/h{steps_line(a, b)}", flush=True)
    if os.environ.get("CELL_JSON"):
        # The cell as memdoorllm analyze cell reads it (llm.PlanCell).
        paths = dict((p, n) for n, p in labelled(a, b, "memdoorllm_decode_steps_by_path_total"))
        num = lambda q: float(q.lstrip(">")) if q != "-" else 0.0
        with open(os.environ["CELL_JSON"], "w") as f:
            json.dump({"PromptTokens": int(prompt / max(nr, 1)), "ReplyTokens": int(gen / max(nr, 1)), "TokS": round(tps, 2),
                       "OneStream": 0.0 if one != one else round(one, 2),
                       "FirstP50": num(quantile(ft, n, .5)), "FirstP90": num(quantile(ft, n, .9)), "GapP90": num(quantile(gp, ng, .9)),
                       "Replay": int(paths.get("replay", 0)), "Record": int(paths.get("record", 0)), "Plain": int(paths.get("plain", 0)),
                       "NoRoom": 0 if nr > 0 else 1}, f)


if __name__ == "__main__":
    main()
