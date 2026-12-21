#!/usr/bin/env python3
"""cellmetrics.py PORT DOLLARS_PER_HOUR LABEL -- COMMAND...: runs COMMAND (a load) and
reports the cell from the server's own /metrics, read before and after it (AGENTS.md
rule 20): the box's tok/s, one stream's, time to first token and a request's end-to-end
time at the median and p90, the longest gap, prompt and reply tokens a request, $/M.

The quantiles are read from the histograms' buckets: the upper bound of the bucket the
quantile falls in, so they are as fine as the buckets."""
import subprocess, sys, time, urllib.request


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
    if n <= 0:
        return float("nan")
    for le, c in buckets:
        if c >= q * n:
            return le
    return float("inf")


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
          f"first token p50 {quantile(ft, n, .5):g} s p90 {quantile(ft, n, .9):g} s; "
          f"request p50 {quantile(rq, nr, .5):g} s p90 {quantile(rq, nr, .9):g} s; "
          f"longest gap p90 {quantile(gp, ng, .9):g} s; "
          f"prompt {prompt / max(nr, 1):.0f} tokens ({hit / max(prompt, 1) * 100:.0f}% cached), reply {gen / max(nr, 1):.0f}; "
          f"${per_m:.3f}/M at ${dph}/h", flush=True)


if __name__ == "__main__":
    main()
