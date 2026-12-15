#!/usr/bin/env python3
"""excl.py TRACE.sqlite [TRACE2.sqlite] [--grep PATTERN] [--grid] [--top N]: a decode step's kernels from trace.sh's
export, by exclusive time: each kernel from the later of its start and the previous kernel's end to its own end.
With programmatic dependent launch a kernel starts before its predecessor ends, so its recorded duration includes
the wait; summed durations double count. Steps are delimited by memdoorllm_sample_rows; steps 100 to 400 are read
(the warm middle of the run). Prints the step's span, the kernels' exclusive total, then the top kernels (by name,
or by name and grid with --grid), each with its time a step and its launches a step. Two traces: side by side."""
import argparse, collections, sqlite3

ap = argparse.ArgumentParser()
ap.add_argument("traces", nargs="+")
ap.add_argument("--grep", default="")
ap.add_argument("--grid", action="store_true")
ap.add_argument("--top", type=int, default=25)
a = ap.parse_args()


def read(path):
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    ks = sorted(db.execute("select start, end, shortName, gridX, gridY, gridZ, blockX from CUPTI_ACTIVITY_KIND_KERNEL"))
    steps = [i for i, k in enumerate(ks) if "sample_rows" in names[k[2]]]
    if len(steps) < 402:
        raise SystemExit(f"{path}: {len(steps)} steps, 402 needed (did the server fail? see the trace's .log)")
    t, c = collections.Counter(), collections.Counter()
    n = span = tot = 0
    for s0, s1 in zip(steps[100:400], steps[101:401]):
        pe = ks[s0][1]; n += 1; span += ks[s1][1] - ks[s0][1]
        for k in ks[s0 + 1:s1 + 1]:
            e = max(0, k[1] - max(pe, k[0])); pe = max(pe, k[1]); tot += e
            nm = names[k[2]]
            if a.grep and a.grep not in nm:
                continue
            key = (nm[:44], k[3:7]) if a.grid else nm[:44]
            t[key] += e; c[key] += 1
    return span / n / 1e6, tot / n / 1e6, {k: (v / n / 1e6, c[k] / n) for k, v in t.items()}


rs = [read(p) for p in a.traces]
for p, (span, tot, _) in zip(a.traces, rs):
    print(f"{p}: span {span:.3f} ms a step, kernels {tot:.3f} ms")
keys = sorted(set().union(*[r[2] for r in rs]), key=lambda k: -max(r[2].get(k, (0, 0))[0] for r in rs))
for k in keys[:a.top]:
    cols = "  ".join(f"{r[2].get(k, (0, 0))[0]:7.3f} ms {r[2].get(k, (0, 0))[1]:6.1f}/step" for r in rs)
    print(f"  {cols}  {k}")
