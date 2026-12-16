#!/usr/bin/env python3
"""agprice.py SQLITE: decode steps (graph launches closer than 1 ms), their count and median, and the stretches
between steps longer than 3 ms: count, total, and the GPU busy inside them."""
import sqlite3, sys, statistics
db = sqlite3.connect(sys.argv[1])
g = sorted(db.execute("select start,end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"))
other = sorted([(s, e) for s, e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL")] +
               [(s, e) for s, e in db.execute("select start,end from CUPTI_ACTIVITY_KIND_MEMCPY")])
steps = []
for s, e in g:
    if steps and s - steps[-1][1] < 1e6:
        steps[-1][1] = max(steps[-1][1], e)
    else:
        steps.append([s, e])
d = [(e - s) / 1e6 for s, e in steps]
print("steps %d, median %.2f ms, p10 %.2f, p90 %.2f, total %.0f ms" % (len(d), statistics.median(d), sorted(d)[len(d)//10], sorted(d)[9*len(d)//10], sum(d)))
gaps = [(steps[i][1], steps[i+1][0]) for i in range(len(steps)-1) if steps[i+1][0] - steps[i][1] > 3e6]
tot = sum(b - a for a, b in gaps) / 1e6
busy = 0
import bisect
starts = [s for s, _ in other]
for a, b in gaps:
    i = bisect.bisect_left(starts, a)
    while i < len(other) and other[i][0] < b:
        busy += min(other[i][1], b) - other[i][0]; i += 1
print("stretches >3 ms between steps: %d, total %.0f ms, GPU busy in them %.0f ms" % (len(gaps), tot, busy / 1e6))
small = [(steps[i+1][0] - steps[i][1]) / 1e6 for i in range(len(steps)-1) if steps[i+1][0] - steps[i][1] <= 3e6]
print("gaps <=3 ms between steps: %d, total %.0f ms" % (len(small), sum(small)))
