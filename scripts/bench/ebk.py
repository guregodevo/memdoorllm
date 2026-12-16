#!/usr/bin/env python3
"""ebk.py SQLITE LABEL: per-call mean of each kernel launched 400 times or more, its faster half (the best round)."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); names = dict(db.execute("select id, value from StringIds"))
t = collections.defaultdict(list)
for s, e, n in db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
    t[names[n]].append(e - s)
out = []
for n, v in sorted(t.items(), key=lambda x: -sum(x[1])):
    if len(v) >= 400:
        v = sorted(v)[: len(v) // 2]
        out.append("%s %.1f us" % (n, sum(v) / len(v) / 1e3))
print(sys.argv[2], ", ".join(out[:5]))
