#!/usr/bin/env python3
"""split.py SQLITE NAME: a kernel's launches split by grid, each grid's count, median and mean, in us."""
import sqlite3, sys, collections, statistics
db = sqlite3.connect(sys.argv[1]); names = dict(db.execute("select id, value from StringIds"))
g = collections.defaultdict(list)
for s, e, n, x, y, z in db.execute("select start, end, shortName, gridX, gridY, gridZ from CUPTI_ACTIVITY_KIND_KERNEL"):
    if sys.argv[2] in names[n]:
        g[(names[n], x, y, z)].append((e - s) / 1e3)
for k, v in sorted(g.items(), key=lambda kv: -sum(kv[1]))[:8]:
    print(k, len(v), "median %.1f mean %.1f total %.0f ms" % (statistics.median(v), sum(v) / len(v), sum(v) / 1e3))
