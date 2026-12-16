#!/usr/bin/env python3
"""stepcmp.py SQLITE [MARKER]: decode steps delimited by MARKER (a kernel run once a step; without it, the kernel
names run 505-520 times are listed), steps 100 to 400: a step's wall time, GPU busy (exclusive kernel time), idle,
launches, and the kernels by exclusive time a step."""
import sqlite3, sys, collections, statistics
db = sqlite3.connect(sys.argv[1]); names = dict(db.execute("select id, value from StringIds"))
ks = sorted((s, e, names[n]) for s, e, n in db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"))
cnt = collections.Counter(n for _, _, n in ks)
if len(sys.argv) < 3:
    print([(n, c) for n, c in cnt.items() if 505 <= c <= 530]); sys.exit()
marks = [s for s, _, n in ks if n == sys.argv[2]]
a, b = marks[100], marks[400]
win = [k for k in ks if a <= k[0] < b]
busy, pe, per = 0, a, collections.Counter()
for s, e, n in win:
    ex = max(0, e - max(s, pe)); busy += ex; per[n] += ex; pe = max(pe, e)
steps = 300
wall = (b - a) / steps / 1e6
print("step %.3f ms (%.1f tok/s), GPU busy %.3f ms, idle %.3f ms, %.0f launches a step" % (wall, 1000 / wall, busy / steps / 1e6, wall - busy / steps / 1e6, len(win) / steps))
for n, v in per.most_common(int(sys.argv[3]) if len(sys.argv) > 3 else 15):
    print("  %7.1f us %5.1f%%  %s" % (v / steps / 1e3, 100 * v / busy, n[:80]))
