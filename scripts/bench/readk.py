#!/usr/bin/env python3
"""readk.py SQLITE [TOP]: kernels launched outside CUDA graphs (the prompt reads), by name: total exclusive time
(from the later of a kernel's start and the previous kernel's end), launches, share."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1]); top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
names = dict(db.execute("select id, value from StringIds"))
cols = [r[1] for r in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
ks = sorted(db.execute("select start, end, shortName, %s from CUPTI_ACTIVITY_KIND_KERNEL" % ("graphId" if "graphId" in cols else "0")))
t = collections.Counter(); n = collections.Counter(); pe = 0
for s, e, nm, g in ks:
    ex = max(0, e - max(s, pe)); pe = max(pe, e)
    if g:
        continue
    t[names[nm]] += ex; n[names[nm]] += 1
tot = sum(t.values())
print("outside graphs: %.0f ms exclusive, %d launches" % (tot / 1e6, sum(n.values())))
for k, v in t.most_common(top):
    print("%6.1f ms %5.1f%% %6d  %s" % (v / 1e6, 100 * v / tot, n[k], k[:90]))
