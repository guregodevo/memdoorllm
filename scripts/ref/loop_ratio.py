#!/usr/bin/env python3
"""loop_ratio.py FILE...: how many times each 6,000 characters of a reply compress (zlib). Plain reasoning is 2 to 3;
a reply that repeats itself is 5 and more. Prints each file's highest window and where the first one at 5 begins."""
import sys
import zlib

W, LOOP = 6000, 5
loops = 0
for f in sys.argv[1:]:
    t = open(f, encoding="utf-8", errors="replace").read()
    r = [W / len(zlib.compress(t[a:a + W].encode())) for a in range(0, len(t) - W + 1, W)]
    at = next((i * W for i, x in enumerate(r) if x >= LOOP), None)
    loops += at is not None
    print(f"{f}: {len(t)} characters, highest {max(r, default=0):.1f}, " + ("too short to judge" if not r else "no loop" if at is None else f"loops from {at}"))
print(f"{loops} of {len(sys.argv) - 1} loop")
