#!/usr/bin/env python3
"""stdt.py MODEL_DIR: layer 0's non-expert language-model tensors, dtype and shape, from the safetensors headers."""
import json, struct, sys, glob, os
hdr = {}
for f in glob.glob(os.path.join(sys.argv[1], "*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; hdr.update(json.loads(fh.read(n)))
for name in sorted(hdr):
    if ".layers.0." in name and "vision" not in name and "experts" not in name:
        print("%-75s %-8s %s" % (name[-75:], hdr[name]["dtype"], hdr[name]["shape"]))
