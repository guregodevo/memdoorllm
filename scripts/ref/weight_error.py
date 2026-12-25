#!/usr/bin/env python3
"""weight_error.py CHECKPOINT_DIR HF_REPO REGEX [MAX]: how far an MLX checkpoint's weights are from the original's.
REGEX picks tensors by name (their .weight), MAX of them at most (12). Each original tensor is read from the hub alone, by
range, so nothing whole is downloaded. Prints a tensor's bits, its relative error, and the columns over 5% off: a method
weighted by activations can leave a few columns far off under a small total. Norms are compared as 1 + weight where that
is how the checkpoint holds them. Needs torch and safetensors; the original must be BF16, F16 or F32."""
import glob
import json
import re
import struct
import sys
import urllib.request

import torch
from safetensors import safe_open

ckpt, repo, pattern = sys.argv[1:4]
most = int(sys.argv[4]) if len(sys.argv) > 4 else 12
base = f"https://huggingface.co/{repo}/resolve/main/"
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def read(f, a=None, z=None):
    h = {} if a is None else {"Range": f"bytes={a}-{z - 1}"}
    return urllib.request.urlopen(urllib.request.Request(base + f, headers=h)).read()


files = [safe_open(f, "pt") for f in sorted(glob.glob(ckpt + "/*.safetensors"))]
have = {k: f for f in files for k in f.keys()}
cfg = json.load(open(ckpt + "/config.json"))
quant = cfg.get("quantization") or {}
index = json.loads(read("model.safetensors.index.json"))["weight_map"]
heads = {}


def original(name):
    f = index[name]
    if f not in heads:
        n = struct.unpack("<Q", read(f, 0, 8))[0]
        heads[f] = (8 + n, json.loads(read(f, 8, 8 + n)))
    at, h = heads[f]
    a, z = h[name]["data_offsets"]
    return torch.frombuffer(bytearray(read(f, at + a, at + z)), dtype=DT[h[name]["dtype"]]).view(h[name]["shape"]).float()


def stored(b):
    w = have[b + ".weight"].get_tensor(b + ".weight")
    if b + ".scales" not in have:
        return w.float(), str(w.dtype).replace("torch.", "")
    s, z = (have[b + p].get_tensor(b + p).float() for p in (".scales", ".biases"))
    q = quant.get(b) if isinstance(quant.get(b), dict) else quant
    bits, group = q["bits"], q["group_size"]
    u = w.contiguous().view(torch.uint8)
    if bits == 8:
        v = u
    elif bits == 4:
        v = torch.stack([u & 15, u >> 4], -1).flatten(-2)
    elif bits == 6:
        t = u.view(*u.shape[:-1], -1, 3).int()
        t = t[..., 0] | t[..., 1] << 8 | t[..., 2] << 16
        v = torch.stack([t >> 6 * i & 63 for i in range(4)], -1).flatten(-2)
    else:
        sys.exit(f"{b}: {bits} bits not read here")
    v = v.float().view(*v.shape[:-1], -1, group)
    return (v * s[..., None] + z[..., None]).flatten(-2), f"{bits}b g{group}"


done = 0
for k in sorted(have):
    if done == most or not k.endswith(".weight") or not re.search(pattern, k):
        continue
    b = k[:-7]
    bare = b.removeprefix("language_model.")
    names = [n + ".weight" for n in (b, bare, bare.replace("model.", "model.language_model.", 1))]
    name = next((n for n in names if n in index), None)
    if name is None:
        print(f"{b}: no tensor of that name in {repo}")
        continue
    done += 1
    x, how = stored(b)
    o = original(name)
    if x.dim() == 2 and x.shape[0] > o.shape[0]:  # rows of another tensor appended (block_inject_weight)
        x = x[: o.shape[0]]
    if x.shape != o.shape:
        print(f"{b}: {list(x.shape)} here, {list(o.shape)} in {repo}")
        continue
    e = float((x - o).norm() / o.norm())
    if x.dim() == 1 and float((x - 1 - o).norm() / o.norm()) < e:
        e, how = float((x - 1 - o).norm() / o.norm()), how + ", 1 + weight"
    line = f"{e:.4f} {how:>9} {b}"
    if x.dim() == 2:
        c = (x - o).norm(dim=0) / o.norm(dim=0).clamp(min=1e-12)
        line += f"  columns over 5%: {int((c > .05).sum())} of {len(c)}, worst {float(c.max()):.2f}"
    print(line)
