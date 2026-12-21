#!/usr/bin/env python3
"""reduce-rows.py LLAMA_SRC_DIR: SUM_ROWS and MEAN take a row's block size from its length alone: 32 threads
below 1,024 values, 128 from there. ggml-cuda gave a row 512 threads when the node had fewer than 2 rows an SM,
and a block's threads add a row in another order, so the same row's mean changed in its last bits with the
rows around it. Qwen4's n-gram gate is a mean over the tokens times 4 streams: on an RTX 3090 (82 SMs) a prompt
of 24 tokens (96 rows) and one of 48 (192) took the two paths, and the tiny model's logits read in two passes
were 5% off one pass (#497). Idempotent."""
import pathlib, sys

MARK = "// memdoorllm: reduce-rows"
OLD = "if ((nrows / nsm) < 2) {"
NEW = "if (false && (nrows / nsm) < 2) { " + MARK

for name, count in (("sumrows.cu", 2), ("mean.cu", 1)):
    p = pathlib.Path(sys.argv[1]) / "ggml/src/ggml-cuda" / name
    s = p.read_text()
    if MARK in s:
        continue
    if s.count(OLD) != count:
        sys.exit(f"reduce-rows: {name}: {OLD!r} found {s.count(OLD)} times, not {count}")
    p.write_text(s.replace(OLD, NEW))
