#!/usr/bin/env bash
# deepseek41/testdata/reference.sh: writes the tiny model and llama.cpp's
# logits for it, the reference memdoorllm's pass is held to.
#
#   bash scripts/fetch-ggml.sh        # once: the pinned llama.cpp's source
#   bash deepseek41/testdata/reference.sh
#
# Builds the pinned llama.cpp's library for the CPU (some minutes the first
# time) and writes, with gen_fixture.py (python3 with numpy), five models
# and, for each, logits.f32: the logits after each token of tokens.txt,
# [tokens, vocabulary] little-endian f32, the tokens decoded in one batch on
# one thread.
#
#   tiny/    the whole model
#   window/  the same sizes with the window's attention alone
#   rows/    the whole model with 24 index heads: no two rows score the same
#   lookup/  the window's layers and the two lookups, the table in Q5_K
#   quant/   window-only layers in the real build's weight types, and
#            logits-decoded.f32: the logits of the same weights decoded
#
# No GPU, no download beyond fetch-ggml.sh's.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
src="$(ls -d "$root"/ggml/third_party/build-cpu-*/llama.cpp-* 2>/dev/null | head -1)"
[ -d "$src" ] || { echo "no llama.cpp source under ggml/third_party/build-cpu-*: run scripts/fetch-ggml.sh" >&2; exit 1; }
# fetch-ggml.sh's own build directory, where ggml is built already.
build="$(dirname "$src")/build"
[ -f "$build/CMakeCache.txt" ] || cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF >/dev/null
cmake --build "$build" --target llama -j "$(nproc)" >/dev/null
lib="$(dirname "$(find "$build" -name 'libllama.so' | head -1)")"

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
g++ -O1 -std=c++17 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" \
    "$here/logits.cpp" -o "$tmp/logits" -L"$lib" -lllama -Wl,-rpath,"$lib"

tokens="$(cat "$here/tokens.txt")"
ggml="$lib/libggml-base.so"

# logits MODEL OUT: llama.cpp's logits, and a check that it agrees with itself
# when the same tokens go one at a time, within LIMIT.
logits() {
    # shellcheck disable=SC2086
    "$tmp/logits" "$1" "$2" 0 $tokens 2>"$tmp/log" || { tail -20 "$tmp/log" >&2; exit 1; }
    # shellcheck disable=SC2086
    "$tmp/logits" "$1" "$tmp/one.f32" 1 $tokens 2>/dev/null
    python3 - "$3" "$2" "$tmp/one.f32" "$4" <<'PY'
import sys
import numpy as np
a, b = (np.fromfile(p, dtype="<f4") for p in sys.argv[2:4])
d = float(abs(a - b).max())
print(f"{sys.argv[1]}: {a.size} logits within {abs(a).max():.3g}; one batch against one token at a time, largest difference {d:.2g}")
sys.exit(d > float(sys.argv[4]))
PY
}

for variant in tiny window rows; do
    out="$here/$variant"; mkdir -p "$out"
    arg=(); [ "$variant" = tiny ] || arg=("$variant")
    python3 "$here/gen_fixture.py" "$src/gguf-py" "$out/model.gguf" "${arg[@]}"
    logits "$out/model.gguf" "$out/logits.f32" "$variant" 1e-3
done

# The window's model with the lookup's layers, its table in Q5_K as the real
# build's: llama.cpp decodes the rows it reads, so this is the arithmetic.
out="$here/lookup"; mkdir -p "$out"
python3 "$here/gen_fixture.py" "$src/gguf-py" "$out/model.gguf" lookup "$ggml"
logits "$out/model.gguf" "$out/logits.f32" "lookup" 1e-3

# The model in the real build's weight types. Two references: llama.cpp on
# the same weights decoded to f32 (the arithmetic), and on the file as it is
# (ggml's quantized kernels on the CPU, which round the activations too).
out="$here/quant"; mkdir -p "$out"
python3 "$here/gen_fixture.py" "$src/gguf-py" "$out/model.gguf" quant "$ggml"
python3 "$here/gen_fixture.py" "$src/gguf-py" "$tmp/decoded.gguf" quant "$ggml" decoded
logits "$tmp/decoded.gguf" "$out/logits-decoded.f32" "quant, decoded to f32" 1e-3
logits "$out/model.gguf" "$out/logits.f32" "quant, ggml's kernels" 1
python3 - "$out/logits-decoded.f32" "$out/logits.f32" <<'PY'
import sys
import numpy as np
a, b = (np.fromfile(p, dtype="<f4").reshape(-1, 40) for p in sys.argv[1:3])
print(f"quant: ggml's kernels against the decoded weights, largest difference {abs(a - b).max():.2g}; "
      f"the highest logit the same at {(a.argmax(1) == b.argmax(1)).sum()} of {len(a)} tokens")
PY
