#!/usr/bin/env bash
# deepseek41/testdata/reference.sh: writes the tiny model and llama.cpp's
# logits for it, the reference memdoorllm's pass is held to.
#
#   bash scripts/fetch-ggml.sh        # once: the pinned llama.cpp's source
#   bash deepseek41/testdata/reference.sh
#
# Builds the pinned llama.cpp's library for the CPU (some minutes the first
# time) and writes, for the whole model (tiny/) and for the same
# sizes with the window's attention alone (window/), model.gguf with
# gen_fixture.py (python3 with numpy) and logits.f32: the logits after each
# token of tokens.txt, [tokens, vocabulary] little-endian f32, the tokens
# decoded in one batch on one thread. No GPU, no download beyond fetch-ggml.sh's.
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
for variant in tiny window; do
    out="$here/$variant"; mkdir -p "$out"
    arg=(); [ "$variant" = window ] && arg=(window)
    python3 "$here/gen_fixture.py" "$src/gguf-py" "$out/model.gguf" "${arg[@]}"
    # shellcheck disable=SC2086
    "$tmp/logits" "$out/model.gguf" "$out/logits.f32" 0 $tokens 2>"$tmp/log" || { tail -20 "$tmp/log" >&2; exit 1; }
    # The same tokens one at a time: the reference agrees with itself.
    # shellcheck disable=SC2086
    "$tmp/logits" "$out/model.gguf" "$tmp/one.f32" 1 $tokens 2>/dev/null
    python3 - "$variant" "$out/logits.f32" "$tmp/one.f32" <<'PY'
import sys
import numpy as np
a, b = (np.fromfile(p, dtype="<f4") for p in sys.argv[2:4])
d = float(abs(a - b).max())
print(f"{sys.argv[1]}: {a.size} logits within {abs(a).max():.3g}; one batch against one token at a time, largest difference {d:.2g}")
sys.exit(d > 1e-3)
PY
done
