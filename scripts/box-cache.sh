#!/bin/bash
# box-cache.sh fetch-ggml DEST KEY | fetch-jit | pack OUT: what a rented box builds once for its card, kept so the next
# box of that card does not build it again:
#   ggml-KEY-smCC.tgz  fetch-ggml.sh --cuda's output (KEY is its .tag: llama.cpp's tag and the patches' hash; CC the
#                      architecture built), the libraries each finding the others beside itself ($ORIGIN): ~8 min of
#                      build on a box, 53 MB.
#   jit-GPU.tgz        the JIT's cache: its images (each keyed by architecture and NVRTC inside) and its plans, timed
#                      on this card model (GPU, e.g. RTX-3090): Muse's first start warmed 682 s on an RTX 3090, 44 s
#                      with its plans; the ggml tests compile ~3,000 images (27 min) on a fresh cache. 42 MB.
# The archives are kept privately, on the machine that rents (box.sh: ~/.cache/memdoorllm/box-cache), and copied into
# the box's IN (BOX_CACHE_IN, /root/box-cache-in) before its build; BOX_CACHE_URL, if set, is a further place to read
# them from. fetch-ggml extracts KEY's archive into DEST if there is one (fetch-ggml.sh then checks its .tag);
# fetch-jit merges the card's archive into the JIT's cache; pack writes both into OUT for box.sh to take back.
IN=${BOX_CACHE_IN:-/root/box-cache-in}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cc() { [ -n "${GGML_CUDA_ARCH:-}" ] && echo "${GGML_CUDA_ARCH//;/-}" || nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.'; }
gpu() { nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/GeForce //; s/[^A-Za-z0-9]\{1,\}/-/g; s/-$//'; }
# get NAME: the archive from IN, else from BOX_CACHE_URL, to stdout.
get() { if [ -f "$IN/$1" ]; then cat "$IN/$1"; elif [ -n "${BOX_CACHE_URL:-}" ]; then curl -fsSL --retry 3 "$BOX_CACHE_URL/$1"; else return 1; fi; }
jitdir() { echo "${MEMDOORLLM_JIT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/memdoorllm/jit}"; }
case "${1:-}" in
fetch-ggml)
	DEST=$2 KEY=$3; mkdir -p "$DEST"
	if get "ggml-$KEY-sm$(cc).tgz" > "$DEST/.cache.tgz" 2>/dev/null && tar -xzf "$DEST/.cache.tgz" -C "$DEST"; then
		rm -f "$DEST/.cache.tgz"; echo "ggml $KEY for sm$(cc) from the box cache"
	else
		rm -f "$DEST/.cache.tgz"; exit 1
	fi ;;
fetch-jit)
	d=$(jitdir); mkdir -p "$d"
	get "jit-$(gpu).tgz" 2>/dev/null | tar -xz -C "$d" 2>/dev/null &&
		echo "JIT cache for $(gpu) from the box cache: $(ls "$d" | wc -l) files" || echo "no JIT cache for $(gpu) yet" ;;
pack)
	OUT=$2; mkdir -p "$OUT"
	DEST=$ROOT/ggml/third_party/ubuntu-$(uname -m | sed 's/x86_64/x64/;s/aarch64/arm64/')
	if [ -f "$DEST/.tag" ]; then
		command -v patchelf > /dev/null || { apt-get -qq update && apt-get -qq install -y patchelf; } > /dev/null 2>&1
		t=$(mktemp -d); cp -a "$DEST/lib" "$DEST/include" "$DEST/.tag" "$t/"
		for f in "$t"/lib/*.so*; do [ -L "$f" ] || patchelf --set-rpath '$ORIGIN' "$f"; done
		tar -czf "$OUT/ggml-$(cat "$DEST/.tag")-sm$(cc).tgz" -C "$t" lib include .tag; rm -rf "$t"
	fi
	d=$(jitdir); [ -d "$d" ] && tar -czf "$OUT/jit-$(gpu).tgz" -C "$d" .
	ls -la "$OUT" | awk 'NR>1 && $9 ~ /tgz$/ {print $9, int($5/1048576) " MB"}' ;;
*) echo "usage: box-cache.sh fetch-ggml DEST KEY | fetch-jit | pack OUT" >&2; exit 2 ;;
esac
