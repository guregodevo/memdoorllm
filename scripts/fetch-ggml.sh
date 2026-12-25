#!/usr/bin/env bash
# scripts/fetch-ggml.sh — the ggml libraries memdoorllm's ggml backend links, at
# llama.cpp's pinned tag: on a Mac the prebuilt ones from its release plus the
# matching headers from the source tarball. Into ggml/third_party/<platform>/
# (gitignored); idempotent.
#
# Linux builds from source: llama.cpp's Linux release carries the CPU
# kernels only as per-microarchitecture variants loaded at run time
# (libggml-cpu-haswell.so, -zen4.so, ...), never the libggml-cpu.so the
# backend links, so the ggml libraries are built here from the same tag with
# cmake, for AVX2 (any x86-64 of the last ten years, a GitHub runner
# included; not -march=native, so a cached build runs on the next machine).
# --cuda (Linux with an NVIDIA GPU) adds the CUDA kernels with the toolkit on
# the machine (a Deep Learning VM has both); the backend loads
# libggml-cuda.so at run time (MEMDOORLLM_GGML_DEVICE=gpu).
# --static builds the CPU kernels as static archives, ggml's own thread pool
# in place of OpenMP: memdoorllm links them in and ships as one file (the
# release; a CI job downloads it and runs it, nothing beside it).
set -euo pipefail
TAG=${GGML_TAG:-b13070}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [ "$(uname -s)" = Linux ]; then
	cuda=; static=; native=
	for a in "${@}"; do case "$a" in --cuda) cuda=1 ;; --static) static=1 ;; --native) native=1 ;; esac; done
	command -v cmake >/dev/null || { echo "cmake is needed to build ggml on Linux" >&2; exit 1; }
	[ -z "$cuda" ] || command -v nvcc >/dev/null || { echo "nvcc (the CUDA toolkit) is needed" >&2; exit 1; }
	DEST="$ROOT/ggml/third_party/ubuntu-$(uname -m | sed 's/x86_64/x64/;s/aarch64/arm64/')"
	# A CUDA build carries memdoorllm's patches to ggml-cuda (scripts/ggml-patches/,
	# each a script editing the source; the tag names them, so a change
	# rebuilds): gdn-inplace, the gated delta net's state written in place.
	patches=(); [ -n "$cuda" ] && patches=("$ROOT"/scripts/ggml-patches/*.py)
	# The flavor hashes the scripts and the files they copy in (ggml-patches/<name>/), so a change to either rebuilds.
	# --native is a flavor of its own: the build then matches this host's CPU and does not run on another.
	flavor=cpu; [ -n "$cuda" ] && flavor=cuda-$(cat "${patches[@]}" $(find "$ROOT"/scripts/ggml-patches -mindepth 2 -type f | sort) | cksum | cut -d' ' -f1); [ -n "$static" ] && flavor=cpu-static; [ -n "$native" ] && flavor="$flavor-native"
	if [ -f "$DEST/.tag" ] && [ "$(cat "$DEST/.tag")" = "$TAG-$flavor" ]; then
		exit 0
	fi
	# A rented box given the build a box of its architecture made before (scripts/box-cache.sh, keyed by this tag:
	# box.sh copies it in) takes it; without one it builds as below.
	if [ -n "$cuda" ] && { [ -d "${BOX_CACHE_IN:-/root/box-cache-in}" ] || [ -n "${BOX_CACHE_URL:-}" ]; } &&
		"$ROOT/scripts/box-cache.sh" fetch-ggml "$DEST" "$TAG-$flavor" && [ "$(cat "$DEST/.tag" 2>/dev/null)" = "$TAG-$flavor" ]; then
		exit 0
	fi
	rm -rf "$DEST/lib" && mkdir -p "$DEST/lib" "$DEST/include"
	# The source and the build live under the repo (gitignored), not /tmp: a
	# machine stopped mid-build resumes where it was instead of starting over.
	tmp="$ROOT/ggml/third_party/build-$flavor-$TAG"
	mkdir -p "$tmp"
	[ -d "$tmp"/llama.cpp-* ] || curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz" | tar -xz -C "$tmp"
	src=$(echo "$tmp"/llama.cpp-*)
	for p in "${patches[@]}"; do python3 "$p" "$src"; done
	# ggml's own CMake does not configure standalone inside the llama.cpp
	# tree (no ggml.pc.in there); the root configures with everything but
	# ggml switched off, and only the ggml targets are built.
	# One CUDA architecture, the GPU in the machine as nvidia-smi reports it
	# (GGML_CUDA_ARCH names others, e.g. "75;86;89"; cmake 3.22 has no
	# "native"): every fattn template instance otherwise compiles once per
	# architecture, an hour on four cores.
	gpu=(); targets=(ggml ggml-base ggml-cpu); shared=ON; omp=ON
	[ -n "$static" ] && shared=OFF omp=OFF
	# Not -march=native, so a build runs on the next machine: AVX2 on x86 (the
	# default without it); on ARM the dot-product extension (Graviton2 and
	# newer, a Raspberry Pi 5, GitHub's ARM runners), which the Q4_K kernels
	# need: the baseline build has none and memdoorllm falls back to Q4_1.
	# --native builds for this host's CPU instead: an x86 host without AVX2
	# (a Xeon E5-2697 v2, AVX only) SIGILLs in the AVX2 build at the first
	# ggml call (memdoorllm#530); the libraries then load on this machine
	# alone, so a shared cache must key on the host too.
	arm=(); [ "$(uname -m)" = aarch64 ] && arm=(-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod)
	nat=(-DGGML_NATIVE=OFF); [ -n "$native" ] && nat=(-DGGML_NATIVE=ON)
	if [ -n "$cuda" ]; then
		gpu=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${GGML_CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')}")
		targets+=(ggml-cuda)
	fi
	cmake -S "$src" -B "$tmp/build" "${gpu[@]}" "${arm[@]}" "${nat[@]}" -DBUILD_SHARED_LIBS=$shared -DGGML_OPENMP=$omp \
		-DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_BUILD_TYPE=Release \
		-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF >/dev/null
	cmake --build "$tmp/build" --config Release -j"$(nproc)" --target "${targets[@]}" 2>&1 | tail -3
	find "$tmp/build" \( -name 'libggml*.so*' -o -name 'libggml*.a' \) -exec cp -a {} "$DEST/lib/" \;
	cp "$src"/ggml/include/*.h "$DEST/include/"
	echo "$TAG-$flavor" > "$DEST/.tag"
	echo "✓ ggml $TAG ($flavor) → $DEST ($(ls "$DEST/lib" | wc -l | tr -d ' ') libraries)"
	exit 0
fi
case "$(uname -s)-$(uname -m)" in
	Darwin-arm64) PLATFORM=macos-arm64 ;;
	*) echo "no prebuilt ggml for $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac
DEST="$ROOT/ggml/third_party/$PLATFORM"
if [ -f "$DEST/.tag" ] && [ "$(cat "$DEST/.tag")" = "$TAG" ]; then
	exit 0
fi
rm -rf "$DEST" && mkdir -p "$DEST/lib" "$DEST/include"
tmp=$(mktemp -d)
curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/llama-$TAG-bin-$PLATFORM.tar.gz" | tar -xz -C "$tmp"
find "$tmp" \( -name 'libggml*.dylib' -o -name 'libggml*.so*' \) -exec cp -a {} "$DEST/lib/" \;
mkdir -p "$tmp/src"
curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz" | tar -xz -C "$tmp/src"
cp "$tmp"/src/llama.cpp-*/ggml/include/*.h "$DEST/include/"
rm -rf "$tmp"
echo "$TAG" > "$DEST/.tag"
echo "✓ ggml $TAG → $DEST ($(ls "$DEST/lib" | wc -l | tr -d ' ') libraries)"
