#!/usr/bin/env bash
# scripts/bundle-cuda.sh <out.tar.gz> — memdoorllm for Linux with an NVIDIA GPU as
# one archive, so a rented box downloads it instead of building ggml's CUDA
# kernels (about 20 minutes on four cores).
#
# ggml's CUDA backend is a shared library the binary loads at run time, so
# the release ships the binary with the four ggml libraries. The binary
# looks for them, in this order:
#   1. beside itself      the archive as extracted
#   2. ../lib/memdoorllm       where install.sh puts them (~/.local/lib/memdoorllm)
# Each library finds the others beside itself (patchelf: cmake leaves the
# build directory in them).
# The host brings the CUDA 12 runtime (libcudart, libcublas: any nvidia/cuda
# runtime or devel image), the driver's libcuda and libgomp: without them the
# binary does not start. With them and no GPU, memdoorllm runs on the CPU.
#
# GGML_CUDA_ARCH names the GPU architectures compiled in (default below:
# A100, RTX 30 and A6000, RTX 40 and Ada and L40S, H100, RTX 50). Each one
# adds its own copy of every kernel to the build time and the file.
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 <out.tar.gz>" >&2; exit 1; }
[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { echo "✗ the CUDA bundle builds on Linux x86-64 only" >&2; exit 1; }
mkdir -p "$(dirname "$1")"
out=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
libs=$root/ggml/third_party/ubuntu-x64/lib

command -v patchelf >/dev/null || { echo "✗ patchelf is needed (apt-get install patchelf)" >&2; exit 1; }

export GGML_CUDA_ARCH=${GGML_CUDA_ARCH:-"80;86;89;90;120"}
bash "$root/scripts/fetch-ggml.sh" --cuda
[ -f "$libs/libggml-cuda.so" ] || { echo "✗ $libs/libggml-cuda.so is missing" >&2; exit 1; }

# libggml-cuda needs the driver's libcuda, which a build container without a
# GPU has only as the toolkit's compat copy: the link is told where it is.
work=$(mktemp -d)
trap 'rm -rf "$work"; [ -d "$libs.aside" ] && mv "$libs.aside" "$libs"' EXIT
(cd "$root" && go build -tags ggml -trimpath \
	-ldflags "-s -w -X main.version=${VERSION:-dev} -extldflags '-Wl,-rpath,\$ORIGIN -Wl,-rpath,\$ORIGIN/../lib/memdoorllm -Wl,-rpath-link,/usr/local/cuda/compat'" \
	-o "$work/memdoorllm" ./cmd/memdoorllm)
cp -a "$libs"/libggml*.so* "$work/"
for f in "$work"/libggml*.so*; do
	[ -L "$f" ] || patchelf --set-rpath '$ORIGIN' "$f"
done

# The archive must run without the tree it was built in: the build's own
# library directory is moved aside while the extracted binary starts.
mv "$libs" "$libs.aside"
# Without a driver the compat libcuda stands in, as at the link.
compat=; ldconfig -p | grep 'libcuda\.so\.1' >/dev/null || compat=/usr/local/cuda/compat
(cd "$work" && LD_LIBRARY_PATH=$compat ./memdoorllm version)
mv "$libs.aside" "$libs"

(cd "$work" && tar -czf "$out" memdoorllm libggml*.so*)
echo "✓ $out: memdoorllm and $(cd "$work" && ls libggml*.so* | tr '\n' ' ')(CUDA architectures $GGML_CUDA_ARCH, $(du -h "$out" | cut -f1))"
