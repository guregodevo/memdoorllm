#!/bin/sh
# memdoorllm install: into ~/.local/bin, checked against the release's sha256.
# A janis link to the same binary is kept for one release, for scripts that call memdoorllm.
#
#   curl -fsSL https://github.com/guregodevo/memdoorllm/releases/latest/download/install.sh | sh
#
# MEMDOORLLM_VERSION=v0.1.2 pins a release (default: the latest); MEMDOORLLM_INSTALL_DIR
# changes where the binary goes. The JANIS_ names of these settings still work.
# Linux (amd64, arm64): one file. macOS (Apple silicon): the binary, and the three
# MLX files it loads into ../lib/memdoorllm beside it (~/.local/lib/memdoorllm). Nothing else
# is installed or changed.
# MEMDOORLLM_CUDA=1 (Linux amd64 with an NVIDIA GPU and the CUDA 12 runtime) takes
# the build with ggml's CUDA kernels: the binary, and the ggml libraries into
# ../lib/memdoorllm. memdoorllm serve takes the GPU when the CUDA library finds one.
set -eu

repo=https://github.com/guregodevo/memdoorllm
version=${MEMDOORLLM_VERSION:-${JANIS_VERSION:-latest}}
dir=${MEMDOORLLM_INSTALL_DIR:-${JANIS_INSTALL_DIR:-$HOME/.local/bin}}
cuda=${MEMDOORLLM_CUDA:-${JANIS_CUDA:-}}

case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=darwin ;;
  *) echo "memdoorllm runs on Linux and macOS, not $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64|amd64) arch=amd64 ;;
  aarch64|arm64) arch=arm64 ;;
  *) echo "no memdoorllm build for $(uname -m): amd64 and arm64 only" >&2; exit 1 ;;
esac
if [ "$os" = darwin ]; then
  [ "$arch" = arm64 ] || { echo "memdoorllm on a Mac needs Apple silicon (MLX has no Metal on Intel): $repo#build" >&2; exit 1; }
  asset=memdoorllm-darwin-arm64.tar.gz
elif [ "$cuda" = 1 ]; then
  [ "$arch" = amd64 ] || { echo "the CUDA build is for linux/amd64 only" >&2; exit 1; }
  asset=memdoorllm-linux-amd64-cuda.tar.gz
else
  asset=memdoorllm-linux-$arch
fi
if [ "$version" = latest ]; then base=$repo/releases/latest/download
else base=$repo/releases/download/$version; fi
if command -v sha256sum >/dev/null 2>&1; then sha256() { sha256sum "$1"; }
else sha256() { shasum -a 256 "$1"; }; fi

# fetch FILE URL, up to 5 tries 3 s apart: a GitHub download can break
# mid-stream (curl 92, HTTP/2 PROTOCOL_ERROR). A loop, not --retry-all-errors,
# which curl before 7.71 does not know.
fetch() {
  n=1
  until curl -fsSL -o "$1" "$2"; do
    [ "$n" -ge 5 ] && { echo "memdoorllm: $2 failed 5 times" >&2; return 1; }
    n=$((n + 1)); sleep 3
  done
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fetch "$tmp/$asset" "$base/$asset"
fetch "$tmp/$asset.sha256" "$base/$asset.sha256"
want=$(cut -d' ' -f1 < "$tmp/$asset.sha256")
got=$(sha256 "$tmp/$asset" | cut -d' ' -f1)
[ "$want" = "$got" ] || { echo "sha256 mismatch for $asset: want $want, got $got" >&2; exit 1; }

mkdir -p "$dir"
if [ "$os" = darwin ]; then
  # The binary looks for the libraries beside itself, then in ../lib/memdoorllm.
  libdir=$(cd "$dir/.." && pwd)/lib/memdoorllm
  mkdir -p "$libdir" "$tmp/x"
  tar -xzf "$tmp/$asset" -C "$tmp/x"
  mv "$tmp/x/libmlx.dylib" "$tmp/x/libmlxc.dylib" "$tmp/x/mlx.metallib" "$libdir/"
  mv "$tmp/x/memdoorllm" "$dir/memdoorllm"
  placed="$dir/memdoorllm (MLX in $libdir)"
elif [ "$cuda" = 1 ]; then
  libdir=$(cd "$dir/.." && pwd)/lib/memdoorllm
  mkdir -p "$libdir" "$tmp/x"
  tar -xzf "$tmp/$asset" -C "$tmp/x"
  rm -f "$libdir"/libggml*.so*
  mv "$tmp/x"/libggml*.so* "$libdir/"
  mv "$tmp/x/memdoorllm" "$dir/memdoorllm"
  placed="$dir/memdoorllm (ggml with CUDA in $libdir)"
else
  chmod +x "$tmp/$asset"
  mv "$tmp/$asset" "$dir/memdoorllm"
  placed="$dir/memdoorllm"
fi
ln -sf memdoorllm "$dir/janis"
echo "✓ memdoorllm ($version, $os/$arch) → $placed · memdoorllm link kept · sha256 verified"
case ":$PATH:" in
  *":$dir:"*) ;;
  *) echo "  $dir is not on PATH: export PATH=\"$dir:\$PATH\"" ;;
esac
echo "  memdoorllm serve --detach   pulls the model that fits this machine, serves it on 127.0.0.1:8090/v1"
echo "                              by RAM: 32 GB and up Qwen3.8-27B, 16 GB Qwen3.5-9B, less Qwen3-4B"
