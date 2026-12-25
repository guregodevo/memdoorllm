#!/usr/bin/env bash
#
# Ensure the platform-appropriate libtokenizers.a exists before `go build`.
#
# tokenizer/tokenizer.go links the HuggingFace tokenizers C library via cgo.
# Its LDFLAGS resolve the archive per platform:
#   darwin        -> lib/libtokenizers.a             (gitignored)
#   linux/amd64   -> lib/linux-amd64/libtokenizers.a  (gitignored)
#   linux/arm64   -> lib/linux-arm64/libtokenizers.a  (gitignored)
#
# All three archives are gitignored (the 39 MB darwin one used to be committed;
# untracked 2026-08-28 to keep it out of every clone). A fresh checkout has no
# lib and the build fails at link with `cannot find -ltokenizers`. This script
# provisions it: try the prebuilt release first, and fall back to building from
# source with cargo — the fallback that works in networks where the GitHub
# release asset is blocked but crates.io is reachable.
#
# The archive is installed without the LLVM bitcode its Rust objects carry
# (.llvmbc and .llvmcmd on Linux, __LLVM,__bitcode and __LLVM,__cmdline on
# macOS): Go 1.26.11 and 1.27.4 refuse a library with LTO sections in #cgo
# LDFLAGS ("disallowed LTO section"), on both systems (2026-12-01). Stripped,
# README.md tokenizes to the same 7,240 ids. Linux strips with objcopy, macOS
# with llvm-objcopy (PATH, Homebrew's llvm, or rustup's llvm-tools, which this
# script adds when rustup is there and no llvm-objcopy is).
#
# Idempotent: exits immediately when the archive is already present and whole.
# The archive is written to its place only once it is complete, and its size
# is kept beside it (libtokenizers.a.ok): a download cut off midway used to
# leave a partial archive there, which every later run took as present and
# the linker refused ("file too short", 2026-11-28, a vast host).
set -euo pipefail

TOK_VERSION="v1.27.0"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

os="$(uname -s)"
arch="$(uname -m)"
case "$arch" in
	x86_64 | amd64) arch="amd64" ;;
	arm64 | aarch64) arch="arm64" ;;
	*) echo "✗ unsupported arch: $arch" >&2; exit 1 ;;
esac

case "$os" in
	Darwin) dest_dir="$REPO_ROOT/lib" ;;
	Linux) dest_dir="$REPO_ROOT/lib/linux-$arch" ;;
	*) echo "✗ unsupported OS: $os" >&2; exit 1 ;;
esac
dest="$dest_dir/libtokenizers.a"
mkdir -p "$dest_dir"

stamp="$dest.ok"
size() { wc -c < "$1" | tr -d ' '; }
# The stamp names the archive's size and that it was stripped: one installed
# before the strip (its stamp the size alone) is fetched again.
mark() { echo "$(size "$1") stripped"; }

# objcopy_for is the tool that removes sections from this system's archives.
objcopy_for() {
	if [ "$os" = Linux ]; then
		command -v objcopy || command -v llvm-objcopy || return 1
		return 0
	fi
	command -v llvm-objcopy && return 0
	for c in /opt/homebrew/opt/llvm/bin/llvm-objcopy /usr/local/opt/llvm/bin/llvm-objcopy; do
		[ -x "$c" ] && echo "$c" && return 0
	done
	find_rustup() { find "${RUSTUP_HOME:-$HOME/.rustup}/toolchains" -name llvm-objcopy -type f 2>/dev/null | head -1; }
	c="$(find_rustup)"
	if [ -z "$c" ] && command -v rustup >/dev/null 2>&1; then
		echo "  adding rustup's llvm-tools for llvm-objcopy" >&2
		rustup component add llvm-tools >&2 && c="$(find_rustup)"
	fi
	[ -n "$c" ] && echo "$c"
}

# strip_lto removes the archive's LLVM bitcode sections in place.
strip_lto() {
	local tool
	tool="$(objcopy_for)" || tool=""
	if [ -z "$tool" ]; then
		echo "✗ no objcopy to strip libtokenizers.a's LLVM bitcode, which Go refuses: on macOS 'rustup component add llvm-tools' or 'brew install llvm'; on Linux binutils" >&2
		exit 1
	fi
	if [ "$os" = Linux ]; then
		"$tool" --remove-section=.llvmbc --remove-section=.llvmcmd "$1"
	else
		"$tool" --remove-section=__LLVM,__bitcode --remove-section=__LLVM,__cmdline "$1"
	fi
}

if [ -s "$dest" ]; then
	if [ "$(cat "$stamp" 2>/dev/null)" = "$(mark "$dest")" ]; then
		echo "✓ libtokenizers.a present ($dest)"
		exit 0
	fi
	# An archive an older run left un-stripped, or a cut-off download: strip
	# the LTO sections in place and stamp it, rather than fetching it again
	# (fetching needs the network: a local build should not). A failed strip
	# leaves it as it was and falls through to the fetch below.
	if ( strip_lto "$dest" ) 2>/dev/null; then
		mark "$dest" > "$stamp"
		echo "✓ libtokenizers.a stripped in place ($dest)"
		exit 0
	fi
fi

# An archive with no matching stamp is one an older run left, or a cut-off
# download: fetch it again. Offline, it is kept as it was. (One whose LTO
# sections were stripped above never gets here: it was stamped and exited.)
unverified=""
[ -s "$dest" ] && unverified=1 && echo "→ libtokenizers.a has no record of a complete install: fetching it again"

# install strips a complete archive, puts it in place in one rename, then
# its stamp.
install() {
	cp "$1" "$dest.tmp" && strip_lto "$dest.tmp" && mv -f "$dest.tmp" "$dest"
	mark "$dest" > "$stamp"
}

work="$(mktemp -d)"
trap 'rm -rf "$work" "$dest.tmp"' EXIT
os_lower="$(echo "$os" | tr '[:upper:]' '[:lower:]')"

# 1) Fast path: the prebuilt release archive, read whole before it is
# unpacked (gzip's length and CRC check refuse a cut-off download).
url="https://github.com/daulet/tokenizers/releases/download/$TOK_VERSION/libtokenizers.$os_lower-$arch.tar.gz"
echo "→ fetching prebuilt libtokenizers ($os_lower-$arch)..."
mkdir -p "$work/fetch"
if curl -fsSL --retry 3 --max-time 120 -o "$work/fetch.tar.gz" "$url" &&
	tar -xzf "$work/fetch.tar.gz" -C "$work/fetch" 2>/dev/null && [ -s "$work/fetch/libtokenizers.a" ]; then
	install "$work/fetch/libtokenizers.a"
	echo "✓ fetched prebuilt libtokenizers.a → $dest"
	exit 0
fi
echo "  prebuilt unavailable — building from source with cargo"

# 2) Fallback: build the static lib from the module-cache source with cargo.
offline() {
	if [ -n "$unverified" ]; then
		echo "  keeping the libtokenizers.a already there: $1" >&2
		exit 0
	fi
	echo "✗ $1" >&2
	exit 1
}
command -v cargo >/dev/null 2>&1 || offline "cargo not found: install Rust (https://rustup.rs) to build libtokenizers from source"
mod_dir="$(cd "$REPO_ROOT" && go list -m -f '{{.Dir}}' github.com/daulet/tokenizers 2>/dev/null || true)"
if [ -z "$mod_dir" ] || [ ! -d "$mod_dir" ]; then
	offline "could not locate the github.com/daulet/tokenizers module (run 'go mod download' first)"
fi

mkdir -p "$work/src"
cp -R "$mod_dir"/. "$work/src"/
chmod -R u+w "$work/src"
# Persist the cargo target dir so a re-run after a partial build is incremental.
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/memdoor-tokenizers-target"
echo "→ cargo build --release -p tokenizers-ffi (first build takes ~1 min)"
(cd "$work/src" && cargo build --release -p tokenizers-ffi)
install "$CARGO_TARGET_DIR/release/libtokenizers_ffi.a"
echo "✓ built libtokenizers.a from source → $dest"
