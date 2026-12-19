#!/bin/bash
# box.sh MODEL [REF] [-- gpudoor filters]: box-check.sh on a box rented for it, from this Mac, start to end. gpudoor rents
# the cheapest offer the filters match (e.g. --gpu "RTX 3090,RTX 4090" --min-gpu-ram 24 --max-price 0.4), one box at
# a time: nothing is rented while the account holds another instance. The box cache this Mac keeps for the card
# (BOX_CACHE, ~/.cache/memdoorllm/box-cache: ggml's build for its architecture, the JIT's cache for its model;
# scripts/box-cache.sh) is copied in, then gpudoor's memdoorllm recipe builds this checkout's commit there, skipping what
# the cache holds, the model downloaded at its revision; box-check.sh runs under nohup, its output copied here as it
# comes (BOX_OUT, ./box-check-ID.out); what the box built is taken back into the cache; and the box is destroyed at
# the end, on an error too (BOX_KEEP=1 stops it and keeps its disk, billed). REF as box-check.sh takes it. The commit
# must be pushed: the box clones it from GitHub. GPUDOOR the gpudoor binary (gpudoor); the vast.ai key is
# VAST_API_KEY, or gpudoor's own file. BOX_SCRIPT another script of scripts/bench to run in place of box-check.sh,
# given MODEL and REF (profile.sh); BOX_ID an instance already rented to run on, in place of renting one.
set -uo pipefail
MODEL=${1:?usage: box.sh MODEL [REF] [-- gpudoor filters]}; shift
REF=""; [ $# -gt 0 ] && [ "$1" != "--" ] && { REF=$1; shift; }; [ "${1:-}" = "--" ] && shift
G=${GPUDOOR:-gpudoor}; SHA=$(git rev-parse HEAD)
git branch -r --contains "$SHA" | grep -q . || { echo "box.sh: push $SHA first, the box clones it from GitHub"; exit 1; }
# One box at a time: nothing is rented while the account holds another instance, running or stopped.
others=$($G ls | awk -v me="${BOX_ID:-}" 'NR>1 && $1 ~ /^[0-9]+$/ && $1 != me {print $1" "$3}')
[ -z "$others" ] || { echo "box.sh: the account already holds an instance ($others): one box at a time"; exit 1; }
echo "credit before: $($G credit)"
id=""
# keep: what box-check.sh packed (/root/box-cache), back into this Mac's cache: a ggml build it has not, and the card's
# JIT cache, which holds what it was given at the start and what it added.
keep() {
  local f names
  names=$($G ssh "$id" "ls /root/box-cache 2>/dev/null" 2>/dev/null | grep -E '^(ggml|jit)-.*\.tgz$') || return
  for f in $names; do
    case $f in ggml-*) [ -f "$C/$f" ] && continue ;; esac
    $G ssh "$id" "cat /root/box-cache/$f" 2>/dev/null > "$C/$f.new" && [ -s "$C/$f.new" ] && mv "$C/$f.new" "$C/$f" && echo "box cache: $f kept"
    rm -f "$C/$f.new"
  done
}
end() {
  [ -n "$id" ] || return
  keep
  if [ "${BOX_KEEP:-}" = 1 ]; then $G stop --keep "$id"; else $G rm "$id"; fi
  echo "credit after: $($G credit)"
}
trap end EXIT
C=${BOX_CACHE:-$HOME/.cache/memdoorllm/box-cache}; mkdir -p "$C"
if [ -n "${BOX_ID:-}" ]; then id=$BOX_ID; else
  up=$($G up --image nvidia/cuda:12.9.1-devel-ubuntu22.04 --disk "${BOX_DISK:-50}" --label box-check "$@" 2>&1 | tee /dev/stderr)
  id=$(echo "$up" | sed -n 's/^instance \([0-9]*\) .*rented from offer.*/\1/p' | head -1)
fi
[ -n "$id" ] || { echo "box.sh: nothing rented"; exit 1; }
# The card's archives go in before the build: ggml for its architecture, the JIT's cache for its model.
card=$($G ssh "$id" "nvidia-smi --query-gpu=compute_cap,name --format=csv,noheader | head -1" 2>/dev/null | grep -v -i -E "welcome|have fun" | tail -1)
cc=$(echo "$card" | cut -d, -f1 | tr -d ' .'); gpu=$(echo "$card" | cut -d, -f2- | sed 's/^ *//; s/NVIDIA //; s/GeForce //; s/[^A-Za-z0-9]\{1,\}/-/g; s/-$//')
$G ssh "$id" "mkdir -p /root/box-cache-in" 2>/dev/null
for f in "$C"/ggml-*-sm$cc.tgz "$C/jit-$gpu.tgz"; do
  [ -f "$f" ] && $G ssh "$id" "cat > /root/box-cache-in/$(basename "$f")" < "$f" 2>/dev/null && echo "box cache: $(basename "$f") copied in"
done
# deploy waits for the setup (the build, the model's download) to be done.
$G deploy "$id" --with memdoorllm --memdoorllm-ref "$SHA" --model "$MODEL" --timeout 90m || exit 1
S=${BOX_SCRIPT:-box-check.sh}
$G ssh "$id" "cd /root/memdoorllm && setsid nohup bash -c \"bash scripts/bench/$S '$MODEL' '$REF'; echo BOX_DONE\" > /root/box-check.out 2>&1 < /dev/null &" || exit 1
out=${BOX_OUT:-./box-check-$id.out}; : > "$out"; n=0
while sleep 60; do
  $G ssh "$id" "tail -n +$((n+1)) /root/box-check.out" 2>/dev/null | grep -v -i -E "welcome to vast|have fun" > "$out.new" || [ $? = 1 ] || continue
  tee -a "$out" < "$out.new"; n=$(( n + $(wc -l < "$out.new") ))
  grep -q BOX_DONE "$out" && break
done
rm -f "$out.new"
