#!/bin/bash
# box.sh MODEL [REF] [-- gpudoor filters]: box-check.sh on a box rented for it, from this Mac, start to end. gpudoor rents
# the cheapest offer the filters match (e.g. --gpu "RTX 3090,RTX 4090" --min-gpu-ram 24 --max-price 0.4) and builds
# this checkout's commit there with its memdoorllm recipe, the model downloaded at its revision; box-check.sh runs under
# nohup, its output is copied here as it comes (BOX_OUT, ./box-check-ID.out), and the box is destroyed at the end, on
# an error too (BOX_KEEP=1 stops it and keeps its disk, billed, for another run). REF as box-check.sh takes it. The
# commit must be pushed: the box clones it from GitHub. GPUDOOR the gpudoor binary (gpudoor); the vast.ai key is
# VAST_API_KEY, or gpudoor's own file.
set -uo pipefail
MODEL=${1:?usage: box.sh MODEL [REF] [-- gpudoor filters]}; shift
REF=""; [ $# -gt 0 ] && [ "$1" != "--" ] && { REF=$1; shift; }; [ "${1:-}" = "--" ] && shift
G=${GPUDOOR:-gpudoor}; SHA=$(git rev-parse HEAD)
git branch -r --contains "$SHA" | grep -q . || { echo "box.sh: push $SHA first, the box clones it from GitHub"; exit 1; }
echo "credit before: $($G credit)"
id=""
end() {
  [ -n "$id" ] || return
  if [ "${BOX_KEEP:-}" = 1 ]; then $G stop --keep "$id"; else $G rm "$id"; fi
  echo "credit after: $($G credit)"
}
trap end EXIT
up=$($G up --disk "${BOX_DISK:-50}" --with memdoorllm --memdoorllm-ref "$SHA" --model "$MODEL" --label box-check "$@" 2>&1 | tee /dev/stderr)
id=$(echo "$up" | sed -n 's/^instance \([0-9]*\) .*rented from offer.*/\1/p' | head -1)
[ -n "$id" ] || { echo "box.sh: nothing rented"; exit 1; }
# up gives up after 30 min; a setup still building or downloading is waited for.
echo "$up" | grep -q "^setup done" || $G wait "$id" --timeout 90m || exit 1
$G ssh "$id" "cd /root/memdoorllm && setsid nohup bash scripts/bench/box-check.sh '$MODEL' '$REF' > /root/box-check.out 2>&1 < /dev/null &" || exit 1
out=${BOX_OUT:-./box-check-$id.out}; : > "$out"; n=0
while sleep 60; do
  $G ssh "$id" "tail -n +$((n+1)) /root/box-check.out" 2>/dev/null | grep -v -i -E "welcome to vast|have fun" > "$out.new" || [ $? = 1 ] || continue
  tee -a "$out" < "$out.new"; n=$(( n + $(wc -l < "$out.new") ))
  grep -q BOX_CHECK_DONE "$out" && break
done
rm -f "$out.new"
