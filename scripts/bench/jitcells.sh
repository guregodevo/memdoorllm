#!/bin/bash
# jitcells.sh BIN TAG ARMS...: the two cells the JIT work is held to (one stream and a burst of 40, 1,100 words
# in, 512 out), each arm warmed as vs-vllm.sh warms, alternated over two rounds with the same clients and seeds.
# An arm is "name:ENV" for BIN with ENV, or "vl" for vLLM (VLLM, VLLM_MODEL as vs-vllm.sh). Writes
# $BENCH_LOGS/jitcells-TAG.out, then DONE.
source "$(dirname "$0")/lib.sh"; BIN=$1; TAG=$2; shift 2
VLLM=${VLLM:-/root/vv2/bin/vllm}; VM=${VLLM_MODEL:?VLLM_MODEL names vLLM checkpoint}
out=$L/jitcells-$TAG.out; rm -f "$out"
J='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); t=sorted(d["ttfts"]); print("tok/s", d["box_tok_s"], "stream", d["mean_stream"], "first p50", t[len(t)//2])'
echo "$(nvidia-smi --query-gpu=name,power.limit --format=csv,noheader), $M against $VM, $(cd "$HERE" && git log --oneline -1 2>/dev/null)" >> "$out"
stopall() {
  for p in $(ps -eo pid,comm,args | awk -v b="$(basename "$BIN" | cut -c1-15)" '$2==b || $2 ~ /^VLLM/ || ($0 ~ /bin\/vllm serve/ && $2 != "awk") {print $1}'); do kill "$p"; done
  for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 2; done
}
for rep in 1 2; do for arm in "$@"; do
  stopall
  if [ "$arm" = vl ]; then name=vl port=8094 model=m u=usage
    setsid -f "$VLLM" serve "$VM" --served-model-name m --port 8094 --max-model-len 4096 --gpu-memory-utilization 0.92 --max-num-seqs 64 > "$L/jc-vl.log" 2>&1 < /dev/null
  else name=${arm%%:*} port=8093 model=$M u=nousage
    setsid -f env ${arm#*:} "$BIN" serve --host 127.0.0.1 --port 8093 --model "$M" > "$L/jc-$name.log" 2>&1 < /dev/null
  fi
  up $port
  C="python3 $HERE/streams.py $port $model"
  $C 1 1100 64 $u 1 > /dev/null 2>&1; $C 40 1100 64 $u 2 > /dev/null 2>&1; python3 "$HERE/agents.py" $port $model 4 2 32 99 > /dev/null 2>&1
  sd=$((9000+rep*100))
  echo "$name one stream: $($C 1 1100 512 $u $((sd+1)) | python3 -c "$J")" >> "$out"
  echo "$name burst of 40: $($C 40 1100 512 $u $((sd+4)) | python3 -c "$J")" >> "$out"
done; done
stopall
echo DONE >> "$out"
