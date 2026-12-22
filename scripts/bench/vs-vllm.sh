#!/bin/bash
# vs-vllm.sh BIN: BIN with no flag against vLLM on the same host, alternated twice, the same clients and seeds for
# both in a round, temperature 1.0, no top-k: one stream, 4 streams, a burst of 8, a burst of 40, 40 short, 12 short,
# 20 arrivals one a second, 8 agents. Writes $BENCH_LOGS/vs-vllm.out, then DONE. Takes ~1 h: run it under nohup.
# VLLM the vllm executable (/root/vv2/bin/vllm), VLLM_MODEL its checkpoint (thinkingmachines/Inkling-2-Mini), VLLM_ARGS
# more flags for it (Qwen4: --trust-remote-code --reasoning-parser qwen4).
source "$(dirname "$0")/lib.sh"; BIN=$1
VLLM=${VLLM:-/root/vv2/bin/vllm}; VM=${VLLM_MODEL:-thinkingmachines/Inkling-2-Mini}
out=$L/vs-vllm.out; rm -f "$out"
echo "$(nvidia-smi --query-gpu=name,power.limit --format=csv,noheader), $(lscpu | grep "Model name" | sed "s/.*: *//"), $(cd "$HERE" && git log --oneline -1 2>/dev/null)" >> "$out"
stopall() {
  for p in $(ps -eo pid,comm,args | awk -v b="$(basename "$BIN" | cut -c1-15)" '$2==b || $2 ~ /^VLLM/ || ($0 ~ /bin\/vllm serve/ && $2 != "awk") {print $1}'); do kill "$p"; done
  for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 500 ] && break; sleep 2; done
}
for rep in 1 2; do for srv in md vl; do
  stopall
  if [ $srv = md ]; then port=8093; model=$M; u=nousage
    setsid -f "$BIN" serve --host 127.0.0.1 --port 8093 --model "$M" > "$L/vs-md.log" 2>&1 < /dev/null
  else port=8094; model=m; u=usage
    setsid -f "$VLLM" serve "$VM" --served-model-name m --port 8094 --max-model-len 4096 --gpu-memory-utilization 0.92 --max-num-seqs 64 $VLLM_ARGS > "$L/vs-vl.log" 2>&1 < /dev/null
  fi
  up $port || { echo "$srv: did not start ($(grep -a -m1 -i "error" "$L/vs-$srv.log" | cut -c1-200))" >> "$out"; continue; }
  warm $port $model $u "$L/vs-$srv.log" 2>> "$out"
  cells $port $model $u $((9000+rep*100)) $srv >> "$out"
  echo "$srv: device $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), load $(cut -d" " -f1 /proc/loadavg)" >> "$out"
done; done
stopall; echo DONE >> "$out"
