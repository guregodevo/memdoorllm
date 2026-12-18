#!/bin/bash
# vs-vllm.sh BIN: BIN with no flag against vLLM on the same host, alternated twice, the same clients and seeds for
# both in a round, temperature 1.0, no top-k: one stream, 4 streams, a burst of 8, a burst of 40, 40 short, 12 short,
# 20 arrivals one a second, 8 agents. Writes $BENCH_LOGS/vs-vllm.out, then DONE. Takes ~1 h: run it under nohup.
# VLLM the vllm executable (/root/vv2/bin/vllm), VLLM_MODEL its checkpoint (thinkingmachines/Inkling-2-Mini), VLLM_ARGS
# more flags for it (Qwen4: --trust-remote-code --reasoning-parser qwen4).
source "$(dirname "$0")/lib.sh"; BIN=$1
VLLM=${VLLM:-/root/vv2/bin/vllm}; VM=${VLLM_MODEL:-thinkingmachines/Inkling-2-Mini}
out=$L/vs-vllm.out; rm -f "$out"
J='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); t=sorted(d["ttfts"]); print("tok/s", d["box_tok_s"], "stream", d["mean_stream"], "first token p50", t[len(t)//2], "max", t[-1])'
S='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); print(" ".join(f"{k} {d[k]}" for k in ("box_tok_s","wall","ttft_p50","ttft_max","stream_longest_gap_p50") if k in d))'
echo "$(nvidia-smi --query-gpu=name,power.limit --format=csv,noheader), $(lscpu | grep "Model name" | sed "s/.*: *//"), $(cd "$HERE" && git log --oneline -1 2>/dev/null)" >> "$out"
stopall() {
  for p in $(ps -eo pid,comm,args | awk -v b="$(basename "$BIN" | cut -c1-15)" '$2==b || $2 ~ /^VLLM/ || ($0 ~ /bin\/vllm serve/ && $2 != "awk") {print $1}'); do kill "$p"; done
  for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 2; done
}
for rep in 1 2; do for srv in md vl; do
  stopall
  if [ $srv = md ]; then port=8093; model=$M; u=nousage
    setsid -f "$BIN" serve --host 127.0.0.1 --port 8093 --model "$M" > "$L/vs-md.log" 2>&1 < /dev/null
  else port=8094; model=m; u=usage
    setsid -f "$VLLM" serve "$VM" --served-model-name m --port 8094 --max-model-len 4096 --gpu-memory-utilization 0.92 --max-num-seqs 64 $VLLM_ARGS > "$L/vs-vl.log" 2>&1 < /dev/null
  fi
  up $port || { echo "$srv: did not start ($(grep -a -m1 -i "error" "$L/vs-$srv.log" | cut -c1-200))" >> "$out"; continue; }
  C="python3 $HERE/streams.py $port $model"
  warm $port $model $u "$L/vs-$srv.log" 2>> "$out"
  sd=$((9000+rep*100))
  echo "$srv one stream: $($C 1 1100 512 $u $((sd+1)) | python3 -c "$J")" >> "$out"
  echo "$srv 4 streams: $($C 4 1100 512 $u $((sd+2)) | python3 -c "$J")" >> "$out"
  echo "$srv burst of 8: $($C 8 1100 512 $u $((sd+3)) | python3 -c "$J")" >> "$out"
  echo "$srv burst of 40: $($C 40 1100 512 $u $((sd+4)) | python3 -c "$J")" >> "$out"
  echo "$srv 40 short: $($C 40 100 500 $u $((sd+5)) | python3 -c "$J")" >> "$out"
  echo "$srv 12 short: $($C 12 100 500 $u $((sd+6)) | python3 -c "$J")" >> "$out"
  echo "$srv 20 one every 1.0 s: $(STAGGER_SEED=$((sd+7)) python3 "$HERE/arrivals.py" $port $model 20 1.0 1100 512 $u 2>&1 | python3 -c "$S")" >> "$out"
  echo "$srv 8 agents: $(python3 "$HERE/agents.py" $port $model 8 6 96 $((sd+8)) 2>&1 | tail -1)" >> "$out"
  echo "$srv: device $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), load $(cut -d" " -f1 /proc/loadavg)" >> "$out"
done; done
stopall; echo DONE >> "$out"
