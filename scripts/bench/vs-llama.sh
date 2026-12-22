#!/bin/bash
# vs-llama.sh BIN: BIN with no flag against llama.cpp's llama-server on the same host, alternated twice, the same
# loads, clients and seeds as vs-vllm.sh (cells in lib.sh). Writes $BENCH_LOGS/vs-llama.out, then DONE. ~1 h: nohup.
# LLAMA the llama-server executable (/root/llama.cpp/build/bin/llama-server), GGUF its model file, LLAMA_ARGS its
# flags (default: every layer on the device, flash attention, the GGUF's chat template, 8 slots of 8,192 tokens: the
# streams memdoorllm's planner gives a 24 GB card). CELLS the cell function of lib.sh (cells; long for long prompts).
# Every reply runs to its max_tokens on both servers (ignore_eos): the same work.
# Both servers on one card (CUDA_VISIBLE_DEVICES, default 0): llama-server splits its layers over every card it
# sees (on 2x RTX 3090 its peak was 11.2 GB a card for a 20.5 GB model), memdoorllm takes one.
source "$(dirname "$0")/lib.sh"; BIN=$1; export IGNORE_EOS=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}; CELLS=${CELLS:-cells}
LLAMA=${LLAMA:-/root/llama.cpp/build/bin/llama-server}
LLAMA_ARGS=${LLAMA_ARGS:--ngl 999 -fa on --jinja -np 8 -c 65536}; LLAMA_ARGS="$LLAMA_ARGS --metrics" # agents.py counts tokens from /metrics
out=$L/vs-llama.out; rm -f "$out"
echo "$(nvidia-smi --query-gpu=name,power.limit --format=csv,noheader), $(lscpu | grep "Model name" | sed "s/.*: *//"), llama.cpp $(cd "$(dirname "$LLAMA")/../.." && git log --oneline -1 2>/dev/null), $LLAMA_ARGS" >> "$out"
stopall() {
  for p in $(ps -eo pid,comm | awk -v b="$(basename "$BIN" | cut -c1-15)" '$2==b || $2=="llama-server" {print $1}'); do kill "$p"; done
  for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 500 ] && break; sleep 2; done
}
for rep in 1 2; do for srv in md lc; do
  stopall
  if [ $srv = md ]; then port=8093; model=$M; u=nousage
    setsid -f "$BIN" serve --host 127.0.0.1 --port 8093 --model "$M" > "$L/vs-md.log" 2>&1 < /dev/null
  else port=8095; model=m; u=usage
    setsid -f "$LLAMA" -m "$GGUF" --alias m --host 127.0.0.1 --port 8095 $LLAMA_ARGS > "$L/vs-lc.log" 2>&1 < /dev/null
  fi
  up $port || { echo "$srv: did not start ($(grep -a -m1 -i "error" "$L/vs-$srv.log" | cut -c1-200))" >> "$out"; continue; }
  warm $port $model $u "$L/vs-$srv.log" 2>> "$out"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$L/vs-$srv.mem" 2>&1 & nv=$!
  $CELLS $port $model $u $((9000+rep*100)) $srv >> "$out"
  kill $nv
  echo "$srv: device peak $(sort -n "$L/vs-$srv.mem" | tail -1) MiB, load $(cut -d" " -f1 /proc/loadavg)" >> "$out"
done; done
stopall; echo DONE >> "$out"
