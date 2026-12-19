# lib.sh: what the bench scripts share. Sourced, not run.
# MODEL the served model (Inkling-2-Mini-4bit), BENCH_LOGS where logs and traces go (/root).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
M=${MODEL:-Inkling-2-Mini-4bit}
L=${BENCH_LOGS:-/root}
# up PORT: wait until the server answers /health, at most 600 s.
up() { for _ in $(seq 1 600); do curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$1/health" | grep -q 200 && return 0; sleep 1; done; return 1; }
# warm PORT MODEL USAGE LOG: the loads every script warms with (one stream, a burst of 40 and 4 agents, short
# replies, other prompts each pass), passed again until a pass adds no kernel compiled or tuned to the server's LOG
# (memdoorllm's "jit: tuned" and "jit: plan", vLLM's "JIT compilation during inference"), at most 6 passes: a
# server answers /health before it is done warming up (both JIT kernels at their first requests), and a timed cell
# starts after. The passes and seconds go to stderr.
WARMED='jit: tuned|jit: plan|JIT compilation during inference'
warm() {
  local t0=$SECONDS k n0 n1
  for k in 1 2 3 4 5 6; do
    n0=$(grep -aEc "$WARMED" "$4" 2>/dev/null)
    python3 "$HERE/streams.py" $1 $2 1 1100 64 $3 $((100+10*k)) > /dev/null 2>&1
    python3 "$HERE/streams.py" $1 $2 40 1100 64 $3 $((101+10*k)) > /dev/null 2>&1
    python3 "$HERE/agents.py" $1 $2 4 2 32 $((102+10*k)) > /dev/null 2>&1
    n1=$(grep -aEc "$WARMED" "$4" 2>/dev/null)
    [ "${n1:-0}" = "${n0:-0}" ] && break
  done
  echo "warm: $k passes, $((SECONDS-t0)) s, $(grep -aEc "$WARMED" "$4" 2>/dev/null) kernels compiled or tuned" >&2
}
# cells PORT MODEL USAGE SEED NAME: the eight loads vs-vllm.sh compares (one stream, 4 streams, a burst of 8, a burst
# of 40, 40 short, 12 short, 20 arrivals one a second, 8 agents), seeds SEED+1 to SEED+8, a line each led by NAME.
CELL_J='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); t=sorted(d["ttfts"]); print("tok/s", d["box_tok_s"], "stream", d["mean_stream"], "first token p50", t[len(t)//2], "max", t[-1])'
CELL_S='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); print(" ".join(f"{k} {d[k]}" for k in ("box_tok_s","wall","ttft_p50","ttft_max","stream_longest_gap_p50") if k in d))'
cells() {
  local C="python3 $HERE/streams.py $1 $2" u=$3 sd=$4 n=$5
  echo "$n one stream: $($C 1 1100 512 $u $((sd+1)) | python3 -c "$CELL_J")"
  echo "$n 4 streams: $($C 4 1100 512 $u $((sd+2)) | python3 -c "$CELL_J")"
  echo "$n burst of 8: $($C 8 1100 512 $u $((sd+3)) | python3 -c "$CELL_J")"
  echo "$n burst of 40: $($C 40 1100 512 $u $((sd+4)) | python3 -c "$CELL_J")"
  echo "$n 40 short: $($C 40 100 500 $u $((sd+5)) | python3 -c "$CELL_J")"
  echo "$n 12 short: $($C 12 100 500 $u $((sd+6)) | python3 -c "$CELL_J")"
  echo "$n 20 one every 1.0 s: $(STAGGER_SEED=$((sd+7)) python3 "$HERE/arrivals.py" $1 $2 20 1.0 1100 512 $u 2>&1 | python3 -c "$CELL_S")"
  echo "$n 8 agents: $(python3 "$HERE/agents.py" $1 $2 8 6 96 $((sd+8)) 2>&1 | tail -1)"
}
# stop BIN: kill the processes running BIN, by pid, then wait for the GPU's memory to come back.
stop() {
  for p in $(ps -eo pid,comm | awk -v b="$(basename "$1" | cut -c1-15)" '$2==b{print $1}'); do kill "$p"; done
  for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 2; done
}
# rate: the box's tok/s of the last JSON line streams.py printed.
RATE='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); print(d["box_tok_s"], end=" ")'
