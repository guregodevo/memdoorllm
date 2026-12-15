# lib.sh: what the bench scripts share. Sourced, not run.
# MODEL the served model (Inkling-2-Mini-4bit), BENCH_LOGS where logs and traces go (/root).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
M=${MODEL:-Inkling-2-Mini-4bit}
L=${BENCH_LOGS:-/root}
# up PORT: wait until the server answers /health, at most 600 s.
up() { for _ in $(seq 1 600); do curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$1/health" | grep -q 200 && return 0; sleep 1; done; return 1; }
# stop BIN: kill the processes running BIN, by pid, then wait for the GPU's memory to come back.
stop() {
  for p in $(ps -eo pid,comm | awk -v b="$(basename "$1" | cut -c1-15)" '$2==b{print $1}'); do kill "$p"; done
  for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 2; done
}
# rate: the box's tok/s of the last JSON line streams.py printed.
RATE='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); print(d["box_tok_s"], end=" ")'
