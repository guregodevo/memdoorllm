#!/bin/bash
# analyze.sh MODEL [memory|params|all]: measure what a plan is made from (#500), as a database's ANALYZE.
#
# memory  the device's memory at the peak of loads of several streams and lengths: the points
#         memdoorllm fits the checkpoint's memory model to (working memory, states and caches a
#         stream), which then gives its streams and its token budget in place of the constants
#         of defaults.go. One server, started once at STREAMS_MAX (40) streams.
# params  each parameter's values (memdoorllm explain's "to measure") on the loads of LOADS
#         (one burst short), one server a value, every value's round after the others' (rule 14,
#         rule 18: arms alternate on one box), ROUNDS (2) times; the later round replaces the
#         earlier, so read both in the log before trusting a choice.
# What it measures is kept beside the JIT's plans (memdoorllm analyze show MODEL), and the next
# start and the next explain read it. A run costs a server start a parameter value and round.
# Env: PORT (8093), BILLED the box's $/h, PARAMS to measure only those (names, space separated).
set -uo pipefail
MODEL=${1:?usage: analyze.sh MODEL [memory|params|all]}
WHAT=${2:-all}
PORT=${PORT:-8093}
export MODEL
source "$(dirname "$0")/lib.sh"
REPO=$(cd "$HERE/../.." && pwd)
BIN=$L/md-analyze
export PATH=/usr/local/go/bin:/usr/local/cuda/bin:$PATH
(cd "$REPO" && go build -tags ggml -o "$BIN" ./cmd/memdoorllm) > "$L/analyze-build.log" 2>&1 || { echo "BUILD FAILED"; tail -30 "$L/analyze-build.log"; exit 1; }

used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}'; }
metric() { curl -s "http://127.0.0.1:$PORT/metrics" | awk -v k="$1" '$1==k {printf "%d", $2}'; }
# serve STREAMS [NAME=value]: a warmed server; the env given is this server's alone.
serve() {
  local n=$1; shift
  stop "$BIN"
  env "$@" MEMDOORLLM_PARALLEL="$n" MEMDOORLLM_PLAN_STATS=0 "$BIN" serve --host 127.0.0.1 --port "$PORT" --model "$MODEL" > "$L/analyze-serve.log" 2>&1 &
  up "$PORT" || { echo "THE SERVER DID NOT COME UP ($*)"; tail -20 "$L/analyze-serve.log"; return 1; }
  warm "$PORT" "$MODEL" nousage "$L/analyze-serve.log"
}
# cell NAME COMMAND...: the load under cellmetrics, its JSON in $L/analyze-cell.json, the peak of
# the devices' memory during it in PEAK (MiB), the times out of device memory in NOROOM.
cell() {
  local name=$1; shift
  local before; before=$(grep -ac "no room on the device\|cudaMalloc failed" "$L/analyze-serve.log")
  ( while :; do used; sleep 0.2; done ) > "$L/analyze-mem.log" & local sampler=$!
  CELL_JSON=$L/analyze-cell.json python3 "$HERE/cellmetrics.py" "$PORT" "${BILLED:-0}" "$name" -- "$@"
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  PEAK=$(sort -n "$L/analyze-mem.log" | tail -1)
  NOROOM=$(( $(grep -ac "no room on the device\|cudaMalloc failed" "$L/analyze-serve.log") - before ))
}
# load NAME STREAMS: the loads a cell is named by, as vs-vllm.sh's cells.
load() {
  case $1 in
    one)       cell "$1" python3 "$HERE/streams.py" "$PORT" "$MODEL" 1 1100 512 nousage 21 ;;
    burst)     cell "$1" python3 "$HERE/streams.py" "$PORT" "$MODEL" "$2" 1100 512 nousage 22 ;;
    short)     cell "$1" python3 "$HERE/streams.py" "$PORT" "$MODEL" "$2" 100 500 nousage 23 ;;
    staggered) STAGGER_SEED=24 cell "$1" python3 "$HERE/arrivals.py" "$PORT" "$MODEL" "$2" 1.0 1100 512 nousage ;;
    agents)    cell "$1" python3 "$HERE/agents.py" "$PORT" "$MODEL" 8 6 96 25 ;;
    *) echo "no load named $1"; return 1 ;;
  esac
}

if [ "$WHAT" = memory ] || [ "$WHAT" = all ]; then
  echo "== memory: the peak at several streams and lengths"
  serve "${STREAMS_MAX:-40}" || exit 1
  DEV="--device-bytes $(metric memdoorllm_device_bytes) --devices $(metric memdoorllm_devices)"
  "$BIN" analyze reset "$MODEL" $DEV
  BASE=$(used)
  # Streams and words chosen so that neither grows alone: a fit needs both to vary.
  for sw in "1 100" "4 1100" "8 100" "8 2200" "16 1100" "24 400"; do
    set -- $sw
    [ "$1" -gt "${STREAMS_MAX:-40}" ] && continue
    cell "memory $1 x $2 words" python3 "$HERE/streams.py" "$PORT" "$MODEL" "$1" "$2" 256 nousage $((30 + $1))
    tokens=$(python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["PromptTokens"]+c["ReplyTokens"])' "$L/analyze-cell.json")
    "$BIN" analyze point "$MODEL" $DEV --streams "$1" --tokens "$tokens" --base-mb "$BASE" --peak-mb "$PEAK" --no-room "$NOROOM"
    echo "   $1 streams of $tokens tokens: $BASE -> $PEAK MiB, out of memory $NOROOM"
  done
  stop "$BIN"
fi

if [ "$WHAT" = params ] || [ "$WHAT" = all ]; then
  GB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{printf "%.2f", $1*1048576/1e9}')
  GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
  # The streams the plan gives, and what it has still to measure. The statistics are kept by the
  # devices' memory as the server reads it: read from the first server below.
  N=$("$BIN" explain "$MODEL" --device-gb "$GB" --devices "$GPUS" --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Streams"])')
  for round in $(seq 1 "${ROUNDS:-2}"); do
    echo "== params, round $round: $N streams"
    serve "$N" || exit 1
    DEV="--device-bytes $(metric memdoorllm_device_bytes) --devices $(metric memdoorllm_devices)"
    PERGB=$(python3 -c "print($(metric memdoorllm_device_bytes)/$(metric memdoorllm_devices)/1e9)")
    # What the plan has still to measure, as NAME=value: read before this round adds to it.
    [ "$round" = 1 ] && TODO=$("$BIN" explain "$MODEL" --device-gb "$PERGB" --devices "$GPUS" --streams "$N" --json |
      python3 -c 'import json,sys; print(" ".join(json.load(sys.stdin)["TodoCells"] or []))')
    for l in ${LOADS:-one burst short}; do
      load "$l" "$N" && "$BIN" analyze cell "$MODEL" $DEV --load "$l" --streams "$N" --no-room "$NOROOM" < "$L/analyze-cell.json"
    done
    # Each value main does not give: it is compared with the cells above, main's settings in the same round.
    for kv in $TODO; do
      k=${kv%%=*}; v=${kv#*=}
      [ -n "${PARAMS:-}" ] && ! echo " $PARAMS " | grep -q " $k " && continue
      serve "$N" "$k=$v" || { "$BIN" analyze cell "$MODEL" $DEV --load burst --streams "$N" --param "$k" --value "$v" --no-room 1 <<< '{}'; continue; }
      for l in ${LOADS:-one burst short}; do
        load "$l" "$N" && "$BIN" analyze cell "$MODEL" $DEV --load "$l" --streams "$N" --param "$k" --value "$v" --no-room "$NOROOM" < "$L/analyze-cell.json"
      done
    done
  done
  stop "$BIN"
fi
"$BIN" analyze show "$MODEL" $DEV
echo "the plan: $BIN explain $MODEL --device-gb ${PERGB:-GB} --devices ${GPUS:-1} [--load burst --max-first-token S]"
