#!/bin/bash
# planloop.sh MODEL [STREAMS] [CONTEXT] [MAX_TOKENS]: compile, explain, serve, check the counters.
#
# One turn of the loop a change to the decode path goes through (#498, #500):
#   1 compile  the repo's memdoorllm with ggml's CUDA kernels; nothing runs on a failed build
#   2 explain  the plan for MODEL on this box's GPUs, before any weight is read
#   3 serve    MODEL with the plan's streams, warmed (lib.sh warm)
#   4 check    a load of STREAMS requests of ~CONTEXT tokens, then the server's own counters
#              against the plan: the steps by path, why ones were not recorded, the streams
# It ends with AGREE or DISAGREE and exits 1 on the second: the plan said a step is replayed
# and the steps ran plain, or the reverse; the plan's streams fit and the run was out of
# device memory; or no request was answered. STREAMS 0 is the plan's default.
# It also sets the measured tok/s against the plan's cost (what a step reads over the card's
# bandwidth), as EXPLAIN ANALYZE sets actual rows against estimated ones.
# Env: PORT (8093), BILLED the box's $/h (0), GPUS (all of nvidia-smi's), GB_PER_S the card's
# bandwidth (936, an RTX 3090's), LIMITS for explain (--fits), MEMDOORLLM_* as serve reads them.
set -uo pipefail
MODEL=${1:?usage: planloop.sh MODEL [STREAMS] [CONTEXT] [MAX_TOKENS]}
STREAMS=${2:-0} CONTEXT=${3:-2048} MAXTOK=${4:-256}
PORT=${PORT:-8093}
export MODEL
source "$(dirname "$0")/lib.sh"
REPO=$(cd "$HERE/../.." && pwd)
BIN=$L/md-planloop
export PATH=/usr/local/go/bin:/usr/local/cuda/bin:$PATH

echo "== 1 compile"
(cd "$REPO" && go build -tags ggml -o "$BIN" ./cmd/memdoorllm) > "$L/planloop-build.log" 2>&1 || { echo "BUILD FAILED"; tail -30 "$L/planloop-build.log"; exit 1; }

echo "== 2 explain"
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)}
# A card's memory as a backend finds it: what is free with nothing loaded.
GB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{printf "%.2f", $1*1048576/1e9}')
EX="$BIN explain $MODEL --device-gb $GB --devices $GPUS --streams $STREAMS --context $CONTEXT --gb-per-s ${GB_PER_S:-936} ${LIMITS:---fits}"
$EX || exit 1
$EX --json > "$L/planloop-plan.json" || exit 1
N=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["Streams"])' "$L/planloop-plan.json")

echo "== 3 serve ($N streams, $GPUS GPUs)"
stop "$BIN"
[ "$GPUS" -gt 1 ] && export MEMDOORLLM_GGML_DEVICES=$GPUS
MEMDOORLLM_PARALLEL=$N "$BIN" serve --host 127.0.0.1 --port "$PORT" --model "$MODEL" > "$L/planloop-serve.log" 2>&1 &
up "$PORT" || { echo "THE SERVER DID NOT COME UP"; tail -30 "$L/planloop-serve.log"; exit 1; }
warm "$PORT" "$MODEL" nousage "$L/planloop-serve.log"
# What the device holds once warm, by what for (memdoorllm_device_bytes), against the plan's weights.
curl -s "http://127.0.0.1:$PORT/metrics" | grep '^memdoorllm_device_held_bytes' > "$L/planloop-held.txt"

echo "== 4 check"
# ~0.8 words a token of streams.py's prompts; the line below gives the tokens they were.
WORDS=$(( (CONTEXT - MAXTOK) * 8 / 10 ))
[ "$WORDS" -lt 50 ] && WORDS=50
python3 "$HERE/cellmetrics.py" "$PORT" "${BILLED:-0}" "$MODEL $N streams" -- python3 "$HERE/streams.py" "$PORT" "$MODEL" "$N" "$WORDS" "$MAXTOK" nousage 7 | tee "$L/planloop-cell.log"
# Out of device memory is recovered by the server and fails only the requests it took: counted here.
NOROOM=$(grep -ac "no room on the device" "$L/planloop-serve.log")
python3 - "$L/planloop-plan.json" "$L/planloop-cell.log" "$NOROOM" "$L/planloop-held.txt" <<'PY'
import json, re, sys
plan, cell, noroom = json.load(open(sys.argv[1])), open(sys.argv[2]).read(), int(sys.argv[3])
held = {m.group(1): int(m.group(2)) for m in re.finditer(r'held="([^"]+)"\} (\d+)', open(sys.argv[4]).read())}
wrong = []
if held:
    # The weights as the device holds them: their repacked copies and the leaves made from the host.
    dev = held.get("weights, repacked", 0) + held.get("leaves", 0)
    want = plan["Checkpoint"] + plan.get("Repack", 0) - plan["HostBytes"]  # Plan.Weights: as the device holds them
    print(f"plan: weights {want / 1e9:.2f} GB on the device; run, warm: weights repacked "
          f"{held.get('weights, repacked', 0) / 1e9:.2f} GB, leaves {held.get('leaves', 0) / 1e9:.2f}, "
          f"in all {dev / 1e9:.2f} ({(dev - want) / want * 100:+.0f}%); device used {held.get('device used', 0) / 1e9:.2f} of {plan['Device'] / 1e9:.2f} GB")
    if dev > want * 1.05:
        wrong.append(f"the device holds {dev / 1e9:.2f} GB of weights, the plan counted {want / 1e9:.2f}")
if noroom:
    # The plan's streams fit by its own counts (explain --fits refused otherwise).
    sys.exit(f"DISAGREE: the plan gave {plan['Streams']} streams of {plan['Context']} tokens room "
             f"({plan['Device'] / 1e9:.1f} GB, {plan['Reserve'] / 1e9:.1f} GB of it working reserve); "
             f"the run was out of device memory {noroom} times, warm-up included")
done = re.search(r": (\d+) requests in", cell)
if not done or int(done.group(1)) == 0:
    sys.exit("DISAGREE: no request of the load was answered")
m = re.search(r"steps replay (\d+), record (\d+), plain (\d+)", cell)
if not m and plan["Streams"] == 1:
    # One stream decodes alone, with no batched step to count.
    if wrong:
        sys.exit("DISAGREE: " + "; ".join(wrong))
    print("plan: one stream, decoded alone; run: answered, with room")
    print("AGREE")
    sys.exit(0)
if not m:
    sys.exit("DISAGREE: the server gave no steps by path (no batched step ran, or an older server)")
replay, record, plain = map(int, m.groups())
total = replay + record + plain
share = plain / total if total else 1.0
tokens = re.search(r"prompt (\d+) tokens", cell)
said = "replayed" if plan["Recorded"] else "not recorded"
ran = "replayed" if share < 0.5 else "plain"
print(f"plan: a decode step at {plan['Context']} tokens is {said}; run: {replay} replayed, {record} recorded, "
      f"{plain} plain ({share * 100:.0f}%), prompts of {tokens.group(1) if tokens else '?'} tokens")
box = re.search(r"box ([\d.]+) tok/s", cell)
if box and plan.get("Ceiling"):
    print(f"plan: at most {plan['Ceiling']:.0f} tok/s (a step reads {plan['StepBytes'] / 1e9:.2f} GB); "
          f"run: {float(box.group(1)):.1f} tok/s, {float(box.group(1)) / plan['Ceiling'] * 100:.0f}% of it")
if (said == "replayed") != (ran == "replayed"):
    wrong.append("the plan and the run part on the decode step's path")
if wrong:
    sys.exit("DISAGREE: " + "; ".join(wrong))
print("AGREE")
PY
rc=$?
stop "$BIN"
exit $rc
