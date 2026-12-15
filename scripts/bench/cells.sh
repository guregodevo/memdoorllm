#!/bin/bash
# cells.sh BIN "ENV": warmed as vs-vllm.sh warms, then 4 streams, a burst of 8, 12 short, 40 short and a burst of
# 40, as vs-vllm.sh runs them: tok/s and the median first token. "errors" counts panics and "no room" waits
# (a wait is not a failure; compare the count off and on).
source "$(dirname "$0")/lib.sh"; P=8096; B=$1; F=$2
J='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); print("%.1f first %.2f" % (d["box_tok_s"], sorted(d["ttfts"])[len(d["ttfts"])//2]))'
S="python3 $HERE/streams.py $P $M"
setsid -f env $F "$B" serve --host 127.0.0.1 --port $P --model "$M" > "$L/cells.log" 2>&1 < /dev/null
up $P
$S 1 1100 64 nousage 1 > /dev/null 2>&1; $S 40 1100 64 nousage 2 > /dev/null 2>&1; python3 "$HERE/agents.py" $P "$M" 4 2 32 99 > /dev/null 2>&1
echo "$F | 4s $($S 4 1100 512 nousage 12 | python3 -c "$J") | b8 $($S 8 1100 512 nousage 13 | python3 -c "$J") | 12sh $($S 12 100 500 nousage 16 | python3 -c "$J") | 40sh $($S 40 100 500 nousage 15 | python3 -c "$J") | b40 $($S 40 1100 512 nousage 14 | python3 -c "$J") | errors $(grep -a -c "panic\|no room" "$L/cells.log")"
stop "$B"
