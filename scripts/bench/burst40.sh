#!/bin/bash
# burst40.sh BIN "ENV": warmed, then a burst of 40 (1,100 words in, 512 out), two rounds, tok/s.
source "$(dirname "$0")/lib.sh"; P=8097
env $2 "$1" serve --host 127.0.0.1 --port $P --model "$M" > "$L/burst40.log" 2>&1 & pid=$!
up $P
python3 "$HERE/streams.py" $P "$M" 8 1100 64 nousage 1 > /dev/null 2>&1
echo -n "$2 |"; for s in 14 24; do python3 "$HERE/streams.py" $P "$M" 40 1100 512 nousage $s | python3 -c "$RATE"; done; echo
kill $pid; wait $pid 2>/dev/null
