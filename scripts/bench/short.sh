#!/bin/bash
# short.sh BIN "ENV" "N...": short prompts (100 words in, 500 out) at each N streams, 3 runs each, tok/s.
# The quick A/B: run it off, on, off, on, and compare the means of 6.
source "$(dirname "$0")/lib.sh"; P=8119
env $2 "$1" serve --host 127.0.0.1 --port $P --model "$M" > "$L/short.log" 2>&1 & pid=$!
up $P
python3 "$HERE/streams.py" $P "$M" 8 100 64 nousage 1 > /dev/null 2>&1
for n in $3; do
  echo -n "| $n: "; python3 "$HERE/streams.py" $P "$M" "$n" 100 500 nousage 5 > /dev/null 2>&1
  for s in 61 62 63; do python3 "$HERE/streams.py" $P "$M" "$n" 100 500 nousage "$s$n" | python3 -c "$RATE"; done
done
echo "| errors $(grep -a -c "GGML_ASSERT\|SIGSEGV\|panic\|CUDA error" "$L/short.log")"
kill $pid; wait $pid 2>/dev/null
