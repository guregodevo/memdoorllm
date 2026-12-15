#!/bin/bash
# replies.sh BIN...: each binary's greedy replies to 4 prompts (200 tokens, temperature 0), as length and md5.
# Equal md5s are the same bits; a change that keeps every kernel's arithmetic order must keep all 4.
# REPLIES_ENV is set in each server's environment.
source "$(dirname "$0")/lib.sh"; P=8123
for B in "$@"; do
  env $REPLIES_ENV "$B" serve --host 127.0.0.1 --port $P --model "$M" > "$L/replies.log" 2>&1 & pid=$!
  up $P
  python3 "$HERE/streams.py" $P "$M" 1 1100 8 nousage 3 > /dev/null 2>&1
  for q in "Explain how a lighthouse works, in detail." "Write a Go function that reverses a linked list, with comments." "List ten countries in Africa and their capitals." "$(python3 -c 'print(" ".join(["The committee met on Tuesday to discuss the budget, the roads and the new library."]*60)+" What did the committee discuss?")')"; do
    curl -s http://127.0.0.1:$P/v1/chat/completions -H "Content-Type: application/json" -d "$(python3 -c 'import json,sys; print(json.dumps({"model":sys.argv[2],"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":200,"temperature":0}))' "$q" "$M")" | python3 -c 'import json,sys,hashlib; m=json.load(sys.stdin)["choices"][0]["message"]; t=(m.get("content") or "")+"|"+(m.get("reasoning_content") or m.get("reasoning") or ""); print(len(t), hashlib.md5(t.encode()).hexdigest()[:8])'
  done | tr "\n" " "
  kill $pid; wait $pid 2>/dev/null
  echo "  $B"
done
