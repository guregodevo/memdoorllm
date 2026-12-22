#!/bin/bash
# ctx.sh MD_BIN GGUF OUT: #491's cells on one card, memdoorllm then llama.cpp for each context, every reply to
# 256 tokens (IGNORE_EOS=1). Prompts of 2K, 32K, 64K and 128K tokens (words, ~1 token each) at 1, 4 and 7
# streams where they fit (2K: 1, 4, 7; 32K: 1, 4; 64K and 128K: 1). llama-server with one cache for its slots
# (--kv-unified, sized by --fit), as memdoorllm's budget is one pool. A line a cell: first tokens, end-to-end
# times, one stream's rate, the box's total, peak device memory over the arm.
MD=$1 GGUF=$2 O=$3; G=${CUDA_VISIBLE_DEVICES:-0}; export IGNORE_EOS=1 CUDA_VISIBLE_DEVICES=$G
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/lib.sh"; M=Qwen4-35B-A3B-4bit-text; L=$(dirname "$O")
J='import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); print("box", d["box_tok_s"], "stream", d["mean_stream"], "ttfts", d["ttfts"], "e2es", d["e2es"], "finishes", d["finishes"])'
for ctx in 2000 32000 64000 128000; do
  case $ctx in 2000) ns="1 4 7";; 32000) ns="1 4";; *) ns="1";; esac
  for arm in md lc; do
    if [ $arm = md ]; then setsid -f $MD serve --host 127.0.0.1 --port 8121 --model $M > $L/ctx-$arm-$ctx.log 2>&1 < /dev/null; port=8121; m=$M; u=nousage; bin=$(basename $MD)
    else setsid -f /root/llama.cpp/build/bin/llama-server -m $GGUF --alias m --host 127.0.0.1 --port 8122 -ngl 999 -fa on --jinja -np 7 --kv-unified --fit on > $L/ctx-$arm-$ctx.log 2>&1 < /dev/null; port=8122; m=m; u=usage; bin=llama-server; fi
    up $port || { echo "$arm $ctx did not start" >> $O; continue; }
    warm $port $m $u $L/ctx-$arm-$ctx.log 2>> $O
    (while true; do nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done) > $L/ctx-$arm-$ctx.mem & S=$!
    for n in $ns; do echo "$arm ${ctx} x $n: $(timeout 1800 python3 $HERE/streams.py $port $m $n $ctx 256 $u $((ctx/1000+n)) 2>&1 | python3 -c "$J" 2>&1 | tail -1)" >> $O; done
    kill $S; echo "$arm ${ctx} peak $(sort -n $L/ctx-$arm-$ctx.mem | tail -1) MiB" >> $O
    for p in $(ps -eo pid,comm | awk -v b=$bin '$2==b{print $1}'); do kill $p; done
    for _ in $(seq 1 30); do [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ] && break; sleep 2; done
  done
done
echo CTX-DONE >> $O
