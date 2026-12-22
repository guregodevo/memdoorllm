#!/bin/bash
# vltrace.sh N TAG: vLLM under nsys, warmed, then N streams of 100 words, 512 out, traced into $BENCH_LOGS/vl-TAG.sqlite.
# Read it with stepcmp.py (marker _prepare_pos_seq_lens_kernel). VLLM (the binary, /root/vv2/bin/vllm), VL_MODEL
# (thinkingmachines/Inkling-2-Mini) and VL_ARGS (the comparison's flags) set what is served.
source "$(dirname "$0")/lib.sh"; N=$1; T=$2
V=${VLLM:-/root/vv2/bin/vllm}
VM=${VL_MODEL:-thinkingmachines/Inkling-2-Mini}
VA=${VL_ARGS:---max-model-len 4096 --gpu-memory-utilization 0.92 --max-num-seqs 64}
rm -f "$L/vl-$T".*
nsys launch --session-new=vl-$T --trace=cuda --cuda-graph-trace=node --trace-fork-before-exec=true "$V" serve "$VM" --served-model-name m --port 8094 $VA > "$L/vl-$T.log" 2>&1 &
up 8094
python3 "$HERE/streams.py" 8094 m "$N" 100 512 usage 3 > /dev/null 2>&1
python3 "$HERE/streams.py" 8094 m "$N" 100 512 usage 4 > /dev/null 2>&1
nsys start --session=vl-$T --sample=none --cpuctxsw=none -o "$L/vl-$T"
python3 "$HERE/streams.py" 8094 m "$N" 100 512 usage 7 2>&1 | tail -1
nsys stop --session=vl-$T
for p in $(pgrep -f "bin/vllm serve"); do kill "$p"; done
sleep 5
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill "$p"; done
for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 500 ] && break; sleep 2; done
nsys export --type sqlite -o "$L/vl-$T.sqlite" "$L/vl-$T.nsys-rep" > /dev/null 2>&1
rm -f "$L/vl-$T.nsys-rep"
echo DONE
