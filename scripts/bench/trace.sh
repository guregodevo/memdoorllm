#!/bin/bash
# trace.sh BIN N TAG "ENV": BIN under nsys, warmed, then N streams of 100 words, 512 out, traced into
# $BENCH_LOGS/ns-TAG.sqlite. Read it with excl.py. With GGML_CUDA_DISABLE_GRAPHS=1 in ENV the kernels run
# outside CUDA graphs: a kernel of ours that fails only under nsys's per-node graph trace runs there.
source "$(dirname "$0")/lib.sh"; P=8119; B=$1; N=$2; T=$3; F=$4
rm -f "$L/ns-$T.nsys-rep" "$L/ns-$T.sqlite"
env $F nsys launch --session-new=md-$T-$$ --trace=cuda --cuda-graph-trace=node "$B" serve --host 127.0.0.1 --port $P --model "$M" > "$L/ns-$T.log" 2>&1 &
up $P
python3 "$HERE/streams.py" $P "$M" "$N" 100 512 nousage 3 > /dev/null 2>&1
python3 "$HERE/streams.py" $P "$M" "$N" 100 512 nousage 4 > /dev/null 2>&1
nsys start --session=md-$T-$$ --sample=none --cpuctxsw=none -o "$L/ns-$T"
python3 "$HERE/streams.py" $P "$M" "$N" 100 512 nousage 7 > "$L/ns-$T.out" 2>&1
nsys stop --session=md-$T-$$
stop "$B"
nsys export --type sqlite -o "$L/ns-$T.sqlite" "$L/ns-$T.nsys-rep" > /dev/null 2>&1
rm -f "$L/ns-$T.nsys-rep"
grep -a -q "CUDA error" "$L/ns-$T.log" && echo "trace.sh: CUDA error in $L/ns-$T.log"
