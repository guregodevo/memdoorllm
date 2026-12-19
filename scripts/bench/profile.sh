#!/bin/bash
# profile.sh MODEL: where MODEL's time goes on this box, no flag set, for choosing what to compile or fuse (AGENTS.md
# rule 13); box.sh runs it with BOX_SCRIPT=profile.sh. The server warmed first (the JIT tuned, its plans on disk), then
# under nsys: decode at 40 and at 8 streams (trace.sh; excl.py: a step's kernels by exclusive time), 6 prompts of
# 1,100 words read alone and a burst of 40 (64 out), each with its kernels by name and the CUDA API calls; then Go's CPU
# profile of the host at 40 streams. BIN the server (/usr/local/bin/memdoorllm), BENCH_LOGS the traces (/root/profile).
R=$(cd "$(dirname "$0")/../.." && pwd); MODEL=${1##*/} # the server takes the name, not its organization
BIN=${BIN:-/usr/local/bin/memdoorllm}; export BENCH_LOGS=${BENCH_LOGS:-/root/profile}; mkdir -p "$BENCH_LOGS"
export PATH=/usr/local/go/bin:/usr/local/cuda/bin:$PATH MODEL
source "$R/scripts/bench/lib.sh"; L=$BENCH_LOGS; B=$BIN; H=$R/scripts/bench
o() { echo "== $(date +%T) $*"; }
o "box: $(nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv,noheader); $(nproc) threads; $(cd "$R" && git log --oneline -1)"
bash "$R/scripts/box-cache.sh" fetch-jit
command -v nsys > /dev/null || { apt-get update -qq > /dev/null 2>&1; apt-get install -y -qq nsight-systems-2025.3.2 > "$L/nsys-install.log" 2>&1 || apt-get install -y -qq nsight-systems > "$L/nsys-install.log" 2>&1; }
o "nsys $(nsys --version 2>&1 | tail -1)"

o "warm"
setsid -f "$B" serve --host 127.0.0.1 --port 8093 --model "$M" > "$L/warm.log" 2>&1 < /dev/null
up 8093 || { echo "did not start: $(grep -a -m2 -i -E "error|panic" "$L/warm.log" | cut -c1-200)"; exit 1; }
grep -a -E "streams by default|after the self-check|token budget" "$L/warm.log" | head -3 | cut -c1-200
warm 8093 "$M" nousage "$L/warm.log"
stop "$B"; sleep 5

api() { # SQLITE: the CUDA API calls by time
  nsys stats --report cuda_api_sum --format csv "$1" 2>/dev/null | python3 -c "
import csv,sys
r=list(csv.DictReader(l for l in sys.stdin if ',' in l))
print('API: '+'; '.join('%s %.0f ms n %s'%(x['Name'],float(x['Total Time (ns)'])/1e6,x['Num Calls']) for x in sorted(r,key=lambda x:-float(x['Total Time (ns)']))[:8]))"
}
for n in 40 8; do
  o "decode at $n streams"
  bash "$H/trace.sh" "$B" $n d$n ""
  tail -1 "$L/ns-d$n.out" | cut -c1-200
  python3 "$H/excl.py" "$L/ns-d$n.sqlite" --top 25
  api "$L/ns-d$n.sqlite"
done

pf() { # TAG CMD...: CMD's window under nsys: the kernels by name, the API calls, the batch stats
  local T=$1; shift
  MEMDOORLLM_BATCH_STATS=1 nsys launch --session-new=pf$T-$$ --trace=cuda --cuda-graph-trace=node "$B" serve --host 127.0.0.1 --port 8119 --model "$M" > "$L/pf$T.log" 2>&1 &
  up 8119; python3 "$H/streams.py" 8119 "$M" 1 1100 8 nousage 5 > /dev/null 2>&1; python3 "$H/streams.py" 8119 "$M" 40 1100 8 nousage 6 > /dev/null 2>&1
  nsys start --session=pf$T-$$ --sample=none --cpuctxsw=none -o "$L/pf$T"
  "$@"
  nsys stop --session=pf$T-$$; stop "$B"; sleep 3
  for r in cuda_gpu_kern_sum cuda_api_sum; do nsys stats --report $r --format csv -o "$L/pf$T" "$L/pf$T.nsys-rep" > /dev/null 2>&1; done
  python3 - "$L/pf$T" <<'PY'
import csv,sys
p=sys.argv[1]
k=list(csv.DictReader(open(p+"_cuda_gpu_kern_sum.csv")))
tot=sum(float(r["Total Time (ns)"]) for r in k)/1e6
print("kernels %.1f ms, %d launches" % (tot, sum(int(r["Instances"]) for r in k)))
for r in sorted(k,key=lambda r:-float(r["Total Time (ns)"]))[:22]:
    print("  %5.1f%% %8.1f ms n %6s avg %8.1f us  %s" % (100*float(r["Total Time (ns)"])/1e6/tot, float(r["Total Time (ns)"])/1e6, r["Instances"], float(r["Avg (ns)"])/1e3, r["Name"][:100]))
a=list(csv.DictReader(open(p+"_cuda_api_sum.csv")))
print("API: "+"; ".join("%s %.0f ms n %s"%(r["Name"],float(r["Total Time (ns)"])/1e6,r["Num Calls"]) for r in sorted(a,key=lambda r:-float(r["Total Time (ns)"]))[:8]))
PY
  grep -a "batch stats" "$L/pf$T.log" | tail -2 | cut -c1-300
}
o "6 prompts of 1,100 words, read alone"
pf alone bash -c "for i in 1 2 3 4 5 6; do python3 $H/streams.py 8119 '$M' 1 1100 1 nousage \$((300+i)) | tail -1 | python3 -c \"import json,sys; print('first token', json.loads(sys.stdin.read())['ttfts'][0])\"; done"
o "a burst of 40 prompts of 1,100 words, 64 out"
pf burst bash -c "python3 $H/streams.py 8119 '$M' 40 1100 64 nousage 401 | tail -1 | cut -c1-300"

o "host CPU at 40 streams (Go's profile, 20 s)"
MEMDOORLLM_PPROF=127.0.0.1:6060 setsid -f "$B" serve --host 127.0.0.1 --port 8093 --model "$M" > "$L/pp.log" 2>&1 < /dev/null
up 8093; python3 "$H/streams.py" 8093 "$M" 40 100 64 nousage 8 > /dev/null 2>&1
python3 "$H/streams.py" 8093 "$M" 40 100 512 nousage 9 > /dev/null 2>&1 &
sleep 12; curl -s -o "$L/cpu.pprof" "http://127.0.0.1:6060/debug/pprof/profile?seconds=20"; wait
go tool pprof -top -nodecount=25 "$B" "$L/cpu.pprof" 2>/dev/null | head -32
stop "$B"
o "box cache"; bash "$R/scripts/box-cache.sh" pack /root/box-cache
o done
