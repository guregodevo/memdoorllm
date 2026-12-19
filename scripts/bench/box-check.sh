#!/bin/bash
# box-check.sh MODEL [REF]: what memdoorllm does with MODEL on this box, alone (no vLLM), run from the checkout gpudoor's
# memdoorllm recipe built (box.sh starts it): the box; the GPU tests (PKGS, ./ggml); with REF, the model's texts against
# vLLM's and the JIT's steps against ggml's (TestADescribedModelReadsTextsAsVLLM): REF is a vllm_nll.py output, or the
# perplexities vLLM gave its texts elsewhere as prose=7.2516,code=2.0220,... (recorded_nll.py); then vs-vllm.sh's eight
# loads with its seeds, two rounds, each after the server warmed. Host and device memory every 15 s go to memwatch.log.
# BIN the server (/usr/local/bin/memdoorllm), BENCH_LOGS the logs (/root/box-check), BOX_ROUNDS the rounds of loads
# (2; 0 for none). Ends BOX_CHECK_DONE.
R=$(cd "$(dirname "$0")/../.." && pwd); MODEL=$1; REF=${2:-}
BIN=${BIN:-/usr/local/bin/memdoorllm}; export BENCH_LOGS=${BENCH_LOGS:-/root/box-check}; mkdir -p "$BENCH_LOGS"
export PATH=/usr/local/go/bin:/usr/local/cuda/bin:$PATH MEMDOORLLM_GGML_DEVICE=gpu MODEL
source "$R/scripts/bench/lib.sh"; L=$BENCH_LOGS
o() { echo "== $(date +%T) $*"; }
(while :; do echo "$(date +%T) host used/available GB $(free -g | awk '/Mem/ {print $3"/"$7}') device MiB $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) disk free $(df -h /root | awk 'NR==2 {print $4}')"; sleep 15; done) >> "$L/memwatch.log" 2>&1 &
MW=$!; trap 'kill $MW 2>/dev/null' EXIT
o "box: $(nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv,noheader); $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads; host $(free -g | awk '/Mem/ {print $2}') GB; $(cd "$R" && git log --oneline -1)"
bash "$R/scripts/box-cache.sh" fetch-jit
o "tests ${PKGS:-./ggml}"
(cd "$R" && go test -tags ggml -count=1 -timeout 60m ${PKGS:-./ggml} 2>&1 | tee "$L/tests.log" | grep -a -E "^(ok|FAIL|--- FAIL|panic)")
case "$MODEL" in */*) repo=$MODEL ;; *) repo=mlx-community/$MODEL ;; esac
dir=$(ls -d /root/.cache/huggingface/hub/models--${repo/\//--}/snapshots/* 2>/dev/null | head -1)
if [ -n "$REF" ] && [ -n "$dir" ]; then
  o "texts against vLLM's"
  ref=$REF
  if [ ! -f "$REF" ]; then
    python3 -c "import transformers, jinja2" 2>/dev/null || pip install -q transformers jinja2 2>&1 | grep -v -i warning | tail -1
    ref=$L/ref.json; python3 "$R/scripts/ref/recorded_nll.py" "$dir" "$ref" $(echo "$REF" | tr , " ") 2>&1 | grep -v "^\[transformers\]"
  fi
  (cd "$R" && MEMDOORLLM_REF_MODEL=$dir MEMDOORLLM_REF_NLL=$ref go test -tags ggml -count=1 -timeout 60m -run TestADescribedModelReadsTextsAsVLLM -v . > "$L/texts.log" 2>&1)
  grep -a -E "described from|in one pass|a step at a time|^(--- |ok|FAIL)" "$L/texts.log" | sed 's/^ *//' | cut -c1-300
fi
for rep in $(seq 1 "${BOX_ROUNDS:-2}"); do
  o "loads, round $rep"
  stop "$BIN"
  setsid -f "$BIN" serve --host 127.0.0.1 --port 8093 --model "$MODEL" > "$L/md$rep.log" 2>&1 < /dev/null
  up 8093 || { echo "did not start: $(grep -a -m2 -i -E "error|not installed|panic" "$L/md$rep.log" | cut -c1-200)"; continue; }
  grep -a -E "streams by default|decoding together hold|pool" "$L/md$rep.log" | head -3 | cut -c1-200
  warm 8093 "$MODEL" nousage "$L/md$rep.log"
  cells 8093 "$MODEL" nousage $((9000+rep*100)) md
  echo "md: device $(nvidia-smi --query-gpu=memory.used --format=csv,noheader), asserts $(grep -ac GGML_ASSERT "$L/md$rep.log"), alive $(pgrep -f "$BIN serve" > /dev/null && echo yes || echo NO)"
done
stop "$BIN"
o "box cache"; bash "$R/scripts/box-cache.sh" pack /root/box-cache
echo "memory at its highest: $(sort -t' ' -k8 -n "$L/memwatch.log" | tail -1)"
o done; echo BOX_CHECK_DONE
