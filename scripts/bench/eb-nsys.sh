#!/bin/bash
# eb-nsys.sh T K [ENV]: ggml's expert product alone (ggml/expertsbench_test.go) under nsys, each kernel's time a
# call. Build the test first: go test -tags ggml -c -o /root/eb.test ./ggml. A Go test exits before CUPTI flushes
# its buffers, so the capture is a 4 s window from the 3rd second, taken while the test runs.
HERE=$(dirname "$0")
rm -f /root/eb.nsys-rep /root/eb.sqlite
env EXPERTS_RUN=1 EXPERTS_T=$1 EXPERTS_IN=$2 EXPERTS_ROUNDS=400 MEMDOORLLM_GGML_DEVICE=gpu GGML_CUDA_DISABLE_GRAPHS=1 $3 nsys profile -t cuda --delay=3 --duration=4 -o /root/eb -f true /root/eb.test -test.run ExpertsMatmulAlone > /dev/null 2>&1
nsys export --type sqlite -o /root/eb.sqlite /root/eb.nsys-rep > /dev/null 2>&1
python3 "$HERE/ebk.py" /root/eb.sqlite "ggml T=$1 K=$2 $3:"
