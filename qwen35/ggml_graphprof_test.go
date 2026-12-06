//go:build ggml

package qwen35

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"os"
	"runtime"
	"runtime/pprof"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// WHERE A PROMPT'S HOST TIME GOES, on ggml: 30 prompts of ~1,100 tokens
// read by one session, a CPU profile at 1 kHz written to MEMDOORLLM_GRAPH_PROF,
// and the time the forward's graph took to record against the whole
// prefill.
//
//	MEMDOORLLM_GRAPH_PROF=/root/graph.prof MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run HostTime -v
func TestWhereAPromptsHostTimeGoes(t *testing.T) {
	path := envvar.Getenv("MEMDOORLLM_GRAPH_PROF")
	if path == "" {
		t.Skip("set MEMDOORLLM_GRAPH_PROF=path to run")
	}
	b, m := ggmlModel(t)
	defer b.Close()
	s := m.NewSession()
	f := s.Forward
	var build time.Duration
	s.Forward = func(b engine.Backend, x engine.Tensor, k, offset int, caches []qwen.LayerCache) engine.Tensor {
		t0 := time.Now()
		out := f(b, x, k, offset, caches)
		build += time.Since(t0)
		return out
	}
	prompt := func(i int) []int32 {
		ids := make([]int32, 1118)
		for j := range ids {
			ids[j] = int32(1000 + (i*7919+j*37)%5000)
		}
		return ids
	}
	for i := 0; i < 3; i++ {
		s.Prefill(b, prompt(i), nil)
	}
	build = 0
	runtime.SetCPUProfileRate(1000)
	out, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if err := pprof.StartCPUProfile(out); err != nil {
		t.Fatal(err)
	}
	const n = 30
	t0 := time.Now()
	for i := 0; i < n; i++ {
		s.Prefill(b, prompt(100+i), nil)
	}
	wall := time.Since(t0)
	pprof.StopCPUProfile()
	t.Logf("%d prompts of 1,118 tokens: %.1f ms each, the forward's graph recorded in %.1f ms", n, float64(wall.Microseconds())/1000/n, float64(build.Microseconds())/1000/n)
}
