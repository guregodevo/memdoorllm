//go:build ggml

package inkling2

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"strings"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// WHAT A BATCHED STEP COSTS THE HOST AND THE DEVICE, BY THE NUMBER OF ROWS.
//
// For measuring, with MEMDOORLLM_MEASURE_BATCH=1: B conversations of the tiny
// model at different lengths decode together, each conversation's caches
// read on their own (#75's step) and pooled (MEMDOORLLM_INKLING_ROWS=1), built
// every step and with MEMDOORLLM_GGML_REPLAY=cpu, and each step's graphs are
// counted:
// nodes, the largest buffer of intermediates, the results held past their
// graph, and the host's time (the step's wall time less the device's
// compute). B=1 is one conversation's own decode loop. The tiny model's
// numbers are small; what they show is how each grows with B.
func TestGGMLMeasureBatchedSteps(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_MEASURE_BATCH") != "1" {
		t.Skip("MEMDOORLLM_MEASURE_BATCH=1 measures")
	}
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "")
	const steps = 12
	var rows []string
	for _, pooled := range []string{"", "1"} {
		for _, mode := range []string{"0", "cpu"} {
			for _, B := range []int{1, 4, 8, 16, 32} {
				t.Setenv("MEMDOORLLM_INKLING_ROWS", pooled)
				t.Setenv("MEMDOORLLM_GGML_REPLAY", mode)
				b := ggml.New()
				m, _ := loadTiny(t, b, "f32", false)
				b.PinAll()
				prompts := make([][]int32, B)
				for j := range prompts {
					p := make([]int32, 6+(j*7)%23)
					for i := range p {
						p[i] = int32((j*13 + i*7 + 3) % 119)
					}
					prompts[j] = p
				}
				var st ggml.Stats
				var wall time.Duration
				ran := map[string]int{}
				if B == 1 {
					// The steps from the third token on: the prompt, the first
					// tokens and the recording are behind.
					var t0 time.Time
					n := 0
					p := qwen.SampleParams{OnToken: func(int32) {
						n++
						switch n {
						case 3:
							b.TakeStats()
							t0 = time.Now()
						case 3 + steps:
							wall, st = time.Since(t0), b.TakeStats()
						}
					}}
					m.NewSession().Generate(b, prompts[0], 3+steps, p)
					ran["session"] = steps
				} else {
					d := m.NewBatchDecoder()
					gens := make([]*qwen.Gen, B)
					for j := range gens {
						gens[j] = m.NewBatchSession().Begin(b, prompts[j], 1000, qwen.SampleParams{})
					}
					for i := 0; i < 2; i++ { // the step that stacks the rows, and the one that records
						qwen.StepBatch(b, d, gens)
					}
					b.TakeStats()
					t0 := time.Now()
					for i := 0; i < steps; i++ {
						qwen.StepBatch(b, d, gens)
						ran[d.Ran()]++
					}
					wall = time.Since(t0)
					st = b.TakeStats()
					d.Drop()
				}
				b.Close()
				host := (wall - st.Compute) / steps
				var how []string
				for k, v := range ran {
					how = append(how, fmt.Sprintf("%s %d", k, v))
				}
				rows = append(rows, fmt.Sprintf("| %s | %s | %d | %s | %d | %.1f | %d | %.2f | %.2f | %.2f |",
					map[string]string{"": "per conversation", "1": "pooled"}[pooled], map[string]string{"0": "plain", "cpu": "replay"}[mode], B, strings.Join(how, ", "),
					st.Graphs/steps, float64(st.Nodes)/steps, st.Held/steps,
					float64(st.Peak)/(1<<20), float64(st.Unreused)/steps/(1<<20), float64(host.Microseconds())/1000))
			}
		}
	}
	t.Logf("\n| rows | MEMDOORLLM_GGML_REPLAY | B | ran | graphs a step | nodes a step | held a step | largest graph buffer, MiB | results a step without reuse, MiB | host ms a step |\n|---|---|---|---|---|---|---|---|---|---|\n%s", strings.Join(rows, "\n"))
}
