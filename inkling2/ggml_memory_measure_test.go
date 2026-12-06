//go:build ggml

package inkling2

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"runtime"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// WHAT THE DEVICE HOLDS, LOADED AND PER STREAM.
//
// For measuring, with MEMDOORLLM_MEASURE_MEMORY=1: the tiny model loaded and
// warmed up (its weights are repacked at their first use), then B
// conversations on pooled rows (MEMDOORLLM_INKLING_ROWS=1) that read their
// prompts one at a time and decode together, as a server's slots do,
// replies of 40 to 80 tokens: each one that ends takes the rows back and
// pools the others again. The backend's buffers are read by what they
// hold (ggml.Resident) at idle, at the 20th step and after the last
// reply, the sessions kept as a server keeps its slots'. A stream's bytes
// are the difference from idle over B, against the formula's cache a
// stream: f16 keys and values of every visit, a sliding one up to its
// window.
func TestGGMLMeasureMemory(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_MEASURE_MEMORY") != "1" {
		t.Skip("MEMDOORLLM_MEASURE_MEMORY=1 measures")
	}
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "")
	gen := func(j int) int { return 40 + (j*7)%41 }
	const midStep = 20
	kib := func(v int64) string { return fmt.Sprintf("%.1f", float64(v)/1024) }
	var rows []string
	var load string
	for _, B := range []int{4, 8, 16, 32} {
		b := ggml.New()
		m, _ := loadTiny(t, b, "f32", false)
		b.PinAll()
		m.NewBatchSession().Generate(b, promptOf(20, 1), 4, qwen.SampleParams{})
		idle := settled(b)
		if load == "" {
			load = breakdown(idle)
		}
		prompts := make([][]int32, B)
		var fMid, fAfter int64 // the formula's caches of the B streams
		for j := range prompts {
			prompts[j] = promptOf(100+(j*13)%57, j+2)
			fMid += int64(m.formulaCache(len(prompts[j]) + midStep))
			fAfter += int64(m.formulaCache(len(prompts[j]) + gen(j)))
		}
		d := m.NewBatchDecoder()
		gens := make([]*qwen.Gen, B)
		for j := range gens {
			gens[j] = m.NewBatchSession().Begin(b, prompts[j], gen(j), qwen.SampleParams{})
		}
		var mid ggml.Resident
		for step := 0; ; step++ {
			var live []*qwen.Gen
			for _, g := range gens {
				if !g.Done() {
					live = append(live, g)
				}
			}
			if len(live) == 0 {
				break
			}
			qwen.StepBatch(b, d, live)
			if step == midStep {
				mid = settled(b)
			}
		}
		for _, g := range gens {
			g.Finish()
		}
		d.Drop()
		after := settled(b)
		per := func(r ggml.Resident) int64 { return (r.Held - idle.Held) / int64(B) }
		rows = append(rows, fmt.Sprintf("| %d | %s | %s | %.1f× | %s | %s | %.1f× |", B,
			kib(fMid/int64(B)), kib(per(mid)), float64(per(mid))/float64(fMid/int64(B)),
			kib(fAfter/int64(B)), kib(per(after)), float64(per(after))/float64(fAfter/int64(B))))
		t.Logf("B=%d idle %s\n  mid   %s\n  after %s", B, idle, mid, after)
		runtime.KeepAlive(gens)
		b.Close()
	}
	t.Logf("\nloaded and warmed up: %s\n\n| B | formula at step 20, KiB | held at step 20, KiB | ÷ formula | formula after, KiB | held after, KiB | ÷ formula |\n|---|---|---|---|---|---|---|\n%s", load, strings.Join(rows, "\n"))
}

// settled is what the backend holds once the results nothing holds are
// collected.
func settled(b *ggml.Backend) ggml.Resident {
	for i := 0; i < 3; i++ {
		runtime.GC()
		time.Sleep(20 * time.Millisecond)
	}
	return b.Resident()
}

func breakdown(r ggml.Resident) string {
	var ks []string
	for k := range r.By {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	var parts []string
	for _, k := range ks {
		parts = append(parts, fmt.Sprintf("%s %.1f KiB", k, float64(r.By[k])/1024))
	}
	return fmt.Sprintf("%.1f KiB (%s)", float64(r.Held)/1024, strings.Join(parts, ", "))
}

// formulaCache is the formula's cache a stream at n tokens: f16 keys and
// values of every visit, a sliding visit's up to its window.
func (m *Model) formulaCache(n int) int {
	total := 0
	for _, li := range m.Cfg.visitLayers() {
		a := m.Layers[li].Attn
		tokens := n
		if a.Window > 0 {
			tokens = min(n, a.Window)
		}
		total += 2 * a.KVHeads * a.HeadDim * 2 * tokens
	}
	return total
}
