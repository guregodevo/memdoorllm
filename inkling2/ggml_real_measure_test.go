//go:build ggml

package inkling2

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"os"
	"runtime/pprof"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// WHAT A BATCHED STEP OF THE REAL MODEL COSTS, BY THE NUMBER OF ROWS.
//
// For measuring on a GPU host, with MEMDOORLLM_MEASURE_INKLING=<model dir>:
// for each B of MEMDOORLLM_MEASURE_B (default 1,8,16,32), B conversations of
// MEMDOORLLM_MEASURE_PROMPT tokens (default 1,400) decode MEMDOORLLM_MEASURE_STEPS
// steps together (default 40, after the steps that stack the rows and
// record), greedy. Each step's wall time, the device's (the graph calls)
// and the rest are printed. Before the timed steps a line
// "measure: B=<B> steps begin" goes to stderr, so MEMDOORLLM_GGML_PROF=1's
// lines can be cut at it. MEMDOORLLM_MEASURE_CPUPROF=<path> writes the host's
// profile of the timed steps to <path>-<B>.
func TestGGMLMeasureRealBatchedSteps(t *testing.T) {
	dir := envvar.Getenv("MEMDOORLLM_MEASURE_INKLING")
	if dir == "" {
		t.Skip("MEMDOORLLM_MEASURE_INKLING=<model dir> measures")
	}
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	envInt := func(k string, d int) int {
		if v, err := strconv.Atoi(envvar.Getenv(k)); err == nil && v > 0 {
			return v
		}
		return d
	}
	Bs := []int{1, 8, 16, 32}
	if s := envvar.Getenv("MEMDOORLLM_MEASURE_B"); s != "" {
		Bs = nil
		for _, f := range strings.Split(s, ",") {
			n, err := strconv.Atoi(f)
			if err != nil {
				t.Fatal(err)
			}
			Bs = append(Bs, n)
		}
	}
	P, steps := envInt("MEMDOORLLM_MEASURE_PROMPT", 1400), envInt("MEMDOORLLM_MEASURE_STEPS", 40)
	// MEMDOORLLM_MEASURE_NCU=1: the CUDA profiler collects the timed steps
	// alone, for `ncu --profile-from-start off`.
	ncu := envvar.Getenv("MEMDOORLLM_MEASURE_NCU") == "1"
	// MEMDOORLLM_MEASURE_HASH=1: every row's logits of the timed steps hashed
	// (on the host: 27 ms a step at 32 rows, not for timing).
	hash := envvar.Getenv("MEMDOORLLM_MEASURE_HASH") == "1"
	spread := envInt("MEMDOORLLM_MEASURE_SPREAD", 101) // the prompts' lengths are P to P+spread-1
	cfg, err := LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := ggml.New()
	defer b.Close()
	m, err := LoadModel(b, st, cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.PinAll()
	m.Warm() // the experts repacked one stack at a time, as the server does
	span := min(100000, cfg.UnpaddedVocab)
	var rows []string
	for _, B := range Bs {
		gens := make([]*qwen.Gen, B)
		sessions := make([]*qwen.Session, B)
		hashes := make([]uint64, B) // of each row's logits over the timed steps
		timed := false
		d := m.NewBatchDecoder()
		t0 := time.Now()
		for j := range gens {
			p := make([]int32, P+(j*37)%spread)
			for i := range p {
				// Ids spread over the vocabulary, different in every
				// conversation.
				p[i] = int32((j*7919 + i*104729) % span)
			}
			// As the server begins a reply (Engine.BeginChat): the rows
			// taken back from the batch, the prompt prefilled alone, then
			// a step of the batch with the new reply in it.
			d.Settle()
			qwen.Release(b, sessions[:j])
			sessions[j] = m.NewBatchSession()
			if hash {
				h := &hashes[j]
				sessions[j].OnLogits = func(f []float32) {
					if timed {
						*h = hashFloats(*h, f)
					}
				}
			}
			gens[j] = sessions[j].Begin(b, p, steps+B+8, qwen.SampleParams{})
			qwen.StepBatch(b, d, gens[:j+1])
			b.Sweep()
		}
		prefill := time.Since(t0)
		for i := 0; i < 3; i++ { // records, the first replays
			qwen.StepBatch(b, d, gens)
		}
		b.TakeStats()
		fmt.Fprintf(os.Stderr, "measure: B=%d steps begin\n", B)
		if ncu {
			if err := b.CUDAProfile(true); err != nil {
				t.Fatal(err)
			}
		}
		if path := envvar.Getenv("MEMDOORLLM_MEASURE_CPUPROF"); path != "" {
			f, err := os.Create(fmt.Sprintf("%s-%d", path, B))
			if err != nil {
				t.Fatal(err)
			}
			pprof.StartCPUProfile(f)
			defer f.Close()
		}
		ran := map[string]int{}
		timed = true
		t1 := time.Now()
		for i := 0; i < steps; i++ {
			qwen.StepBatch(b, d, gens)
			ran[d.Ran()]++
		}
		if ncu {
			if err := b.CUDAProfile(false); err != nil {
				t.Fatal(err)
			}
		}
		pprof.StopCPUProfile()
		wall := time.Since(t1)
		s := b.TakeStats()
		timed = false
		fmt.Fprintf(os.Stderr, "measure: B=%d steps end\n", B)
		var all, toks uint64 = 14695981039346656037, 14695981039346656037
		for j, g := range gens {
			all = hashFloats(all, []float32{math.Float32frombits(uint32(hashes[j])), math.Float32frombits(uint32(hashes[j] >> 32))})
			for _, tok := range g.Finish() {
				toks = (toks ^ uint64(uint32(tok))) * 1099511628211
			}
		}
		// The same bits with and without a change of the step: the change
		// keeps every row's logits.
		fmt.Fprintf(os.Stderr, "measure: B=%d logits %016x tokens %016x\n", B, all, toks)
		d.Drop()
		ms := func(x time.Duration) float64 { return x.Seconds() * 1000 / float64(steps) }
		var how []string
		for k, v := range ran {
			how = append(how, fmt.Sprintf("%s %d", k, v))
		}
		rows = append(rows, fmt.Sprintf("| %d | %.1f | %s | %.0f | %.2f | %.2f | %.2f | %.1f |", B, prefill.Seconds(), strings.Join(how, ", "),
			float64(s.Nodes)/float64(steps), ms(wall), ms(s.Compute), ms(wall-s.Compute), float64(B)*float64(steps)/wall.Seconds()))
		t.Logf("B=%d: %s", B, rows[len(rows)-1])
		gens = nil
		b.Sweep()
	}
	t.Logf("\n| B | prefill s | ran | nodes a step | step ms | graph calls ms | rest ms | box tok/s |\n|---|---|---|---|---|---|---|---|\n%s", strings.Join(rows, "\n"))
}

// hashFloats is FNV-1a of h over the bits of f.
func hashFloats(h uint64, f []float32) uint64 {
	if h == 0 {
		h = 14695981039346656037
	}
	for _, v := range f {
		u := math.Float32bits(v)
		for i := 0; i < 4; i++ {
			h = (h ^ uint64(byte(u>>(8*i)))) * 1099511628211
		}
	}
	return h
}
