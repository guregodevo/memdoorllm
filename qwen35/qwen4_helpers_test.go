package qwen35

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// loadQwen4 loads a Qwen4 checkpoint in dir as the engine does: its
// config as its family reads it, its stack the description its config and
// tensors give.
func loadQwen4(b engine.Backend, st *safetensors.File, dir string) (*Model, error) {
	cfg, err := qwen.LoadConfig(dir)
	if err != nil {
		return nil, err
	}
	d, err := blocks.InferDir(dir)
	if err != nil {
		return nil, err
	}
	return LoadDescribed(b, st, cfg, d)
}

// loadTiny loads one of the models testdata/gen_fixture.py made with the
// reference implementation on b, and what the reference computed on it.
func loadTiny(t *testing.T, b engine.Backend, name string) (*Model, *safetensors.File) {
	t.Helper()
	dir := filepath.Join("testdata", "qwen4", "tiny-"+name)
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	m, err := loadQwen4(b, st, dir)
	if err != nil {
		t.Fatal(err)
	}
	want, err := safetensors.Open(filepath.Join(dir, "expected.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	return m, want
}

func wantFloats(t *testing.T, st *safetensors.File, name string) []float32 {
	t.Helper()
	_, _, raw, err := st.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

func wantInts(t *testing.T, st *safetensors.File, name string) []int32 {
	t.Helper()
	_, _, raw, err := st.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]int32, len(raw)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

// maxDiff is the largest absolute difference, and the largest value of want.
func maxDiff(got, want []float32) (diff, scale float64) {
	for i := range want {
		diff = math.Max(diff, math.Abs(float64(got[i]-want[i])))
		scale = math.Max(scale, math.Abs(float64(want[i])))
	}
	return diff, scale
}

// checkRepliesTogether decodes three conversations of the tiny model greedy
// for steps tokens, each alone on its session's own step and the three
// together on the batched decoder, where conversation 1 leaves after
// leaveAt steps (never when negative). Each reply decoded together must be
// the reply decoded alone, token for token, its logits within tol of the
// largest one.
func checkRepliesTogether(t *testing.T, b engine.Backend, m *Model, ids []int32, steps, leaveAt int, tol float64) {
	t.Helper()
	prompts := [][]int32{ids[:5], ids[10:13], ids[20:28]}
	pin := func(cs []qwen.LayerCache) {
		if sw, ok := b.(engine.Sweeper); ok {
			for _, c := range cs {
				sw.Pin(c.Tensors()...)
			}
		}
	}
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	alone := make([][]int32, len(prompts))
	aloneLogits := make([][][]float32, len(prompts))
	for j, p := range prompts {
		s := m.NewSession()
		tok, off := argmax(s.Prefill(b, p, nil)), len(p)
		for n := 0; n < steps; n++ {
			alone[j] = append(alone[j], tok)
			l := b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{tok}, 1), 1, off, s.Caches))
			aloneLogits[j] = append(aloneLogits[j], l)
			tok = argmax(l)
			off++
		}
	}
	caches := make([][]qwen.LayerCache, len(prompts))
	offsets := make([]int, len(prompts))
	toks := make([]int32, len(prompts))
	for j, p := range prompts {
		s := m.NewSession()
		toks[j], caches[j], offsets[j] = argmax(s.Prefill(b, p, nil)), s.Caches, len(p)
		pin(caches[j])
	}
	rows := []int{0, 1, 2}
	together := make([][]int32, len(prompts))
	d := m.NewBatchDecoder()
	ran := map[string]int{}
	worst := 0.0
	for n := 0; n < steps; n++ {
		if n == leaveAt {
			d.Settle()
			for _, c := range caches[1] { // conversation 1 leaves: its caches back as its own
				switch c := c.(type) {
				case *LinearCache:
					c.Carry()
				case *qwen.KVCache:
					c.Own()
				}
			}
			rows = []int{0, 2}
		}
		tk := make([]int32, len(rows))
		offs := make([]int, len(rows))
		cs := make([][]qwen.LayerCache, len(rows))
		for i, j := range rows {
			together[j] = append(together[j], toks[j])
			tk[i], offs[i], cs[i] = toks[j], offsets[j], caches[j]
		}
		got := d.Step(b, tk, offs, cs)
		ran[d.Ran()]++
		V := len(got) / len(rows)
		for i, j := range rows {
			row := got[i*V : (i+1)*V]
			if toks[j] == alone[j][n] {
				diff, scale := maxDiff(row, aloneLogits[j][n])
				worst = math.Max(worst, diff/scale)
				if diff > tol*scale {
					t.Errorf("step %d, conversation %d (row %d of %d): logits off by %.3g of %.3g", n, j, i, len(rows), diff, scale)
				}
			}
			toks[j] = argmax(row)
			if a := aloneLogits[j][n]; toks[j] != argmax(a) && len(together[j]) == n+1 && slices.Equal(together[j], alone[j][:n+1]) {
				// A split: a near tie (AGENTS.md rule 16) when the alone
				// step's two best tokens stand closer than the two steps
				// differ, and the reply goes on with the alone token; else
				// it stays split and fails below. Qwen4-35B-A3B's third
				// conversation at its first step: 0.080 apart, the steps
				// 0.326 (RTX 5090, ggml-cuda with vecdot-subnormal).
				diff, _ := maxDiff(row, a)
				gap := a[argmax(a)] - a[toks[j]]
				t.Logf("step %d, conversation %d splits: %d together, %d alone; the steps %.3g apart, the alone step's best two %.3g", n, j, toks[j], argmax(a), diff, gap)
				if float64(gap) <= diff {
					toks[j] = argmax(a)
				}
			}
			offsets[j]++
			pin(caches[j])
		}
	}
	t.Logf("steps by how they ran: %v; logits off by at most %.3g of the largest", ran, worst)
	for j := range prompts {
		n := len(together[j])
		same := 0
		for same < n && together[j][same] == alone[j][same] {
			same++
		}
		if same != n {
			t.Errorf("conversation %d parts at token %d of %d: together %v, alone %v", j, same, n, together[j][same:min(n, same+4)], alone[j][same:min(n, same+4)])
		}
	}
}

// checkPromptsTogether reads four conversations' prompts in one forward
// (Model.PrefillRows): three that begin, of 9, 5 and 14 tokens, and one
// that goes on 7 tokens after the 6 its caches hold. Each conversation's
// next token after one more token of its own must have the logits it has
// when its prompt is read alone, within tol of the largest, and its caches
// the length of its tokens.
// checkPromptsTogether holds four prompts read in one forward to each read
// alone: to tol of the largest logit, or, where exact gives the logits of
// each read alone on a backend that rounds as written (a GPU's held to
// ggml's CPU), to the backend's own rounding of the prompt alone.
func checkPromptsTogether(t *testing.T, b engine.Backend, m *Model, ids []int32, tol float64, exact func(cuda bool) [][]float32) {
	t.Helper()
	cuda := false
	if c, ok := b.(interface{ IsCUDA() bool }); ok && c.IsCUDA() {
		cuda = true
	}
	got, want := promptsTogether(t, b, m, ids, cuda)
	var ref [][]float32
	if exact != nil {
		ref = exact(cuda)
	}
	worst := 0.0
	for j := range got {
		d, scale := maxDiff(got[j], want[j])
		worst = math.Max(worst, d/scale)
		if ref != nil {
			// On a GPU a prompt read alone is itself off the CPU's
			// logits by TF32's rounding, 0.09 to 0.32 of the largest on
			// the tiny model (RTX 3090): read with others it must move
			// less than that, or the rows are read wrong (#512).
			if own, _ := maxDiff(want[j], ref[j]); d > own {
				t.Errorf("conversation %d: read together, logits off by %.3g of %.3g from its prompt read alone, more than the GPU's own rounding of it (%.3g from the CPU's)", j, d, scale, own)
			}
		} else if d > tol*scale {
			t.Errorf("conversation %d: logits off by %.3g of %.3g from its prompt read alone", j, d, scale)
		}
	}
	t.Logf("prompts read together: logits off by at most %.3g of the largest", worst)
}

// promptsTogether reads four conversations' prompts in one forward
// (Model.PrefillRows) and each alone, and returns the logits of the token
// after each: read together, and alone. cuda picks the prompts a GPU reads
// past 8 rows.
func promptsTogether(t *testing.T, b engine.Backend, m *Model, ids []int32, cuda bool) (together, alone [][]float32) {
	t.Helper()
	type conv struct {
		held, read []int32 // what its caches hold, and what the forward reads
		next       int32
	}
	convs := []conv{
		{nil, ids[0:9], ids[9]},
		{nil, ids[20:25], ids[25]},
		{ids[30:36], ids[36:43], ids[43]},
		{nil, ids[10:24], ids[24]},
	}
	if cuda {
		// ggml-cuda takes an f32 matmul of up to 8 rows with its own
		// kernel and of more with cuBLAS in TF32, which rounds to 1e-3
		// (AGENTS.md): prompts of 5 and 7 tokens read with others were
		// 0.2 of the tiny model's largest logit from themselves alone.
		// Every prompt here is past 8 rows, so both reads take cuBLAS.
		convs[1] = conv{nil, ids[20:29], ids[29]}
		convs[2] = conv{ids[30:36], ids[36:45], ids[45]}
	}
	one := func(toks []int32, at int, caches []qwen.LayerCache) []float32 {
		return b.Floats(b.Cast(m.forwardCachedT(b, b.FromInt32(toks, len(toks)), len(toks), at, caches), engine.F32))
	}
	caches := make([][]qwen.LayerCache, len(convs))
	prompts := make([][]int32, len(convs))
	for j, c := range convs {
		caches[j], prompts[j] = m.newCaches(), c.read
		if len(c.held) > 0 {
			one(c.held, 0, caches[j])
		}
	}
	if !m.PrefillRows(b, caches, prompts) {
		t.Fatal("the prompts were not read together")
	}
	for j, c := range convs {
		n := len(c.held) + len(c.read)
		for at, cc := range caches[j] {
			if cc.Len() != n {
				t.Errorf("conversation %d, cache %d: %d tokens, want %d", j, at, cc.Len(), n)
			}
		}
		got := one([]int32{c.next}, n, caches[j])
		aloneC := m.newCaches()
		if len(c.held) > 0 {
			one(c.held, 0, aloneC)
		}
		one(c.read, len(c.held), aloneC)
		together = append(together, got)
		alone = append(alone, one([]int32{c.next}, n, aloneC))
	}
	return together, alone
}
