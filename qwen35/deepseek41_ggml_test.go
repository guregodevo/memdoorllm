//go:build ggml

package qwen35

import (
	"encoding/binary"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/deepseek41"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/gguf"
	"github.com/guregodevo/memdoorllm/qwen"
)

const ds41 = "../deepseek41/testdata/"

func ds41Tokens(t *testing.T) []int32 {
	t.Helper()
	raw, err := os.ReadFile(ds41 + "tokens.txt")
	if err != nil {
		t.Fatal(err)
	}
	var ids []int32
	for _, f := range strings.Fields(string(raw)) {
		n, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, int32(n))
	}
	return ids
}

// ds41Logits is llama.cpp's logits for the tokens, a row a token.
func ds41Logits(t *testing.T, file string, tokens int) [][]float32 {
	t.Helper()
	raw, err := os.ReadFile(ds41 + file)
	if err != nil {
		t.Fatal(err)
	}
	vocab := len(raw) / 4 / tokens
	out := make([][]float32, tokens)
	for i := range out {
		out[i] = make([]float32, vocab)
		for j := range out[i] {
			out[i][j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[(i*vocab+j)*4:]))
		}
	}
	return out
}

// ds41Host is the pass written on the host (deepseek41.Host, itself held to
// llama.cpp's f32 logits) keeping its keys as half floats, as the stack's
// caches do: what the stack's logits are held to closely. llama.cpp's own
// logits are with f32 keys, and bound them from further.
func ds41Host(t *testing.T, dir string, ids []int32) [][]float32 {
	t.Helper()
	set, err := gguf.OpenSet(ds41 + dir + "/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	h, err := deepseek41.OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}
	h.HalfKeys = true
	cv := h.New()
	var out [][]float32
	for _, id := range ids {
		l, err := cv.Next(int(id))
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, l)
	}
	return out
}

func ds41Model(t *testing.T, b engine.Backend, dir string) *Model {
	t.Helper()
	m, st, err := LoadGGUF(b, ds41+dir+"/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	return m
}

// worst is the largest difference between got and want, and how many rows'
// top tokens differ.
func worst(got, want [][]float32) (diff float64, tops int) {
	top := func(v []float32) int {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return best
	}
	for i := range want {
		for j := range want[i] {
			diff = math.Max(diff, math.Abs(float64(got[i][j]-want[i][j])))
		}
		if top(got[i]) != top(want[i]) {
			tops++
		}
	}
	return diff, tops
}

// held checks the stack's logits for the tokens, a row each, against the
// host pass with half keys and against llama.cpp's.
//
// The stack keeps keys as half floats. The host pass with half keys is the
// same arithmetic, so most tokens agree to f32's noise; a key value that
// lies on a half float's rounding boundary rounds the other way after a
// difference of 1e-6, and the logits move by up to 1e-3 while that key is
// in the window (4 tokens here). llama.cpp's logits are with f32 keys:
// 7e-3 from the host pass with half keys on the window-only model.
func held(t *testing.T, what string, got, host, llama [][]float32, hostLimit, llamaLimit float64) {
	exact := hostLimit < 0.1 // f32 weights: the host pass is the same arithmetic
	t.Helper()
	close := 0
	for i := range got {
		if d, _ := worst(got[i:i+1], host[i:i+1]); d <= 5e-5 {
			close++
		}
	}
	dh, th := worst(got, host)
	dl, tl := worst(got, llama)
	t.Logf("%s: %d of %d tokens within 5e-5 of the host pass with half keys, the furthest %.3g; llama.cpp's f32 logits within %.3g; top tokens differing: %d and %d",
		what, close, len(got), dh, dl, th, tl)
	if dh > hostLimit || dl > llamaLimit || th != 0 || tl != 0 || exact && 3*close < len(got) {
		t.Errorf("%s: %.3g from the host pass (limit %g), %.3g from llama.cpp (limit %g), %d of %d tokens within 5e-5 (a third wanted), top tokens differing: %d and %d",
			what, dh, hostLimit, dl, llamaLimit, close, len(got), th, tl)
	}
}

// ds41Run is the three ways the stack reads the tokens of a tiny model, each
// held to the references: a token at a time on a conversation's caches, one
// prompt, and a prompt then a reply.
func ds41Run(t *testing.T, dir, llamaFile string, hostLimit, llamaLimit float64, cells int) {
	b := ggml.New()
	t.Cleanup(b.Close)
	b.SetScoresF32(true) // as the engine opens a described model
	ids := ds41Tokens(t)
	llama, host := ds41Logits(t, llamaFile, len(ids)), ds41Host(t, dir, ids)
	m := ds41Model(t, b, dir)
	if cells > 0 {
		// The conversations' keys in the block store, as a server keeps them.
		was := engine.MoveRows
		engine.MoveRows = true
		t.Cleanup(func() { engine.MoveRows = was })
		if !m.SetCells(b, cells) {
			t.Fatal("the model takes no store of cells")
		}
	}
	rows := func(l engine.Tensor) [][]float32 {
		v := b.Floats(b.Cast(l, engine.F32))
		n := l.Shape()[1]
		out := make([][]float32, n)
		for i := range out {
			out[i] = v[i*len(v)/n : (i+1)*len(v)/n]
		}
		return out
	}
	caches := m.NewCaches()
	var got [][]float32
	for i := range ids {
		got = append(got, rows(m.forwardCachedT(b, b.FromInt32(ids[i:i+1], 1), 1, i, caches))...)
	}
	held(t, "a token at a time", got, host, llama, hostLimit, llamaLimit)

	held(t, "one prompt", rows(m.forwardAllT(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.NewCaches())), host, llama, hostLimit, llamaLimit)

	caches = m.NewCaches()
	const cut = 11
	got = rows(m.forwardAllT(b, b.FromInt32(ids[:cut], cut), cut, 0, caches))
	for i := cut; i < len(ids); i++ {
		got = append(got, rows(m.forwardCachedT(b, b.FromInt32(ids[i:i+1], 1), 1, i, caches))...)
	}
	held(t, "a prompt and a reply", got, host, llama, hostLimit, llamaLimit)

	// Several conversations in one step each get the logits they get alone
	// (AGENTS.md rule 3): three sessions at different lengths, their
	// prompts read, then 20 steps of the batched decoder a server runs.
	b.PinAll()
	pin := func(cs []qwen.LayerCache) {
		if sw, ok := engine.Backend(b).(engine.Sweeper); ok {
			for _, c := range cs {
				sw.Pin(c.Tensors()...)
			}
		}
	}
	starts := []int{3, 5, 9} // conversation j's prompt is the first starts[j] tokens
	batch := make([][]qwen.LayerCache, len(starts))
	for j, s := range starts {
		ses := m.NewSession()
		ses.Prefill(b, ids[:s], nil)
		batch[j] = ses.Caches
		pin(batch[j])
	}
	d := m.NewBatchDecoder()
	ran := map[string]int{}
	per := make([][][]float32, len(starts))
	for step := 0; step < 20; step++ {
		var next []int32
		var offsets []int
		for _, s := range starts {
			next, offsets = append(next, ids[s+step]), append(offsets, s+step)
		}
		got := d.Step(b, next, offsets, batch)
		ran[d.Ran()]++
		V := len(got) / len(starts)
		for j := range starts {
			per[j] = append(per[j], append([]float32(nil), got[j*V:(j+1)*V]...))
			pin(batch[j])
		}
	}
	t.Logf("steps by how they ran: %v", ran)
	for j, s := range starts {
		held(t, "conversation "+strconv.Itoa(j)+" of 3 in one step", per[j], host[s:s+20], llama[s:s+20], hostLimit, llamaLimit)
	}
}

// THE DESCRIBED FORWARD IS LLAMA.CPP'S.
//
// The window-only tiny model, loaded from its GGUF on its description and
// run in the stack on ggml.
func TestDeepSeek41Window(t *testing.T) {
	ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 0)
}

// The same with the conversations' keys in the block store.
func TestDeepSeek41WindowOnTheStore(t *testing.T) {
	ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 16*engine.CellBlock)
}

// The same on the build's weight types: the experts in the 1- and 2-bit
// types, the projections Q8_0, the head Q6_K, each on the device as the
// file stores it and multiplied by ggml's kernels for its type, which
// round the activations too (llama.cpp's do: its own logits on these
// weights are 0.33 from the arithmetic on them decoded). So the stack is
// held closely to llama.cpp's logits on the quantized weights, and from
// further to the host pass, which decodes them.
func TestDeepSeek41OnTheBuildsWeightTypes(t *testing.T) {
	ds41Run(t, "quant", "quant/logits.f32", 0.5, 0.5, 0)
}
