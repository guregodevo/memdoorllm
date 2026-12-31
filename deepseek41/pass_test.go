package deepseek41

import (
	"encoding/binary"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/gguf"
)

// reference reads the fixtures' tokens and a file of llama.cpp's logits after
// each.
func reference(t *testing.T, file string, vocab int) ([]int, [][]float32) {
	t.Helper()
	text, err := os.ReadFile("testdata/tokens.txt")
	if err != nil {
		t.Fatal(err)
	}
	var tokens []int
	for _, f := range strings.Fields(string(text)) {
		id, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		tokens = append(tokens, id)
	}
	raw, err := os.ReadFile("testdata/" + file)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) != 4*vocab*len(tokens) {
		t.Fatalf("%d bytes of logits for %d tokens of %d", len(raw), len(tokens), vocab)
	}
	rows := make([][]float32, len(tokens))
	for i := range rows {
		rows[i] = make([]float32, vocab)
		for j := range rows[i] {
			rows[i][j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*(i*vocab+j):]))
		}
	}
	return tokens, rows
}

// The pass over the window alone, token by token, is llama.cpp's: 36 tokens
// through a window of 4, so every layer drops keys.
func TestHostPassOverTheWindowIsLlamaCpps(t *testing.T) {
	set, err := gguf.OpenSet("testdata/window/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	m, err := OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}
	tokens, want := reference(t, "window/logits.f32", m.Vocab)
	if len(tokens) <= 2*m.Window {
		t.Fatalf("%d tokens for a window of %d", len(tokens), m.Window)
	}
	cv := m.New()
	worst, span := 0.0, 0.0
	for i, tok := range tokens {
		got, err := cv.Next(tok)
		if err != nil {
			t.Fatal(err)
		}
		for j := range got {
			worst = math.Max(worst, math.Abs(float64(got[j]-want[i][j])))
			span = math.Max(span, math.Abs(float64(want[i][j])))
		}
		if a, b := argmax(got), argmax(want[i]); a != b {
			t.Errorf("token %d: the highest logit is %d, llama.cpp's %d", i, a, b)
		}
	}
	t.Logf("%d tokens: largest difference %.2g of logits within %.3g", len(tokens), worst, span)
	// llama.cpp's own logits move 1e-5 between one batch and a token at a time.
	if worst > 1e-4 {
		t.Fatalf("largest difference %.3g, over 1e-4", worst)
	}
}

func argmax(x []float32) int {
	at := 0
	for i, v := range x {
		if v > x[at] {
			at = i
		}
	}
	return at
}

// The whole tiny model is llama.cpp's: compressed rows of two tokens and
// of one, the layers that pick them, the candidate blocks, the lookups,
// YaRN's rotation, 36 tokens past every limit.
func TestHostPassOfTheWholeModelIsLlamaCpps(t *testing.T) {
	set, _ := tiny(t)
	m, err := OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}
	tokens, want := reference(t, "tiny/logits.f32", m.Vocab)
	worst, other := against(t, m, tokens, want)
	t.Logf("against llama.cpp: largest difference %.2g, the highest logit another at %d of %d tokens", worst, other, len(tokens))
	if worst > 1e-4 || other > 0 {
		t.Errorf("largest difference %.3g (limit 1e-4), %d tokens with another highest logit", worst, other)
	}

	// Each part of the rows reaches the logits: without it they are not
	// llama.cpp's.
	swap := func(name string) func(*Host) {
		return func(h *Host) { w := h.w[name]; w[0], w[len(w)-1] = w[len(w)-1], w[0] }
	}
	for name, breakIt := range map[string]func(*Host){
		"YaRN's scaling":             func(h *Host) { h.YarnFactor = 0 },
		"YaRN's ramp":                func(h *Host) { h.YarnBetaSlow = 0.01 },
		"the rows' own base":         func(h *Host) { h.CompressRopeBase = h.RopeBase },
		"the rows a query reads":     func(h *Host) { h.TopK-- },
		"the candidate blocks' size": func(h *Host) { h.CandBlock++ },
		"the candidate blocks kept":  func(h *Host) { h.CandBlocks-- },
		"a pair's weights":           swap("blk.1.attn_compressor_gate.weight"),
		"a row's values":             swap("blk.3.attn_compressor_kv.weight"),
		"a row's norm":               swap("blk.3.attn_compressor_norm.weight"),
		"a row's index key":          swap("blk.3.indexer.attn_k.weight"),
		"the index queries":          swap("blk.5.indexer.attn_q_b.weight"),
		"the index heads' weights":   swap("blk.1.indexer.proj.weight"),
	} {
		broken, err := OpenHost(set)
		if err != nil {
			t.Fatal(err)
		}
		breakIt(broken)
		if d, _ := against(t, broken, tokens, want); d < 1e-3 {
			t.Errorf("%s: broken, and still within %.2g of llama.cpp", name, d)
		}
	}
}

// against runs the tokens and returns the largest difference from the logits
// wanted, and the tokens at which the highest logit is another.
func against(t *testing.T, m *Host, tokens []int, want [][]float32) (worst float64, other int) {
	t.Helper()
	cv := m.New()
	for i, tok := range tokens {
		got, err := cv.Next(tok)
		if err != nil {
			t.Fatal(err)
		}
		for j := range got {
			worst = math.Max(worst, math.Abs(float64(got[j]-want[i][j])))
		}
		if argmax(got) != argmax(want[i]) {
			other++
		}
	}
	return worst, other
}

// The arithmetic holds on the real build's weight types: a model whose
// experts are IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and Q2_K, its
// projections Q8_0 and its head Q6_K, decoded by package gguf and run by the
// same pass, gives the logits llama.cpp gives for those weights decoded.
func TestHostPassOnTheBuildsWeightTypesIsLlamaCpps(t *testing.T) {
	set, err := gguf.OpenSet("testdata/quant/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	types := map[string]int{}
	for _, name := range set.TensorNames() {
		typ, _, _, err := set.Info(name)
		if err != nil {
			t.Fatal(err)
		}
		types[typ]++
	}
	for _, typ := range []string{"IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "Q2_K", "Q6_K", "Q8_0", "F32"} {
		if types[typ] == 0 {
			t.Errorf("no tensor of type %s in the model: it has %v", typ, types)
		}
	}
	m, err := OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}

	tokens, decoded := reference(t, "quant/logits-decoded.f32", m.Vocab)
	worst, other := against(t, m, tokens, decoded)
	t.Logf("against llama.cpp on the weights decoded: largest difference %.2g, the highest logit another at %d of %d tokens", worst, other, len(tokens))
	if worst > 1e-4 || other > 0 {
		t.Errorf("largest difference %.3g (limit 1e-4), %d tokens with another highest logit", worst, other)
	}

	// ggml's quantized kernels on the CPU round the activations as well as
	// the weights: the same model, 0.33 away at most when this was written.
	// Not the arithmetic's reference; a bound on what a kernel may add.
	_, kernels := reference(t, "quant/logits.f32", m.Vocab)
	worst, other = against(t, m, tokens, kernels)
	t.Logf("against llama.cpp's quantized kernels: largest difference %.2g, the highest logit another at %d of %d tokens", worst, other, len(tokens))
	if worst > 0.5 {
		t.Errorf("largest difference %.3g from ggml's quantized kernels, over 0.5", worst)
	}
}

// The lookup is llama.cpp's: the window's model with the two lookup
// layers, its table in Q5_K as the real build's, read by row from the file.
// Token 30 has no id in the token map, so the n-grams that reach it stop.
func TestHostPassWithTheLookupIsLlamaCpps(t *testing.T) {
	set, err := gguf.OpenSet("testdata/lookup/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	if typ, _, _, err := set.Info(table); err != nil || typ != "Q5_K" {
		t.Fatalf("the table is %s (%v), want Q5_K", typ, err)
	}
	m, err := OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}
	if _, held := m.w[table]; held || len(m.LookupLayers) != 2 {
		t.Fatalf("the table decoded whole: %v; lookups at %v", held, m.LookupLayers)
	}
	tokens, want := reference(t, "lookup/logits.f32", m.Vocab)
	worst, other := against(t, m, tokens, want)
	t.Logf("against llama.cpp: largest difference %.2g, the highest logit another at %d of %d tokens", worst, other, len(tokens))
	if worst > 1e-4 || other > 0 {
		t.Errorf("largest difference %.3g (limit 1e-4), %d tokens with another highest logit", worst, other)
	}

	// Each part of the lookup reaches the logits: without it they are not
	// llama.cpp's.
	for name, breakIt := range map[string]func(*Host){
		"no token before the first is the pad": func(h *Host) { h.Pad = (h.Pad + 1) % int32(len(h.TokenMap)) },
		"a token with no id stops the n-gram":  func(h *Host) { h.TokenMap = append([]int32(nil), h.TokenMap...); h.TokenMap[30] = 7 },
		"the multipliers":                      func(h *Host) { h.Multiplier = append([]uint64(nil), h.Multiplier...); h.Multiplier[1]++ },
		"the heads' offsets":                   func(h *Host) { h.Offsets = append([]uint64(nil), h.Offsets...); h.Offsets[3]++ },
		"the gate":                             func(h *Host) { g := h.w["blk.1.engram_gate.weight"]; g[0], g[len(g)-1] = g[len(g)-1], g[0] },
	} {
		broken, err := OpenHost(set)
		if err != nil {
			t.Fatal(err)
		}
		breakIt(broken)
		if d, _ := against(t, broken, tokens, want); d < 1e-3 {
			t.Errorf("%s: broken, and still within %.2g of llama.cpp", name, d)
		}
	}
}

// rows/ is the whole model with 16 index heads, llama.cpp's too, and no
// query has two rows or two candidate blocks of one score at the edge of
// its pick: taking equal scores in index order gives the same logits as
// taking them in the reference's order. A device's pick is held to it.
func TestHostPassOfTheRowsModelHasNoTiedPicks(t *testing.T) {
	set, err := gguf.OpenSet("testdata/rows/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { set.Close() })
	m, err := OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}
	tokens, want := reference(t, "rows/logits.f32", m.Vocab)
	worst, other := against(t, m, tokens, want)
	t.Logf("against llama.cpp: largest difference %.2g, the highest logit another at %d of %d tokens", worst, other, len(tokens))
	if worst > 1e-4 || other > 0 {
		t.Errorf("largest difference %.3g (limit 1e-4), %d tokens with another highest logit", worst, other)
	}
	m.pickInOrder = true
	// The same rows, added in another order: f32's noise and no more.
	if d, _ := against(t, m, tokens, want); d > 1e-4 {
		t.Errorf("equal scores taken in index order: %.3g from llama.cpp, %.3g in the reference's order: a tie at the edge of a pick", d, worst)
	}
	// tiny/, with 2 index heads, has such ties: the check sees them.
	tiny, _ := tiny(t)
	h, err := OpenHost(tiny)
	if err != nil {
		t.Fatal(err)
	}
	h.pickInOrder = true
	tokens, want = reference(t, "tiny/logits.f32", h.Vocab)
	if d, _ := against(t, h, tokens, want); d < 1e-3 {
		t.Errorf("tiny/ with equal scores taken in index order is %.3g from llama.cpp: its ties were expected to show", d)
	}
}
