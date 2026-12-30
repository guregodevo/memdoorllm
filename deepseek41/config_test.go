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

// tiny opens the tiny model testdata/gen_fixture.py writes.
func tiny(t *testing.T) (*gguf.Set, Config) {
	t.Helper()
	set, err := gguf.OpenSet("testdata/tiny/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { set.Close() })
	c, err := ReadConfig(set.Metadata())
	if err != nil {
		t.Fatal(err)
	}
	return set, c
}

func shapesOf(t *testing.T, set *gguf.Set) map[string][]int {
	t.Helper()
	shapes := map[string][]int{}
	for _, name := range set.TensorNames() {
		_, _, shape, err := set.Info(name)
		if err != nil {
			t.Fatal(err)
		}
		shapes[name] = shape
	}
	return shapes
}

// The tiny model has every kind of layer the real one has: without one, the
// reference's logits would not hold the pass to that part.
func TestTinyModelHasEveryKindOfLayer(t *testing.T) {
	_, c := tiny(t)
	kinds := map[string]bool{}
	for i := 0; i < c.Layers; i++ {
		kind := "ratio " + strconv.Itoa(c.Ratio[i])
		if c.Ratio[i] > 0 {
			switch {
			case c.KVSourceOf(i) == i:
				kind += ", makes rows"
			case c.IndexSourceOf(i) == i:
				kind += ", picks rows of an earlier layer"
			default:
				kind += ", reads an earlier layer's rows and choice"
			}
			if c.CandSource == i {
				kind += ", picks candidate blocks"
			} else if c.CandSource >= 0 && i > c.CandSource && c.IndexSourceOf(i) == i {
				kind += ", scores inside candidate blocks"
			}
		}
		kinds[kind] = true
	}
	for _, want := range []string{
		"ratio 0",
		"ratio 2, makes rows",
		"ratio 2, reads an earlier layer's rows and choice",
		"ratio 1, makes rows, picks candidate blocks",
		"ratio 1, reads an earlier layer's rows and choice",
		"ratio 1, picks rows of an earlier layer, scores inside candidate blocks",
	} {
		if !kinds[want] {
			t.Errorf("no layer of kind %q; the model has %v", want, kinds)
		}
	}
	if len(c.LookupLayers) != 2 || c.Ratio[c.LookupLayers[0]] == c.Ratio[c.LookupLayers[1]] {
		t.Errorf("lookup layers %v: two, of different kinds", c.LookupLayers)
	}
}

func TestTinyModelsTensorsAreTheSizes(t *testing.T) {
	set, c := tiny(t)
	missing, wrong, unclaimed := c.Check(shapesOf(t, set))
	if len(missing)+len(wrong)+len(unclaimed) > 0 {
		t.Fatalf("missing %v\nwrong %v\nunclaimed %v", missing, wrong, unclaimed)
	}
	if n := len(set.TensorNames()); n != len(c.Tensors()) {
		t.Fatalf("%d tensors in the file, %d in the model", n, len(c.Tensors()))
	}
}

func TestCheckNamesWhatDiffers(t *testing.T) {
	set, c := tiny(t)
	shapes := shapesOf(t, set)
	delete(shapes, "blk.1.engram_gate.weight")
	shapes["blk.0.attn_q_b.weight"] = []int{c.QRank, 1}
	shapes["blk.0.surprise.weight"] = []int{1}
	shapes["blk.0.exp_probs_b_vl.bias"] = []int{c.Experts}
	missing, wrong, unclaimed := c.Check(shapes)
	if len(missing) != 1 || missing[0] != "blk.1.engram_gate.weight" {
		t.Errorf("missing %v", missing)
	}
	if len(wrong) != 1 || !strings.HasPrefix(wrong[0], "blk.0.attn_q_b.weight ") {
		t.Errorf("wrong %v", wrong)
	}
	if len(unclaimed) != 1 || unclaimed[0] != "blk.0.surprise.weight" {
		t.Errorf("unclaimed %v", unclaimed)
	}
}

func TestReadConfigRefusesWhatItDoesNotRead(t *testing.T) {
	set, _ := tiny(t)
	for key, value := range map[string]any{
		"general.architecture":                    "deepseek4",
		"deepseek41.attention.head_count_kv":      uint32(2),
		"deepseek41.expert_gating_func":           uint32(1),
		"deepseek41.hash_layer_count":             uint32(1),
		"deepseek41.attention.kv_source_layers":   []any{uint32(3)},
		"deepseek41.ple.head_offsets":             []any{uint64(0)},
		"deepseek41.attention.output_group_count": uint32(3),
	} {
		meta := map[string]any{}
		for k, v := range set.Metadata() {
			meta[k] = v
		}
		meta[key] = value
		if _, err := ReadConfig(meta); err == nil {
			t.Errorf("%s = %v: read without an error", key, value)
		}
	}
	meta := map[string]any{}
	for k, v := range set.Metadata() {
		meta[k] = v
	}
	delete(meta, "deepseek41.attention.sliding_window")
	if _, err := ReadConfig(meta); err == nil || !strings.Contains(err.Error(), "sliding_window") {
		t.Errorf("no sliding_window: %v", err)
	}
}

// The reference is llama.cpp's logits for testdata/tiny/tokens.txt, one row a
// token (testdata/reference.sh). The pass is held to them; here, that the
// files are what the pass will read.
func TestReferenceLogitsAreARowAToken(t *testing.T) {
	_, c := tiny(t)
	text, err := os.ReadFile("testdata/tiny/tokens.txt")
	if err != nil {
		t.Fatal(err)
	}
	tokens := strings.Fields(string(text))
	for _, tok := range tokens {
		if id, err := strconv.Atoi(tok); err != nil || id < 0 || id >= c.Vocab {
			t.Fatalf("token %q of a vocabulary of %d", tok, c.Vocab)
		}
	}
	// Long enough to pass every limit the pass changes at.
	rows1 := len(tokens) // a layer of ratio 1 has a row a token
	switch {
	case len(tokens) <= c.Window, len(tokens) <= c.YarnContext:
		t.Fatalf("%d tokens: within the window %d or YaRN's context %d", len(tokens), c.Window, c.YarnContext)
	case len(tokens)/2 <= c.TopK:
		t.Fatalf("%d tokens: a layer of ratio 2 never has more than %d rows", len(tokens), c.TopK)
	case rows1 <= c.CandBlocks*c.CandBlock:
		t.Fatalf("%d rows: within the %d candidate blocks of %d", rows1, c.CandBlocks, c.CandBlock)
	case c.CandBlocks*c.CandBlock <= c.TopK:
		t.Fatalf("%d candidate rows for %d read: nothing to pick inside them", c.CandBlocks*c.CandBlock, c.TopK)
	}
	raw, err := os.ReadFile("testdata/tiny/logits.f32")
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) != 4*len(tokens)*c.Vocab {
		t.Fatalf("%d bytes of logits, %d tokens of %d", len(raw), len(tokens), c.Vocab)
	}
	for i := 0; i < len(raw); i += 4 {
		if v := math.Float32frombits(binary.LittleEndian.Uint32(raw[i:])); math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logit %d is %v", i/4, v)
		}
	}
}
