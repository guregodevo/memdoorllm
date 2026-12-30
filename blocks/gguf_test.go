package blocks

import (
	"bytes"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/gguf"
	"github.com/guregodevo/memdoorllm/safetensors"
)

func ggufModel(t *testing.T, dir string) (map[string]any, map[string][]int) {
	t.Helper()
	set, err := gguf.OpenSet("../deepseek41/testdata/" + dir + "/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { set.Close() })
	shapes := map[string][]int{}
	for _, n := range set.TensorNames() {
		_, _, shape, err := set.Info(n)
		if err != nil {
			t.Fatal(err)
		}
		shapes[n] = append([]int(nil), shape...)
	}
	return set.Metadata(), shapes
}

// The three tiny DeepSeek V4.1 models are described from their GGUF with no
// key and no tensor unread but the one the text model does not read.
func TestGGUFIsDescribedWithNothingUnread(t *testing.T) {
	for _, dir := range []string{"window", "quant", "tiny"} {
		meta, shapes := ggufModel(t, dir)
		m, cfg, unread, err := InferGGUF(meta, shapes)
		if err != nil {
			t.Fatalf("%s: %v", dir, err)
		}
		if u := cfg.Unread(); len(u) > 0 {
			t.Errorf("%s: config keys unread: %v", dir, u)
		}
		for _, n := range unread {
			if !strings.HasSuffix(n, ".exp_probs_b_vl.bias") {
				t.Errorf("%s: tensor %s unread", dir, n)
			}
		}
		// Every tensor of the file is one a block owns, under its new name.
		var names []string
		for n := range shapes {
			to, ok := m.Renames[n]
			if !ok {
				to = n
			}
			names = append(names, to)
		}
		missing, unclaimed := m.Check(names)
		if len(missing) > 0 || len(unclaimed) != len(unread) {
			t.Errorf("%s: missing %v, unclaimed %v, unread %v", dir, missing, unclaimed, unread)
		}
		if len(m.Layers) != cfg.Int("num_hidden_layers") || m.HC != 4 || m.Rank == nil || !m.ExpertSqrtSoftplus || m.SwiGLUClamp == 0 || m.SwiGLULimit != 0 {
			t.Errorf("%s: %d layers, %d streams, rank %v, sqrt-softplus %v, clamp %v", dir, len(m.Layers), m.HC, m.Rank, m.ExpertSqrtSoftplus, m.SwiGLUClamp)
		}
		for i, l := range m.Layers {
			if l.Mixer.Kind != RankAttention || l.FFN.Kind != RoutedExperts || l.MixerHC.Kind != SinkhornHyperConnection || l.FFNHC.Kind != SinkhornHyperConnection || l.Window == 0 {
				t.Errorf("%s layer %d: %+v", dir, i, l)
			}
		}
	}
}

// The model with every kind of layer: which layers make rows, pick them,
// read another's, and where the lookup is.
func TestGGUFRowsAndLookupAreTheConfigs(t *testing.T) {
	meta, shapes := ggufModel(t, "tiny")
	m, _, _, err := InferGGUF(meta, shapes)
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, l := range m.Layers {
		got = append(got, fmt.Sprintf("%d/%d/%d/%v/%v/%v", l.Ratio, l.RowsFrom, l.PickFrom, l.Compressor.Kind != "", l.Indexer.Kind != "", l.Engram.Kind != ""))
	}
	// ratio / rows from / picked by / makes rows / picks / lookup before
	want := "[0/-1/-1/false/false/false 2/1/1/true/true/true 2/1/1/false/false/false 1/3/3/true/true/false 1/3/3/false/false/true 1/3/5/false/true/false]"
	if fmt.Sprint(got) != want {
		t.Errorf("layers\n got %v\nwant %v", got, want)
	}
	if m.Rows == nil || m.Rows.TopK != 3 || m.Rows.CandFrom != 3 || m.Rows.CandBlocks != 3 || m.Rows.CandBlock != 2 || m.Rows.YarnContext != 16 {
		t.Errorf("rows %+v", m.Rows)
	}
	if m.Engram == nil || m.Engram.N != 4 || m.Engram.PerN != 2 || len(m.Engram.Sizes) != 12 || m.EngramTable.Path != "model.engram_table" {
		t.Errorf("lookup %+v, table %v", m.Engram, m.EngramTable)
	}
	if w, _, _, err := InferGGUF(ggufModel(t, "window")); err != nil || w.Rows != nil || w.Engram != nil {
		t.Errorf("window-only model: rows %v, lookup %v, %v", w.Rows, w.Engram, err)
	}
}

// What the description does not read is refused, by name.
func TestGGUFRefusesWhatItDoesNotDescribe(t *testing.T) {
	for name, change := range map[string]func(meta map[string]any, shapes map[string][]int){
		"blk.0.surprise.weight":  func(_ map[string]any, s map[string][]int) { s["blk.0.surprise.weight"] = []int{4} },
		"blk.2.attn_kv.weight":   func(_ map[string]any, s map[string][]int) { delete(s, "blk.2.attn_kv.weight") },
		"blk.1.attn_q_b.weight":  func(_ map[string]any, s map[string][]int) { s["blk.1.attn_q_b.weight"] = []int{12, 60} },
		"blk.3.hc_ffn_fn.weight": func(_ map[string]any, s map[string][]int) { s["blk.3.hc_ffn_fn.weight"] = []int{128, 20} },
		"index_source_layer_ids": func(m map[string]any, _ map[string][]int) {
			m["deepseek41.attention.indexer.source_layers"] = []any{int32(1), int32(3)}
		},
		"swiglu_clamp_exp":       func(m map[string]any, _ map[string][]int) { m["deepseek41.swiglu_clamp_exp"].([]any)[2] = float32(9) },
		"architecture":           func(m map[string]any, _ map[string][]int) { m["general.architecture"] = "llama" },
		"blk.4.engram_kv.weight": func(_ map[string]any, s map[string][]int) { delete(s, "blk.4.engram_kv.weight") },
		"per_layer_token_embd":   func(_ map[string]any, s map[string][]int) { s["per_layer_token_embd.weight"][1]++ },
		"attn_compressor_gate":   func(_ map[string]any, s map[string][]int) { delete(s, "blk.1.attn_compressor_gate.weight") },
		"blk.5.indexer.attn_k":   func(_ map[string]any, s map[string][]int) { s["blk.5.indexer.attn_k.weight"] = []int{16, 12} },
		"blk.0.exp_probs_b.bias": func(_ map[string]any, s map[string][]int) { delete(s, "blk.0.exp_probs_b.bias") },
		"blk.2.ffn_up_shexp":     func(_ map[string]any, s map[string][]int) { delete(s, "blk.2.ffn_up_shexp.weight") },
		"blk.2.ffn_gate_exps":    func(_ map[string]any, s map[string][]int) { delete(s, "blk.2.ffn_gate_exps.weight") },
	} {
		meta, shapes := ggufModel(t, "tiny")
		change(meta, shapes)
		_, _, _, err := InferGGUF(meta, shapes)
		if err == nil {
			t.Errorf("%s changed: described all the same", name)
			continue
		}
		t.Logf("%s: %v", name, err)
	}
}

// A GGUF opened as a described model: every tensor the description names is
// in the checkpoint under that name, with the shape Infer read, and the
// bytes and values the GGUF reader gives for it; a row is read by itself,
// a quantized one too.
func TestOpenGGUFHoldsEveryTensorTheDescriptionNames(t *testing.T) {
	for _, dir := range []string{"window", "quant", "tiny"} {
		path := "../deepseek41/testdata/" + dir + "/model.gguf"
		m, _, st, err := OpenGGUF(path)
		if err != nil {
			t.Fatalf("%s: %v", dir, err)
		}
		defer st.Close()
		set, err := gguf.OpenSet(path)
		if err != nil {
			t.Fatal(err)
		}
		defer set.Close()
		back := map[string]string{}
		for from, to := range m.Renames {
			back[to] = from
		}
		missing, unclaimed := m.Check(st.Names())
		unread := 0 // the tensors the text model does not read
		for _, n := range st.Names() {
			if strings.HasSuffix(n, ".exp_probs_b_vl.bias") {
				unread++
			}
		}
		if len(st.Names()) != len(set.TensorNames()) {
			t.Errorf("%s: %d tensors in the checkpoint, %d in the GGUF", dir, len(st.Names()), len(set.TensorNames()))
		}
		if len(missing) > 0 || len(unclaimed) != unread {
			t.Errorf("%s: missing %v, unclaimed %v", dir, missing, unclaimed)
		}
		read, quantized, rows := 0, 0, 0
		for _, b := range m.Blocks() {
			for _, suffix := range append(append([]string(nil), tensors[b.Kind]...), optional[b.Kind]...) {
				name := b.Path + "." + suffix
				dtype, shape, err := st.Info(name)
				if err != nil {
					continue // an optional tensor the model has not; Check named the others
				}
				from := back[name]
				gt, gshape, raw, err := set.Raw(from)
				if err != nil {
					t.Fatal(err)
				}
				if fmt.Sprint(shape) != fmt.Sprint(gguf.RowMajorShape(gshape)) {
					t.Errorf("%s %s: shape %v, the GGUF's %v the other way round", dir, name, shape, gshape)
				}
				if tt, ok := gguf.TypeOf(dtype); !ok || tt != gt {
					t.Errorf("%s %s: dtype %s is type %v, the GGUF's %s", dir, name, dtype, tt, gguf.TypeName(gt))
				}
				_, _, got, err := st.Get(name)
				if err != nil || !bytes.Equal(got, raw) {
					t.Errorf("%s %s: its bytes are not the GGUF's (%v)", dir, name, err)
				}
				if mapped, err := st.Map(name); err != nil || !bytes.Equal(mapped, raw) {
					t.Errorf("%s %s: its mapped bytes are not the GGUF's (%v)", dir, name, err)
				}
				read++
				if _, _, foreign := safetensors.Foreign(dtype); foreign {
					quantized++
				} else {
					vals, err := safetensors.DecodeFloats(dtype, got)
					want, _, err2 := set.F32(from)
					if err != nil || err2 != nil || len(vals) != len(want) {
						t.Fatalf("%s %s: %v %v", dir, name, err, err2)
					}
					for i := range want {
						if vals[i] != want[i] && !(math.IsNaN(float64(vals[i])) && math.IsNaN(float64(want[i]))) {
							t.Fatalf("%s %s: value %d is %v, the GGUF's %v", dir, name, i, vals[i], want[i])
						}
					}
				}
				// A row by itself: the last one's bytes.
				if len(shape) >= 2 {
					row := make([]byte, len(raw)/shape[0])
					if err := st.ReadStackedRow(name, shape[0]-1, row); err != nil || !bytes.Equal(row, raw[len(raw)-len(row):]) {
						t.Errorf("%s %s: its last row is not the GGUF's (%v)", dir, name, err)
					}
					rows++
				}
			}
		}
		t.Logf("%s: %d tensors read, %d of them quantized, %d by a row", dir, read, quantized, rows)
		if read != len(st.Names())-unread {
			t.Errorf("%s: %d tensors read of %d", dir, read, len(st.Names())-unread)
		}
		if (dir == "quant") != (quantized > 0) {
			t.Errorf("%s: %d quantized tensors", dir, quantized)
		}
	}
}

// A quantized row read through the checkpoint decodes to the values the GGUF
// reader gives for that row.
func TestOpenGGUFQuantizedRowDecodes(t *testing.T) {
	path := "../deepseek41/testdata/quant/model.gguf"
	_, _, st, err := OpenGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	set, _ := gguf.OpenSet(path)
	defer set.Close()
	const name, from, expert = "model.layers.1.mlp.switch_mlp.gate_proj.weight", "blk.1.ffn_gate_exps.weight", 4
	dtype, shape, err := st.Info(name)
	if err != nil {
		t.Fatal(err)
	}
	typ, ok := gguf.TypeOf(dtype)
	if !ok || dtype != "GGUF/IQ2_XXS" {
		t.Fatalf("dtype %s", dtype)
	}
	row := make([]byte, st.Size(name)/int64(shape[0]))
	if err := st.ReadStackedRow(name, expert, row); err != nil {
		t.Fatal(err)
	}
	got, err := gguf.Dequantize(typ, row)
	if err != nil {
		t.Fatal(err)
	}
	all, _, err := set.F32(from)
	if err != nil {
		t.Fatal(err)
	}
	per := len(all) / shape[0]
	for i, v := range got {
		if v != all[expert*per+i] {
			t.Fatalf("value %d of expert %d is %v, the GGUF's %v", i, expert, v, all[expert*per+i])
		}
	}
	if len(got) != per || per != shape[1]*shape[2] {
		t.Errorf("%d values a row, shape %v", len(got), shape)
	}
}
