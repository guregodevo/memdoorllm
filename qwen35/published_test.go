package qwen35

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// asPublished writes the tiny model src in the layout Qwen publishes Qwen4
// in, as some quantized checkpoints keep it (blocks.published): under
// language_model., the inject weights beside the down projection, the
// n-gram tables end to end in eight shards, the norms less one, what the
// hash is computed from stored, and the head's codes packed in 6 bits. It
// also has a draft layer's tensor and a vision tower's, which are not read.
func asPublished(t *testing.T, src string) string {
	t.Helper()
	st, err := safetensors.OpenModel(src)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	const root, low, shards, multiple = "language_model.", 64, 8, 512
	out := map[string]safetensors.Entry{}
	tables := map[string][]safetensors.Entry{}
	table := "model.layers.1.ple.ple_embedding.ngram_embedding."
	quant := map[string]any{"group_size": 64, "bits": 4, "mode": "affine"}
	for _, n := range st.Names() {
		dt, shape, raw, err := st.Get(n)
		if err != nil {
			t.Fatal(err)
		}
		e := safetensors.Entry{Dtype: dt, Shape: shape, Raw: raw}
		norm := strings.HasSuffix(n, "norm.weight") || strings.Contains(n, ".ple.norm_")
		switch {
		case strings.HasPrefix(n, table):
			var i int
			var suffix string
			if _, err := fmt.Sscanf(strings.Replace(n[len(table):], ".", " ", 1), "%d %s", &i, &suffix); err != nil {
				t.Fatal(err)
			}
			for len(tables[suffix]) <= i {
				tables[suffix] = append(tables[suffix], safetensors.Entry{})
			}
			tables[suffix][i] = e
			continue
		case strings.Contains(n, ".input_mix_weight_down.") && !strings.Contains(n, "mixer"):
			cut := low * len(raw) / shape[0]
			out[root+strings.Replace(n, "input_mix_weight_down", "block_inject_weight", 1)] = safetensors.Entry{Dtype: dt, Shape: []int{shape[0] - low, shape[1]}, Raw: raw[cut:]}
			e.Shape, e.Raw = []int{low, shape[1]}, raw[:cut]
		case norm && !strings.HasSuffix(n, "linear_attn.norm.weight"):
			v, err := safetensors.DecodeFloats(dt, raw)
			if err != nil {
				t.Fatal(err)
			}
			for i := range v {
				v[i]--
			}
			if e.Raw, err = safetensors.EncodeFloats(dt, v); err != nil {
				t.Fatal(err)
			}
		case n == "lm_head.weight":
			e.Shape = []int{shape[0], shape[1] * 6 / 4}
			e.Raw = make([]byte, len(raw)*6/4)
			row, wide := len(raw)/shape[0], len(e.Raw)/shape[0]
			for r := 0; r < shape[0]; r++ {
				for i := 0; i < 2*row; i++ {
					code := raw[r*row+i/2] >> (4 * (i % 2)) & 15
					for k := 0; k < 4; k++ {
						e.Raw[r*wide+(6*i+k)/8] |= code >> k & 1 << ((6*i + k) % 8)
					}
				}
			}
			quant[root+"lm_head"] = map[string]any{"group_size": 64, "bits": 6, "mode": "affine"}
		}
		out[root+n] = e
	}
	var sizes []int64
	for suffix, ts := range tables {
		var all []byte
		row, rows := len(ts[0].Raw)/ts[0].Shape[0], 0
		sizes = sizes[:0]
		for _, e := range ts {
			all, rows, sizes = append(all, e.Raw...), rows+e.Shape[0], append(sizes, int64(e.Shape[0]))
		}
		rows = (rows + multiple - 1) / multiple * multiple
		all = append(all, make([]byte, rows*row-len(all))...)
		for i := 0; i < shards; i++ {
			n := fmt.Sprintf("%s%sshards.%d", root, table, i)
			per := rows / shards
			out[n+"."+suffix] = safetensors.Entry{Dtype: ts[0].Dtype, Shape: []int{per, ts[0].Shape[1]}, Raw: all[i*per*row : (i+1)*per*row]}
			quant[n] = map[string]any{"group_size": 64, "bits": 4, "mode": "affine"}
		}
	}
	ints := func(v []int64) safetensors.Entry {
		raw := make([]byte, 8*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint64(raw[8*i:], uint64(x))
		}
		return safetensors.Entry{Dtype: "I64", Shape: []int{len(v)}, Raw: raw}
	}
	at := root + "model.layers.1.ple.ple_embedding."
	one, _ := safetensors.EncodeFloats("BF16", []float32{1})
	out[at+"ngram_heads_vocab_sizes"], out[at+"ngram_heads_offsets"] = ints(sizes), ints(make([]int64, len(sizes)))
	out[at+"layer_multipliers"] = ints(ngramMultipliers(128, 3, 1234))
	out[at+"ngram_embedding.weight_scale"] = safetensors.Entry{Dtype: "BF16", Shape: []int{1}, Raw: one}
	out["mtp.layers.0.input_norm.weight"] = safetensors.Entry{Dtype: "BF16", Shape: []int{1}, Raw: one}
	out["vision_tower.norm.weight"] = safetensors.Entry{Dtype: "BF16", Shape: []int{1}, Raw: one}

	dir := t.TempDir()
	if err := safetensors.Write(filepath.Join(dir, "model.safetensors"), out, nil); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	cfg["quantization"], cfg["quantization_config"] = quant, quant
	cfg["text_config"].(map[string]any)["make_ngram_vocab_size_divisible_by"] = multiple
	if raw, err = json.Marshal(cfg); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// openAsRead is dir's checkpoint with its tensors as the model reads them.
func openAsRead(t *testing.T, dir string) (*safetensors.File, qwen.Config, blocks.Model) {
	t.Helper()
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	cfg, err := qwen.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	d, err := blocks.InferDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if cfg, err = qwen.WidenBits(st, cfg, HostTables(d)); err != nil {
		t.Fatal(err)
	}
	if cfg, err = readAs(st, cfg, d); err != nil {
		t.Fatal(err)
	}
	return st, cfg, d
}

// QWEN4 IN THE LAYOUT IT IS PUBLISHED IN IS THE SAME MODEL. The tiny model
// and itself in that layout give the same description, but for how the
// tensors are read, and every tensor of the one is the other's: the same
// bytes, a norm within its rounding, the head's codes in 8 bits.
func TestQwen4AsPublishedIsTheSameModel(t *testing.T) {
	src := filepath.Join("testdata", "qwen4", "tiny-f32")
	want, _, dw := openAsRead(t, src)
	got, cfg, dg := openAsRead(t, asPublished(t, src))
	if dg.Prefix != "language_model." || len(dg.Joins) == 0 || len(dg.PlusOne) == 0 {
		t.Fatalf("prefix %q, %d joined, %d norms less one", dg.Prefix, len(dg.Joins), len(dg.PlusOne))
	}
	for name, bits := range map[string]int{"lm_head": 8, "model.layers.1.ple.ple_embedding.ngram_embedding.3": 4} {
		if _, got := cfg.QuantFor("language_model." + name); got != bits {
			t.Errorf("%s is read at %d bits, want %d", name, got, bits)
		}
	}
	for _, n := range want.Names() {
		dt, shape, raw, err := want.Get(n)
		if err != nil {
			t.Fatal(err)
		}
		gdt, gshape, graw, err := got.Get("language_model." + n)
		if err != nil {
			t.Errorf("%s: %v", n, err)
			continue
		}
		if n == "lm_head.weight" {
			for i := range graw {
				if c := raw[i/2] >> (4 * (i % 2)) & 15; graw[i] != c {
					t.Fatalf("%s: value %d is %d, want %d", n, i, graw[i], c)
				}
			}
			shape = []int{shape[0], 2 * shape[1]}
		} else if string(graw) != string(raw) {
			v, _ := safetensors.DecodeFloats(dt, raw)
			g, _ := safetensors.DecodeFloats(gdt, graw)
			if d, s := maxDiff(g, v); !strings.Contains(n, "norm") || len(v) != len(g) || d > 1e-6*s {
				t.Errorf("%s: not the same values", n)
			}
		}
		if gdt != dt || fmt.Sprint(gshape) != fmt.Sprint(shape) {
			t.Errorf("%s: %s %v, want %s %v", n, gdt, gshape, dt, shape)
		}
	}
	dg.Prefix, dg.Joins, dg.PlusOne = dw.Prefix, nil, nil
	jw, _ := json.Marshal(dw)
	jg, _ := json.Marshal(dg)
	if string(jw) != string(jg) {
		t.Errorf("described as\n%s\nwant\n%s", jg, jw)
	}
}

// A TABLE CUT OTHERWISE THAN COMPUTED IS REFUSED: rows of another table
// would be read, and the replies would only be worse.
func TestStoredHashIsChecked(t *testing.T) {
	dir := asPublished(t, filepath.Join("testdata", "qwen4", "tiny-f32"))
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	p := &PLE{st: st, mults: ngramMultipliers(128, 3, 1234), sizes: []int64{1009, 1013, 1019, 1021}}
	at := "language_model.model.layers.1.ple.ple_embedding."
	if err := p.checkStored(at); err != nil {
		t.Errorf("the model's own: %v", err)
	}
	p.sizes[2]++
	if p.checkStored(at) == nil {
		t.Error("another table's rows pass")
	}
}
