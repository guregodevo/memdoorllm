package qwen

import (
	"math"
	"strings"
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// An fp8 checkpoint's weights with block scales (DeepSeek V3's layout: an
// F8_E4M3 .weight beside a .weight_scale_inv of one f32 a block) decode to
// e4m3(byte) × the block's scale, in bf16.
func TestFP8BlockScalesDecodeToTheirValues(t *testing.T) {
	const E, out, in, block = 2, 8, 16, 4
	q := make([]byte, E*out*in)
	scales := make([]float32, E*(out/block)*(in/block))
	for i := range scales {
		scales[i] = float32(0.01 + 0.003*float64(i))
	}
	for e := 0; e < E; e++ {
		for o := 0; o < out; o++ {
			for i := 0; i < in; i++ {
				q[(e*out+o)*in+i] = byte(0x38 + (e*out+o+i)%8) // 1.0 .. 1.875
			}
		}
	}
	f32 := func(v []float32) []byte {
		out := make([]byte, 4*len(v))
		for i, f := range v {
			b := math.Float32bits(f)
			out[4*i], out[4*i+1], out[4*i+2], out[4*i+3] = byte(b), byte(b>>8), byte(b>>16), byte(b>>24)
		}
		return out
	}
	dir := t.TempDir()
	name := "layers.0.mlp.experts.gate_proj"
	if err := safetensors.Write(filepath.Join(dir, "model.safetensors"), map[string]safetensors.Entry{
		name + ".weight":            {Dtype: "F8_E4M3", Shape: []int{E, out, in}, Raw: q},
		name + ".weight_scale_inv":  {Dtype: "F32", Shape: []int{E, out / block, in / block}, Raw: f32(scales)},
	}, nil); err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	if !HasFP8(st, name) {
		t.Fatal("HasFP8 says the fp8 stack is not fp8")
	}
	b := cpu.New()
	got, err := LoadFP8(b, st, name+".weight", block)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Shape()) != 3 || got.Shape()[0] != E {
		t.Fatalf("shape %v", got.Shape())
	}
	vals := b.Floats(got)
	for e := 0; e < E; e++ {
		for o := 0; o < out; o++ {
			for i := 0; i < in; i++ {
				want := safetensors.E4M3(q[(e*out+o)*in+i]) * scales[(e*(out/block)+(o/block))*(in/block)+i/block]
				// bf16 holds ~8 bits of mantissa: half a step at most.
				if tol := float32(math.Abs(float64(want))) / 128; math.Abs(float64(vals[(e*out+o)*in+i]-want)) > float64(tol) {
					t.Fatalf("[%d,%d,%d] = %v, want %v", e, o, i, vals[(e*out+o)*in+i], want)
				}
			}
		}
	}
	// The block size may not match the scales' grid.
	if _, err := LoadFP8(b, st, name+".weight", 8); err == nil {
		t.Error("a block of 8 read a grid of 4")
	}
	// The description names the block (safetensors.File.SetFP8Block): with it
	// set, a reader of any part of the weight (whole, some rows, a reshaping)
	// gets the same bf16 values, and without it the weight is not read as fp8.
	if _, err := LoadTensor(b, st, name+".weight"); err == nil || !strings.Contains(err.Error(), "weight_block_size") {
		t.Fatalf("no block size set, the fp8 weight: %v", err)
	}
	st.SetFP8Block(block)
	whole, err := LoadTensor(b, st, name+".weight")
	if err != nil {
		t.Fatal(err)
	}
	rows, err := LoadTensorRows(b, st, name+".weight", []int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if w := b.Floats(whole); len(b.Floats(rows)) != 2*out*in {
		t.Errorf("two rows of %d×%d: %d values", out, in, len(b.Floats(rows)))
	} else {
		for i, v := range b.Floats(rows) {
			if v != w[i] {
				t.Fatalf("row %d: %v, the whole %v", i, v, w[i])
			}
		}
	}
}
