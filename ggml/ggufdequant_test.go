//go:build ggml

package ggml

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/gguf"
)

// TestGGUFDequantIsGGMLs: the gguf package's decoders of the 256-value types
// (Q2_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ1_S: what a low-bit
// GGUF build stores its weights as) give ggml's numbers, bit for bit, and
// gguf/testdata/dequant/<type>.f32 is what ggml gives for the same blocks, so
// the gguf package's own test (no ggml there) holds to ggml too.
// GGUF_GOLDEN_WRITE=1 writes those files, after a ggml update.
func TestGGUFDequantIsGGMLs(t *testing.T) {
	dir := filepath.Join("..", "gguf", "testdata", "dequant")
	for typ, raw := range gguf.GoldenBlocks() {
		name := gguf.TypeName(typ)
		got, err := gguf.Dequantize(typ, raw)
		if err != nil {
			t.Fatal(err)
		}
		want := dequantType(int(typ), raw, len(got))
		stored := make([]byte, 4*len(want))
		bad := 0
		for i, w := range want {
			binary.LittleEndian.PutUint32(stored[4*i:], math.Float32bits(w))
			if math.Float32bits(got[i]) != math.Float32bits(w) {
				if bad++; bad <= 3 {
					t.Errorf("%s value %d: gguf decodes %g, ggml %g", name, i, got[i], w)
				}
			}
		}
		if bad > 0 {
			t.Errorf("%s: %d of %d values differ", name, bad, len(want))
		}
		path := filepath.Join(dir, name+".f32")
		if os.Getenv("GGUF_GOLDEN_WRITE") == "1" {
			if err := os.WriteFile(path, stored, 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		if on, err := os.ReadFile(path); err != nil {
			t.Errorf("%s: %v", name, err)
		} else if string(on) != string(stored) {
			t.Errorf("%s: %s is not what ggml gives for these blocks; GGUF_GOLDEN_WRITE=1 writes it", name, path)
		}
	}
}

// TestGGUFDequantOfRealWeightsIsGGMLs: the same on blocks of a real model's
// weights (gguf/testdata/real: 16 blocks a type of DeepSeek V4.1 Flash's
// UD-IQ2_XXS build), which hold the indices and scales a quantizer writes,
// not every bit pattern.
func TestGGUFDequantOfRealWeightsIsGGMLs(t *testing.T) {
	for typ := range gguf.GoldenBlocks() {
		name := gguf.TypeName(typ)
		raw, err := os.ReadFile(filepath.Join("..", "gguf", "testdata", "real", name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		got, err := gguf.Dequantize(typ, raw)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 16*256 {
			t.Fatalf("%s: %d values", name, len(got))
		}
		bad := 0
		for i, w := range dequantType(int(typ), raw, len(got)) {
			if math.Float32bits(got[i]) != math.Float32bits(w) {
				if bad++; bad <= 3 {
					t.Errorf("%s value %d: gguf decodes %g, ggml %g", name, i, got[i], w)
				}
			}
		}
		if bad > 0 {
			t.Errorf("%s: %d of %d values differ", name, bad, len(got))
		}
	}
}
