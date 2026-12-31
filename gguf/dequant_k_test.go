package gguf

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// TestKBlocksAreGGMLsNumbers holds each decoder of a 256-value type to ggml's
// own dequantize_row_*, bit for bit, on 8 blocks of random bytes: every index
// of the codebooks and every packing of the bits is a possible input.
// testdata/dequant/<type>.f32 is what ggml gave (ggml/ggufdequant_test.go
// proves it and writes it); this test needs no ggml.
func TestKBlocksAreGGMLsNumbers(t *testing.T) {
	for _, k := range goldenTypes {
		name := TypeName(k.t)
		want, err := os.ReadFile(filepath.Join("testdata", "dequant", name+".f32"))
		if err != nil {
			t.Fatalf("%s: %v (written by go test -tags ggml ./ggml -run GGUFDequant with GGUF_GOLDEN_WRITE=1)", name, err)
		}
		got, err := Dequantize(k.t, goldenInput(k.t, k.scales))
		if err != nil {
			t.Fatal(err)
		}
		if len(want) != 4*len(got) || len(got) != goldenBlocks*kValues {
			t.Fatalf("%s: %d values decoded, %d bytes stored", name, len(got), len(want))
		}
		zeros, bad := 0, 0
		for i, v := range got {
			w := math.Float32frombits(binary.LittleEndian.Uint32(want[4*i:]))
			if math.Float32bits(v) != math.Float32bits(w) {
				if bad++; bad <= 3 {
					t.Errorf("%s value %d (block %d): %g, ggml gives %g", name, i, i/kValues, v, w)
				}
			}
			if v == 0 {
				zeros++
			}
		}
		if bad > 0 {
			t.Errorf("%s: %d of %d values differ from ggml's", name, bad, len(got))
		}
		if zeros > len(got)/2 {
			t.Errorf("%s: %d of %d values are zero: the blocks test nothing", name, zeros, len(got))
		}
	}
}

// TestGoldenBlocksAreAFunctionOfTheType: the blocks are rebuilt, not stored,
// so they must come out the same each time, with the scales written.
func TestGoldenBlocksAreAFunctionOfTheType(t *testing.T) {
	a, b := GoldenBlocks()[TensorQ5_K], GoldenBlocks()[TensorQ5_K]
	if string(a) != string(b) || len(a) != goldenBlocks*176 {
		t.Fatalf("the test blocks are not a function of the type: %d bytes", len(a))
	}
	if d := f16(binary.LittleEndian.Uint16(a[176*3:])); d != 11.0/8/64 {
		t.Errorf("block 3's scale reads %g, want %g", d, 11.0/8/64)
	}
}

// TestRealBlocksDecodeToWeights: blocks of a real model's weights
// (testdata/real) decode to finite numbers the size of weights, most of them
// not zero. ggml/ggufdequant_test.go holds the same blocks to ggml's decoder.
func TestRealBlocksDecodeToWeights(t *testing.T) {
	for _, k := range goldenTypes {
		name := TypeName(k.t)
		raw, err := os.ReadFile(filepath.Join("testdata", "real", name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		vals, err := Dequantize(k.t, raw)
		if err != nil || len(vals) != 16*kValues {
			t.Fatalf("%s: %d values, %v", name, len(vals), err)
		}
		var sum2 float64
		zeros := 0
		for _, v := range vals {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%s: a value is %g", name, v)
			}
			sum2 += float64(v) * float64(v)
			if v == 0 {
				zeros++
			}
		}
		rms := math.Sqrt(sum2 / float64(len(vals)))
		t.Logf("%s: rms %.4f, %d zeros of %d", name, rms, zeros, len(vals))
		if rms < 1e-4 || rms > 1 || zeros > len(vals)/2 {
			t.Errorf("%s: rms %g with %d zeros of %d is not a block of weights", name, rms, zeros, len(vals))
		}
	}
}
