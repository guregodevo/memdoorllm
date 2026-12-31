//go:build ggml

package ggml

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/gguf"
)

// realBlocks are 16 blocks of a real model's weights of a type
// (gguf/testdata/real) and what they decode to.
func realBlocks(t *testing.T, typ gguf.TensorType) (raw []byte, vals []float32) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "gguf", "testdata", "real", gguf.TypeName(typ)+".bin"))
	if err != nil {
		t.Fatal(err)
	}
	vals, err = gguf.Dequantize(typ, raw)
	if err != nil || len(vals) != 16*256 {
		t.Fatalf("%s: %d values, %v", gguf.TypeName(typ), len(vals), err)
	}
	return raw, vals
}

// apart is the largest difference of got from want, and want's largest value.
func apart(got []float32, want []float64) (worst, scale float64) {
	for i, w := range want {
		worst = math.Max(worst, math.Abs(float64(got[i])-w))
		scale = math.Max(scale, math.Abs(w))
	}
	return worst, scale
}

// ggufRows are the batch sizes the matmuls below run at: ggml-cuda picks a
// kernel by the number of rows (MMVQ to 8, MMQ past it, few-row MMQ between
// for the types it takes), so each is a kernel of its own on a GPU.
var ggufRows = []int{1, 4, 12, 32}

// TestGGUFWeightMatmulIsItsDecodedNumbers: a weight of each 256-value type a
// low-bit GGUF build stores, loaded as it is, multiplies as its decoded
// numbers do, to the 8-bit rounding of the input ggml's quantized matmuls
// make: 16 blocks of DeepSeek V4.1 Flash's own weights as [8, 512], at each
// batch size. On a GPU this is the check that each type's kernels read the
// blocks as the decoder does:
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run GGUFWeight -v
func TestGGUFWeightMatmulIsItsDecodedNumbers(t *testing.T) {
	const out, in = 8, 512
	b := New()
	defer b.Close()
	for typ := range gguf.GoldenBlocks() {
		name := gguf.TypeName(typ)
		raw, vals := realBlocks(t, typ)
		w, err := b.GGUFWeight(int(typ), raw, out, in)
		if err != nil {
			t.Fatal(err)
		}
		for _, rows := range ggufRows {
			x := rnd(rows*in, int64(rows))
			want := make([]float64, rows*out)
			for r := 0; r < rows; r++ {
				for o := 0; o < out; o++ {
					for i := 0; i < in; i++ {
						want[r*out+o] += float64(x[r*in+i]) * float64(vals[o*in+i])
					}
				}
			}
			got := b.Floats(b.LinearW(b.FromFloats(x, rows, in), w))
			if len(got) != len(want) {
				t.Fatalf("%s: %d outputs for %d rows", name, len(got), rows)
			}
			worst, scale := apart(got, want)
			t.Logf("%-8s %2d rows: %.3g apart, outputs up to %.3g (%.2f%%)", name, rows, worst, scale, 100*worst/scale)
			if worst > 0.02*scale || scale == 0 {
				t.Errorf("%s at %d rows: %.4g from its decoded numbers' product, outputs up to %.4g", name, rows, worst, scale)
			}
		}
	}
}

// TestGGUFExpertStackMatmulIsItsDecodedNumbers: the same for a stack of
// experts [4, 4, 256] and MUL_MAT_ID, each token's two experts picked by its
// ids, at each number of tokens.
func TestGGUFExpertStackMatmulIsItsDecodedNumbers(t *testing.T) {
	const E, out, in, K = 4, 4, 256, 2
	b := New()
	defer b.Close()
	for typ := range gguf.GoldenBlocks() {
		name := gguf.TypeName(typ)
		raw, vals := realBlocks(t, typ)
		w, err := b.GGUFWeight(int(typ), raw, E, out, in)
		if err != nil {
			t.Fatal(err)
		}
		for _, tokens := range ggufRows {
			x := rnd(tokens*in, int64(100+tokens))
			ids := make([]int32, tokens*K)
			want := make([]float64, tokens*K*out)
			for n := 0; n < tokens; n++ {
				for k := 0; k < K; k++ {
					e := (n*3 + k*2 + 1) % E
					ids[n*K+k] = int32(e)
					for o := 0; o < out; o++ {
						for i := 0; i < in; i++ {
							want[(n*K+k)*out+o] += float64(x[n*in+i]) * float64(vals[(e*out+o)*in+i])
						}
					}
				}
			}
			got := b.Floats(b.GatherWeightMatmul(b.FromFloats(x, 1, tokens, 1, 1, in), w, b.FromInt32(ids, 1, tokens, K)))
			if len(got) != len(want) {
				t.Fatalf("%s: %d outputs for %d tokens", name, len(got), tokens)
			}
			worst, scale := apart(got, want)
			t.Logf("%-8s %2d tokens: %.3g apart, outputs up to %.3g (%.2f%%)", name, tokens, worst, scale, 100*worst/scale)
			if worst > 0.02*scale || scale == 0 {
				t.Errorf("%s at %d tokens: %.4g from its decoded numbers' product, outputs up to %.4g", name, tokens, worst, scale)
			}
		}
	}
}

// TestGGUFWeightRefusesWhatGGMLAbortsOn: a type ggml does not have, a row
// that is not whole blocks and bytes of another size are errors, not a
// process ended inside ggml.
func TestGGUFWeightRefusesWhatGGMLAbortsOn(t *testing.T) {
	b := New()
	defer b.Close()
	raw, _ := realBlocks(t, gguf.TensorIQ2_S)
	for _, c := range []struct {
		typ   int
		raw   []byte
		shape []int
		want  string
	}{
		{9999, raw, []int{8, 512}, "no type"},
		{-1, raw, []int{8, 512}, "no type"},
		{int(gguf.TensorIQ2_S), raw, []int{32, 128}, "not whole blocks"},
		{int(gguf.TensorIQ2_S), raw[:len(raw)-1], []int{8, 512}, "bytes, not"},
		{int(gguf.TensorIQ2_S), raw, []int{4, 512}, "bytes, not"},
		{int(gguf.TensorIQ2_S), raw, []int{4096}, "dimensions"},
	} {
		if _, err := b.GGUFWeight(c.typ, c.raw, c.shape...); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("GGUFWeight(%d, %d bytes, %v) error = %v, want %q", c.typ, len(c.raw), c.shape, err, c.want)
		}
	}
}
