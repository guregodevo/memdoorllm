package gguf

import "encoding/binary"

// goldenTypes are the types of 256 values a block, with where a block keeps its
// f16 scales: the test blocks are random bytes but for those, which are set to
// finite numbers (random bits there are often an infinity or a NaN).
var goldenTypes = []struct {
	t      TensorType
	scales []int
}{
	{TensorQ2_K, []int{80, 82}}, {TensorQ5_K, []int{0, 2}}, {TensorQ6_K, []int{208}},
	{TensorIQ2_XXS, []int{0}}, {TensorIQ2_XS, []int{0}}, {TensorIQ2_S, []int{0}},
	{TensorIQ3_XXS, []int{0}}, {TensorIQ1_S, []int{0}},
}

const goldenBlocks = 8

// goldenInput is the test blocks of a type: bytes from splitmix64 seeded with
// the type's number, each block's scales set to ±(1+i/8)/64 as f16. It is
// rebuilt here, not stored: testdata/dequant holds ggml's answer alone.
func goldenInput(t TensorType, scales []int) []byte {
	blk, _ := typeBlock(t)
	raw := make([]byte, goldenBlocks*blk.bytes)
	x := uint64(t)
	for i := range raw {
		x += 0x9E3779B97F4A7C15
		z := x
		z = (z ^ z>>30) * 0xBF58476D1CE4E5B9
		z = (z ^ z>>27) * 0x94D049BB133111EB
		raw[i] = byte((z ^ z>>31) >> 24)
	}
	for b := 0; b < goldenBlocks; b++ {
		for k, at := range scales {
			// 1/64 × (8+b)/8 is exact in f16: exponent 0x09 (2^-6), mantissa b<<7.
			h := uint16(0x09<<10 | b<<7)
			if (b+k)%3 == 2 {
				h |= 0x8000
			}
			binary.LittleEndian.PutUint16(raw[b*blk.bytes+at:], h)
		}
	}
	return raw
}

// GoldenBlocks are the blocks the decoders of the 256-value types are tested
// on, by type. It is exported for the one test outside this package that needs
// the same bytes: ggml's, which gives them to ggml's own decoder.
func GoldenBlocks() map[TensorType][]byte {
	out := map[TensorType][]byte{}
	for _, k := range goldenTypes {
		out[k.t] = goldenInput(k.t, k.scales)
	}
	return out
}
