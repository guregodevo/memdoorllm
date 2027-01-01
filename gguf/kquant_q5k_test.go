package gguf

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

// dequantQ5KRef is the decode a value at a time, as ggml's
// dequantize_row_q5_K writes it: dequantQ5K gives its bits.
func dequantQ5KRef(p []byte, out []float32) []float32 {
	d := f16(binary.LittleEndian.Uint16(p[0:2]))
	min := f16(binary.LittleEndian.Uint16(p[2:4]))
	scales, qh, qs := p[4:16], p[16:48], p[48:176]
	for g := 0; g < 4; g++ { // 64 values: two groups of 32 sharing 32 bytes of nibbles
		ql := qs[32*g : 32*g+32]
		for half := 0; half < 2; half++ {
			sc, m := scaleMinK4(2*g+half, scales)
			dl, ml := d*float32(sc), min*float32(m)
			bit := uint8(1) << uint(2*g+half)
			for l := 0; l < 32; l++ {
				v := ql[l] & 0xF
				if half == 1 {
					v = ql[l] >> 4
				}
				if qh[l]&bit != 0 {
					v += 16
				}
				out = append(out, float32(dl*float32(v))-ml)
			}
		}
	}
	return out
}

func TestQ5KDecodesToTheSameBits(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	p := make([]byte, 176)
	for n := 0; n < 2000; n++ {
		r.Read(p)
		got, want := dequantQ5K(p, nil), dequantQ5KRef(p, nil)
		for i := range want {
			// A random scale may be a NaN, whose payload is not compared.
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) && !(got[i] != got[i] && want[i] != want[i]) {
				t.Fatalf("block %d value %d: %v, want %v", n, i, got[i], want[i])
			}
		}
	}
}

func BenchmarkQ5K(b *testing.B) {
	p := make([]byte, 176)
	rand.New(rand.NewSource(1)).Read(p)
	out := make([]float32, 0, 256)
	b.Run("new", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			out = dequantQ5K(p, out[:0])
		}
	})
	b.Run("ref", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			out = dequantQ5KRef(p, out[:0])
		}
	})
}
