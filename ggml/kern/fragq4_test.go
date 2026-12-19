package kern

import (
	"math/rand"
	"testing"
)

// Each lane, decoding its word as the kernel does ((u >> 4i) & 0x000f000f,
// the two halves), finds the nibbles the m16n8k16 A fragment puts at its
// registers, for every slab, group and k16 tile; the scale-bias pairs are
// the rows' own.
func TestEveryLaneDecodesItsFragments(t *testing.T) {
	const N, K = 48, 192
	r := rand.New(rand.NewSource(1))
	q := make([][]uint32, N)
	words := make([]uint32, N*K/8)
	for n := range q {
		q[n] = make([]uint32, K)
		for k := range q[n] {
			q[n][k] = uint32(r.Intn(16))
			words[n*(K/8)+k/8] |= q[n][k] << (4 * uint(k%8))
		}
	}
	G := K / FragQ4Group
	sc, bi := make([]uint16, N*G), make([]uint16, N*G)
	for i := range sc {
		sc[i], bi[i] = uint16(r.Intn(1<<16)), uint16(r.Intn(1<<16))
	}
	w, sb, err := RepackFragQ4(words, sc, bi, N, K)
	if err != nil {
		t.Fatal(err)
	}
	for s := 0; s < N/16; s++ {
		for gr := 0; gr < G; gr++ {
			for l := 0; l < 32; l++ {
				g, tt := l/4, l%4
				for j := 0; j < 4; j++ {
					u := w[((s*G+gr)*32+l)*4+j]
					k0 := gr*FragQ4Group + 16*j
					for i, rc := range [4][2]int{{g, 2 * tt}, {g + 8, 2 * tt}, {g, 2*tt + 8}, {g + 8, 2*tt + 8}} {
						lo, hi := u>>(4*uint(i))&0xf, u>>(4*uint(i)+16)&0xf
						n := s*16 + rc[0]
						if lo != q[n][k0+rc[1]] || hi != q[n][k0+rc[1]+1] {
							t.Fatalf("slab %d group %d lane %d tile %d a%d: %d,%d want %d,%d", s, gr, l, j, i, lo, hi, q[n][k0+rc[1]], q[n][k0+rc[1]+1])
						}
					}
				}
			}
			for row := 0; row < 16; row++ {
				o := ((s*G+gr)*16 + row) * 2
				if sb[o] != sc[(s*16+row)*G+gr] || sb[o+1] != bi[(s*16+row)*G+gr] {
					t.Fatalf("slab %d group %d row %d: scale-bias not the row's", s, gr, row)
				}
			}
		}
	}
	if len(w)*8 != N*K {
		t.Fatalf("%d words for %d weights: not 4 bits a weight", len(w), N*K)
	}
}
