//go:build ggml

package ggml

import (
	"math/rand"
	"testing"
)

// A Q4_1 block's codes from its four words by shifts and masks are the
// bytes the repack wrote one code at a time.
func TestQ41CodesAreTheOneCodeAtATimeBytes(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for n := 0; n < 10000; n++ {
		var ws [4]uint32
		for i := range ws {
			ws[i] = r.Uint32()
		}
		var want, got [16]byte
		for wi := 0; wi < 4; wi++ {
			for k := 0; k < 8; k++ {
				j := wi*8 + k
				q := byte((ws[wi] >> uint(k*4)) & 0xF)
				if j < 16 {
					want[j] |= q
				} else {
					want[j-16] |= q << 4
				}
			}
		}
		q41Codes(got[:], ws[0], ws[1], ws[2], ws[3])
		if got != want {
			t.Fatalf("words %08x: %x, want %x", ws, got, want)
		}
	}
}
