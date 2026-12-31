//go:build ggml

package ggml

import (
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A STORE MADE LONGER OR SHORTER HOLDS THE SAME TOKENS.
//
// Three conversations written in turns, so that their blocks lie between one
// another's; the store grows, the first is dropped, and it shrinks to just
// the blocks held, the others' moved. Their tokens are the same bits
// throughout, and a store that cannot hold them stays as it is.
func TestAResizedStoreHoldsTheSameTokens(t *testing.T) {
	resizedStore(t, func(func() bool) {})
}

// A STORE MADE SHORTER ON A FULL DEVICE HOLDS THE SAME TOKENS.
//
// The same, each time it is made shorter with no room for a buffer beside
// the old one, or for the copy between them: the blocks go by way of the
// host. It panicked (#552).
func TestAStoreShrinksOnAFullDevice(t *testing.T) {
	defer func() { failPools, failAllocs = 0, 0 }()
	t.Run("no room for a buffer", func(t *testing.T) {
		resizedStore(t, func(shrink func() bool) {
			failPools = 2 // the keys' and the values'
			if !shrink() {
				t.Error("not made shorter")
			}
			if failPools != 0 {
				t.Error("the device was not full")
			}
		})
	})
	t.Run("no room for the copy", func(t *testing.T) {
		resizedStore(t, func(shrink func() bool) {
			failAllocs = 1 + reclaimRounds // the first layout and its tries
			if !shrink() {
				t.Error("not made shorter")
			}
			if failAllocs != 0 {
				t.Errorf("%d layouts were left to fail", failAllocs)
			}
		})
	})
}

func resizedStore(t *testing.T, full func(shrink func() bool)) {
	const c, D, hk = engine.CellBlock, 8, 2
	b := New()
	defer b.Close()
	tb := engine.NewCellTable(12 * c)
	s := b.CellStore(tb, hk, D, D)
	ids := make([]int, 3)
	for j := range ids {
		ids[j], _ = tb.Add(0)
	}
	n := 3*c + 17
	at := 0
	for _, to := range []int{c, 2*c + 5, n} {
		for j, id := range ids {
			k, v := make([]float32, hk*(to-at)*D), make([]float32, hk*(to-at)*D)
			for i := range k {
				k[i], v[i] = float32((i*7+j*31+at)%997), float32((i*5+j*17+at)%991)
			}
			s.Write(id, at, b.FromFloats(k, 1, hk, to-at, D), b.FromFloats(v, 1, hk, to-at, D))
		}
		at = to
	}
	read := func(id int) [2][]float32 {
		k, v := s.Tokens(id, 0, n)
		return [2][]float32{b.Floats(b.Cast(k, engine.F32)), b.Floats(b.Cast(v, engine.F32))}
	}
	want := [][2][]float32{read(ids[0]), read(ids[1]), read(ids[2])}
	same := func(when string, js ...int) {
		t.Helper()
		for _, j := range js {
			if got := read(ids[j]); !slices.Equal(got[0], want[j][0]) || !slices.Equal(got[1], want[j][1]) {
				t.Errorf("%s: conversation %d changed", when, j)
			}
		}
	}
	resize := func(blocks int) bool {
		return tb.Resize(blocks*c, func(from []int32) { s.Resize(blocks*c, from) })
	}
	if !resize(20) || tb.Free() != 8 {
		t.Fatalf("grown to 20 blocks: %d free", tb.Free())
	}
	same("grown", 0, 1, 2)
	tb.Drop(ids[0])
	if resize(7) || tb.Cells() != 20*c {
		t.Fatal("made shorter than what it holds")
	}
	full(func() bool { return resize(8) })
	if !resize(8) || tb.Free() != 0 {
		t.Fatalf("shrunk to 8 blocks: %d free", tb.Free())
	}
	same("shrunk", 1, 2)
	if !resize(9) || tb.Free() != 1 {
		t.Fatalf("grown again: %d free", tb.Free())
	}
	same("grown again", 1, 2)
}
