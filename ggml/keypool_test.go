//go:build ggml

package ggml

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A POOL OF KEYS ALONE HOLDS NO VALUES AND GIVES BACK THE KEYS WRITTEN.
//
// An indexer's raw keys are read as keys only (#482): their pool (dv 0) has
// one buffer, and a row read back after the pool was made from caches, a
// step appended, the pool grew and a row was written again is the keys
// that went in. The keys are sixteenths, exact in the pool's f16.
func TestAPoolOfKeysAloneGivesBackItsKeys(t *testing.T) {
	const D, room = 8, 16
	g := New()
	defer g.Close()
	keys := func(n int, seed float32) []float32 {
		out := make([]float32, n*D)
		for i := range out {
			out[i] = seed + float32(i%37)/16
		}
		return out
	}
	lens := []int{5, 0, 3}
	B := len(lens)
	all := make([][]float32, B)
	ks := make([]engine.Tensor, B)
	for j, n := range lens {
		all[j] = keys(n+1, float32(j))
		if n > 0 {
			ks[j] = g.Cast(g.FromFloats(all[j][:n*D], 1, 1, n, D), engine.F16)
		}
	}
	pool := g.PoolKV(ks, make([]engine.Tensor, B), 1, D, 0, room)
	if n := len(pool.Tensors()); n != 1 {
		t.Fatalf("the pool holds %d buffers, want the keys' alone", n)
	}
	step := make([]float32, 0, B*D)
	for j, n := range lens {
		step = append(step, all[j][n*D:]...)
	}
	pool.Append(g.FromFloats(step, B, 1, 1, D), nil, lens)
	same := func(what string, j int, want []float32) {
		t.Helper()
		k, v := pool.Row(j, len(want)/D)
		if v != nil {
			t.Errorf("%s: row %d has values", what, j)
		}
		got := g.Floats(g.Cast(k, engine.F32))
		if len(got) != len(want) {
			t.Fatalf("%s: row %d is %d values, want %d", what, j, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s: row %d value %d is %v, want %v", what, j, i, got[i], want[i])
			}
		}
	}
	for j := range lens {
		same("after a step", j, all[j])
	}
	pool.(engine.PoolGrower).Grow(4 * room)
	if pool.Room() < 4*room {
		t.Fatalf("the pool has room for %d tokens, want %d", pool.Room(), 4*room)
	}
	for j := range lens {
		same("after growing", j, all[j])
	}
	again := keys(7, 9)
	pool.(engine.PoolRowWriter).SetRow(1, g.Cast(g.FromFloats(again, 1, 1, 7, D), engine.F16), nil)
	same("written again", 1, again)
	same("beside a row written again", 0, all[0])
}
