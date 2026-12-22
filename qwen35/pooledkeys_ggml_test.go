//go:build ggml

package qwen35

import (
	"runtime"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A BLOCK'S KEY KEPT IN ITS LAST SLOT IS THE KEY MADE FROM ITS CELLS.
//
// Two conversations on the tiny model, under its indexers' budget (16), so
// that the indexers' keys change nothing else: one prompt read in two
// chunks, the second starting inside a block, the other whole, then steps
// together that end a block in each. With Indexer.Pooled each finished
// block's last slot holds its key; without, the raw keys, from which blocks
// makes the keys a step made before. They must agree to the cache's f16,
// and every other slot must be the raw key.
func TestGGMLKeptBlockKeysAreTheBlocksKeys(t *testing.T) {
	// A backend each: a recorded step of one model is not the other's.
	b, kb := ggml.New(), ggml.New()
	defer b.Close()
	defer kb.Close()
	plain, want := loadTiny(t, b, "f32")
	pooled, _ := loadTiny(t, kb, "f32")
	if !pooled.SetPooledKeys(kb, true) {
		t.Skip("the backend cannot keep the blocks' keys")
	}
	b.PinAll()
	kb.PinAll()
	ids := wantInts(t, want, "tokens")
	// The decoders live to the end: their pools, freed when collected,
	// are what the caches' copies out of them read at the next flush.
	var decoders []*BatchDecoder
	defer func() { runtime.KeepAlive(decoders) }()
	run := func(b *ggml.Backend, m *Model) [][]qwen.LayerCache {
		s0, s1 := m.NewSession(), m.NewSession()
		s0.Prefill(b, ids[:6], nil)
		s0.Prefill(b, ids[:9], nil) // offset 6: two cells of block 1 before the chunk
		s1.Prefill(b, ids[3:14], nil)
		caches := [][]qwen.LayerCache{s0.Caches, s1.Caches}
		for _, cs := range caches {
			for _, c := range cs {
				b.Pin(c.Tensors()...)
			}
		}
		d := m.NewBatchDecoder()
		decoders = append(decoders, d)
		offsets := []int{9, 11}
		for n := range 4 { // 9..12 and 11..14: blocks 2 end at 11 in both
			d.Step(b, []int32{ids[20+n], ids[30+n]}, append([]int(nil), offsets...), caches)
			offsets[0]++
			offsets[1]++
		}
		d.Settle()
		for _, cs := range caches {
			for _, c := range cs {
				switch c := c.(type) {
				case *LinearCache:
					c.Carry()
				case *qwen.KVCache:
					c.Own()
				}
			}
		}
		return caches
	}
	pc, kc := run(b, plain), run(kb, pooled)
	like := b.FromFloats([]float32{0}, 1)
	checked := 0
	for i, l := range plain.Blocks {
		if l.indexed == nil {
			continue
		}
		x, at := l.indexed.Idx, plain.hc.idxAt[i]
		r := x.Ratio
		for j := range pc {
			raw, kept := pc[j][at].(*qwen.KVCache).K, kc[j][at].(*qwen.KVCache).K
			T := raw.Shape()[2]
			if kept.Shape()[2] != T {
				t.Fatalf("layer %d, conversation %d: %d keys kept, %d raw", i, j, kept.Shape()[2], T)
			}
			nb := T / r
			wantK := b.Floats(b.Cast(x.blocks(b, raw, nb, like), engine.F32))
			gotK := kb.Floats(kb.Cast(x.pooledBlocks(kb, kept, nb), engine.F32))
			diff, scale := maxDiff(gotK, wantK)
			for n := range nb {
				d, sc := maxDiff(gotK[n*x.Dim:(n+1)*x.Dim], wantK[n*x.Dim:(n+1)*x.Dim])
				if d > 2e-3*sc {
					t.Errorf("layer %d, conversation %d: block %d of %d kept off by %.3g of %.3g", i, j, n, nb, d, sc)
				}
			}
			rw, kw := b.Floats(b.Cast(raw, engine.F32)), kb.Floats(kb.Cast(kept, engine.F32))
			for p := range T {
				if p%r == r-1 && p/r < nb {
					continue
				}
				for d := range x.Dim {
					if rw[p*x.Dim+d] != kw[p*x.Dim+d] {
						t.Fatalf("layer %d, conversation %d: slot %d is not its raw key", i, j, p)
					}
				}
			}
			t.Logf("layer %d, conversation %d: %d keys, %d blocks, kept keys within %.2g of %.2g", i, j, T, nb, diff, scale)
			checked++
		}
	}
	if checked == 0 {
		t.Fatal("no indexed layer")
	}
}
