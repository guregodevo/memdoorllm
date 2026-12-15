//go:build ggml

package ggml

import (
	"bytes"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A STEP'S KEYS AND VALUES WRITTEN AS ONE KERNEL ARE THE FOUR KERNELS'
// (scripts/ggml-patches/kv-write.py): B rows' keys clipped to an L2 norm
// and values RMS-normed, cut from one tensor as Inkling 2's attention cuts
// them, written into a store of cells at cells in no order. The stores
// written with MEMDOORLLM_GGML_KV_WRITE=1 are byte for byte those written
// by the clip, the norm and the two set_rows. The threshold leaves some
// rows under it and clips the others.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run WrittenAsOneKernel -v
func TestAStepsKeysAndValuesWrittenAsOneKernelAreTheFourKernels(t *testing.T) {
	const B, G, D, cells, threshold, eps = 12, 8, 64, 40, 4.5, 1e-6
	g := New()
	defer g.Close()
	if !g.kvWritePatched() {
		t.Skip("the library has no kv-write patch")
	}
	ch := G * D
	kv := g.FromFloats(rnd(B*2*ch, 91), 1, B, 2*ch)
	g.Eval(kv)
	at := make([]int32, B)
	for j := range at {
		at[j] = int32((j*7 + 3) % cells)
	}
	cellsAt := g.FromInt32(at, B)
	write := func(on string) []byte {
		t.Setenv("MEMDOORLLM_GGML_KV_WRITE", on)
		kc, vc := g.RelCells(G, D, cells)
		keys, values := g.SliceView(kv, 2, 0, ch), g.SliceView(kv, 2, ch, 2*ch)
		if keys == nil {
			keys, values = g.Slice(kv, 2, 0, ch), g.Slice(kv, 2, ch, 2*ch)
		}
		k := g.L2Clip(g.Reshape(keys, 1, B, G, D), threshold)
		v := g.RMS(g.Reshape(values, 1, B, G, D), eps)
		g.RelCellsWrite(kc, vc, k, v, cellsAt)
		return append(g.Bytes(g.Cast(kc, engine.F16)), g.Bytes(g.Cast(vc, engine.F16))...)
	}
	want := write("0")
	before := kvWrites.Load()
	got := write("1")
	if kvWrites.Load() == before {
		t.Fatal("the step was not written by the one kernel")
	}
	if len(want) == 0 || !bytes.Equal(want, got) {
		diff := 0
		for i := range want {
			if i < len(got) && want[i] != got[i] {
				diff++
			}
		}
		t.Fatalf("the stores written by one kernel part from the four kernels' in %d of %d bytes", diff, len(want))
	}
	t.Logf("%d bytes the same", len(want))
}
