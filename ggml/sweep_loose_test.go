//go:build ggml

package ggml

import "testing"

// A SWEEP WITH NOTHING MADE OR UNPINNED SINCE THE LAST WALKS NO TENSOR, AND
// THE NEXT ONE STILL FREES WHAT WAS UNPINNED.
//
// A result pinned through a sweep stays; with nothing made since, the
// backend has nothing loose and the next sweep leaves it as it is. Unpinned,
// it is loose again and the sweep after frees it; a result made and never
// pinned is freed by the first sweep after it.
func TestASweepWithNothingLooseWalksNoTensorAndTheNextFreesWhatWasUnpinned(t *testing.T) {
	g := New()
	defer g.Close()
	x := g.FromFloats(rnd(64, 5), 64)
	g.Pin(x)
	kept, temp := g.SiLU(x), g.SiLU(x)
	g.Pin(kept)
	g.Sweep()
	if as(kept).freed || !as(temp).freed {
		t.Fatalf("after a sweep: the pinned result freed %v, the temporary freed %v", as(kept).freed, as(temp).freed)
	}
	if g.loose.Load() {
		t.Fatal("a sweep left the backend with something loose")
	}
	g.Sweep()
	if as(kept).freed || g.loose.Load() {
		t.Fatal("a sweep with nothing loose freed the pinned result, or found something loose")
	}
	want := g.Floats(kept)
	if g.Sweep(); as(kept).freed {
		t.Fatal("a sweep after a read freed the pinned result")
	}
	if got := g.Floats(kept); got[7] != want[7] {
		t.Fatalf("the pinned result reads %v, was %v", got[7], want[7])
	}
	g.Unpin(kept)
	if !g.loose.Load() {
		t.Fatal("an unpinned result is not loose")
	}
	if g.Sweep(); !as(kept).freed {
		t.Fatal("the sweep after an unpin left the result")
	}
}
