//go:build ggml

package ggml

import (
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A DECODE TOKEN'S CONV UPDATE IS THE JOINED CONV'S BITS, AND SHIFTS THE
// STORED INPUTS (scripts/ggml-patches/conv-update.py, MEMDOORLLM_GGML_CONV_UPDATE).
//
// A pool of 6 slots of 3 stored inputs over 512 channels; 4 rows whose new
// inputs lie at an offset in wider rows, as the fused projection holds them.
// For each row the update's output and its activation are compared, bit for
// bit, with ggml's conv over [the slot's inputs ++ the new input], and the
// slot afterwards with the last 3 inputs of that join; a slot no row names
// stays as it was. Once with the rows in slots 0..3, once with the slots a
// permutation names. Skipped where ggml has no patch (the CPU among them).
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run ConvUpdate -v
func TestADecodeTokensConvUpdateIsTheJoinedConvsBitsAndShiftsTheStoredInputs(t *testing.T) {
	b := New()
	defer b.Close()
	if !b.convUpdatePatched() {
		t.Skip("no conv-update patch in this ggml")
	}
	defer SetConvUpdate(SetConvUpdate(true))
	const N, K, C, B, wide, off = 6, 4, 512, 4, 700, 96
	w := b.FromFloats(rnd(C*K, 61), C, K, 1)
	for _, slots := range [][]int32{nil, {3, 0, 5, 1}} {
		start := rnd(N*(K-1)*C, 62)
		pool := b.FromFloats(start, N, K-1, C)
		x := b.FromFloats(rnd(B*wide, 63), 1, B, wide)
		var st engine.Tensor
		if slots != nil {
			st = b.FromInt32(slots, B)
		}
		c := b.ConvUpdate(pool, x, off, C, w, st)
		if c == nil {
			t.Fatal("ConvUpdate refused the pool")
		}
		got, gotSiLU := b.Floats(c), b.Floats(b.SiLU(c))
		after := b.Floats(pool)

		xs := b.Floats(x)
		used := map[int]bool{}
		for r := 0; r < B; r++ {
			slot := r
			if slots != nil {
				slot = int(slots[r])
			}
			used[slot] = true
			row := make([]float32, 0, K*C)
			row = append(row, start[slot*(K-1)*C:(slot+1)*(K-1)*C]...)
			row = append(row, xs[r*wide+off:r*wide+off+C]...)
			in := b.FromFloats(row, 1, K, C)
			conv := b.Conv1dDepthwise(in, w)
			want, wantSiLU := b.Floats(conv), b.Floats(b.SiLU(conv))
			for i := 0; i < C; i++ {
				if math.Float32bits(got[r*C+i]) != math.Float32bits(want[i]) {
					t.Fatalf("slots %v, row %d, channel %d: %v updated, %v joined", slots, r, i, got[r*C+i], want[i])
				}
				if math.Float32bits(gotSiLU[r*C+i]) != math.Float32bits(wantSiLU[i]) {
					t.Fatalf("slots %v, row %d, channel %d after SiLU: %v updated, %v joined", slots, r, i, gotSiLU[r*C+i], wantSiLU[i])
				}
			}
			for j := 0; j < (K-1)*C; j++ {
				if after[slot*(K-1)*C+j] != row[C+j] {
					t.Fatalf("slots %v, row %d: slot %d input %d is %v, want %v", slots, r, slot, j, after[slot*(K-1)*C+j], row[C+j])
				}
			}
		}
		for slot := 0; slot < N; slot++ {
			if used[slot] {
				continue
			}
			for j := 0; j < (K-1)*C; j++ {
				if after[slot*(K-1)*C+j] != start[slot*(K-1)*C+j] {
					t.Fatalf("slots %v: slot %d, which no row names, changed at %d", slots, slot, j)
				}
			}
		}
		t.Logf("slots %v: %d rows, the joined conv's bits; the slots shifted, the others as they were", slots, B)
	}
}

// A ROW THE CONV UPDATE SKIPS HAS NO OUTPUT AND KEEPS ITS STORED INPUTS.
//
// The pool and rows of the test above; row 1 is skipped, once by a slot of
// -1 among permuted slots, once by a 0 in an f32 mask of the rows on (the
// rows in slots 0..3). The skipped row's output is 0 and no slot changed
// for it; the other rows are the joined conv's bits and their slots shift.
// Skipped where ggml's patch does not skip rows.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run ConvUpdate -v
func TestARowTheConvUpdateSkipsHasNoOutputAndKeepsItsStoredInputs(t *testing.T) {
	b := New()
	defer b.Close()
	if !b.ConvUpdateSkips() {
		t.Skip("no conv-update patch that skips rows in this ggml")
	}
	defer SetConvUpdate(SetConvUpdate(true))
	const N, K, C, B, wide, off, skipped = 6, 4, 512, 4, 700, 96, 1
	w := b.FromFloats(rnd(C*K, 61), C, K, 1)
	for _, byMask := range []bool{false, true} {
		start := rnd(N*(K-1)*C, 62)
		pool := b.FromFloats(start, N, K-1, C)
		x := b.FromFloats(rnd(B*wide, 63), 1, B, wide)
		slotOf := []int{3, -1, 5, 1}
		var rows engine.Tensor
		if byMask {
			slotOf = []int{0, -1, 2, 3}
			rows = b.FromFloats([]float32{1, 0, 1, 1}, B, 1, 1, 1)
		} else {
			rows = b.FromInt32([]int32{3, -1, 5, 1}, B)
		}
		c := b.ConvUpdate(pool, x, off, C, w, rows)
		if c == nil {
			t.Fatal("ConvUpdate refused the rows")
		}
		got := b.Floats(c)
		after := b.Floats(pool)
		xs := b.Floats(x)
		want := append([]float32{}, start...)
		for r := 0; r < B; r++ {
			if r == skipped {
				for i := 0; i < C; i++ {
					if got[r*C+i] != 0 {
						t.Fatalf("mask %v: skipped row %d, channel %d: output %v, want 0", byMask, r, i, got[r*C+i])
					}
				}
				continue
			}
			slot := slotOf[r]
			row := append([]float32{}, start[slot*(K-1)*C:(slot+1)*(K-1)*C]...)
			row = append(row, xs[r*wide+off:r*wide+off+C]...)
			conv := b.Floats(b.Conv1dDepthwise(b.FromFloats(row, 1, K, C), w))
			for i := 0; i < C; i++ {
				if math.Float32bits(got[r*C+i]) != math.Float32bits(conv[i]) {
					t.Fatalf("mask %v: row %d, channel %d: %v updated, %v joined", byMask, r, i, got[r*C+i], conv[i])
				}
			}
			copy(want[slot*(K-1)*C:], row[C:])
		}
		for j := range want {
			if after[j] != want[j] {
				t.Fatalf("mask %v: stored input %d (slot %d) is %v, want %v", byMask, j, j/((K-1)*C), after[j], want[j])
			}
		}
		t.Logf("mask %v: row %d skipped: output 0, no slot changed for it; 3 rows the joined conv's bits, their slots shifted", byMask, skipped)
	}
}
