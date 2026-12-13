//go:build ggml

package ggml

import (
	"math"
	"testing"
)

// A WINDOW SHIFTED IN PLACE IS THE SHIFTED WINDOW, ITS CONVOLUTION THE BITS
// OF SSM_CONV'S (scripts/ggml-patches/conv-update.py's window mode,
// MEMDOORLLM_GGML_CONV_WINDOW).
//
// 6 rows' windows [6, 512, 4], the new input of the first 4: ShiftConvTaps
// gives, for each of the 4, ConvTaps of ShiftIn's window by ssm_conv
// (MEMDOORLLM_GGML_CONV_SSM) bit for bit, and leaves the window shifted as
// ShiftIn's; the 2 rows after them keep their windows. Skipped where ggml
// has no window mode (the CPU among them).
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run WindowShifted -v
func TestAWindowShiftedInPlaceIsTheShiftedWindowItsConvolutionSSMConvsBits(t *testing.T) {
	b := New()
	defer b.Close()
	if !b.convUpdatePatched() || !b.convWindows {
		t.Skip("no conv-update window mode in this ggml")
	}
	t.Setenv("MEMDOORLLM_GGML_CONV_SSM", "1")
	const B, rows, C, K = 6, 4, 512, 4
	taps := b.FromFloats(rnd(C*K, 71), 1, C, K)
	b.Pin(taps)
	b.Floats(taps)
	start := rnd(B*C*K, 72)
	xs := rnd(rows*C, 73)

	old := b.FromFloats(start, B, C, K)
	shifted := b.ShiftIn(old, b.FromFloats(xs, 1, rows, C))
	want, wantWin := b.Floats(b.ConvTaps(shifted, taps)), b.Floats(shifted)

	t.Setenv("MEMDOORLLM_GGML_CONV_WINDOW", "1")
	win := b.FromFloats(start, B, C, K)
	out := b.ShiftConvTaps(win, b.FromFloats(xs, 1, rows, C), taps)
	if out == nil {
		t.Fatal("ShiftConvTaps refused the window")
	}
	got, after := b.Floats(out), b.Floats(win)
	if len(got) != rows*C {
		t.Fatalf("%d values, want %d", len(got), rows*C)
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("row %d channel %d: %v in place, %v by ShiftIn and ConvTaps", i/C, i%C, got[i], want[i])
		}
	}
	for i := 0; i < rows*C*K; i++ {
		if after[i] != wantWin[i] {
			t.Fatalf("row %d channel %d tap %d: %v in place, %v by ShiftIn", i/(C*K), i/K%C, i%K, after[i], wantWin[i])
		}
	}
	for i := rows * C * K; i < B*C*K; i++ {
		if after[i] != start[i] {
			t.Fatalf("row %d, past the inputs, changed at channel %d tap %d", i/(C*K), i/K%C, i%K)
		}
	}
}

// A RESIDUAL ADDED INSIDE THE SHIFTED CONVOLUTION IS THE ADD AFTER IT, BIT
// FOR BIT (scripts/ggml-patches/conv-update.py's src4,
// MEMDOORLLM_GGML_CONV_PLUS): ShiftConvTapsPlus of 4 rows' windows gives
// plus + ShiftConvTaps' result, and shifts the windows as ShiftConvTaps.
// Skipped where ggml has no residual in its window mode (the CPU among them).
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run ResidualAddedInside -v
func TestAResidualAddedInsideTheShiftedConvolutionIsTheAddAfterIt(t *testing.T) {
	b := New()
	defer b.Close()
	if !b.convUpdatePatched() || !b.convPlus {
		t.Skip("no conv-update residual in this ggml")
	}
	t.Setenv("MEMDOORLLM_GGML_CONV_WINDOW", "1")
	const B, rows, C, K = 6, 4, 512, 4
	taps := b.FromFloats(rnd(C*K, 71), 1, C, K)
	b.Pin(taps)
	b.Floats(taps)
	start, xs, ps := rnd(B*C*K, 72), rnd(rows*C, 73), rnd(rows*C, 74)

	win := b.FromFloats(start, B, C, K)
	plus := b.FromFloats(ps, 1, rows, C)
	want := b.Floats(b.Add(plus, b.ShiftConvTaps(win, b.FromFloats(xs, 1, rows, C), taps)))
	wantWin := b.Floats(win)

	win = b.FromFloats(start, B, C, K)
	out := b.ShiftConvTapsPlus(win, b.FromFloats(xs, 1, rows, C), taps, plus)
	if out == nil {
		t.Fatal("ShiftConvTapsPlus refused the window")
	}
	got, after := b.Floats(out), b.Floats(win)
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("row %d channel %d: %v inside, %v by an Add after", i/C, i%C, got[i], want[i])
		}
	}
	for i := range after {
		if after[i] != wantWin[i] {
			t.Fatalf("window value %d: %v, %v without the residual", i, after[i], wantWin[i])
		}
	}
}
