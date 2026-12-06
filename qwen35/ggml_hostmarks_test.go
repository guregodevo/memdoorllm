//go:build ggml

package qwen35

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/qwen"
)

// MEMDOORLLM_HOST_MARKS=1: A MARK KEPT IN HOST MEMORY GIVES THE NEXT TURN'S LOGITS,
// on ggml.
//
// A conversation's first turn is generated, then a second prompt that
// parts from it after the first prompt is prefilled: it returns to the mark
// at the end of the first prompt but its last token. Once with the marks on
// the device, once in host memory: the same marks and the same logits, and
// with the flag no mark of a recurrent layer is left on the device. A third
// run zeroes one layer's mark in host memory and the logits change: the
// second prompt was read from the mark, not prefilled again.
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run HostMemory -v
func TestAMarkKeptInHostMemoryGivesTheNextTurnsLogits(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	defer func(old bool) { hostMarks = old }(hostMarks)
	first := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13}
	second := append(append([]int32{}, first...), 9707, 11, 1879)
	turn := func(host, zero bool) (logits []float32, marks string, onHost, onDevice int) {
		hostMarks = host
		s := m.NewSession()
		s.Generate(b, first, 4, qwen.SampleParams{})
		for _, c := range s.Caches {
			if lc, ok := c.(*LinearCache); ok {
				for at, mk := range lc.marks {
					if mk.hstate != nil {
						onHost++
					}
					if mk.state != nil {
						onDevice++
					}
					if zero && mk.hstate != nil {
						st := b.FromHost(mk.hstate)
						mk.hstate = b.ToHost(b.FromFloats(make([]float32, mk.hstate.Size()/4), st.Shape()...))
						lc.marks[at], zero = mk, false
					}
				}
			}
		}
		return s.Prefill(b, second, nil), fmt.Sprint(s.Marks()), onHost, onDevice
	}
	want, wantMarks, _, devMarks := turn(false, false)
	got, gotMarks, onHost, onDevice := turn(true, false)
	zeroed, _, _, _ := turn(true, true)
	if devMarks == 0 {
		t.Fatal("the first turn left no mark on the device without the flag: nothing to move")
	}
	if onHost != devMarks || onDevice != 0 {
		t.Fatalf("with MEMDOORLLM_HOST_MARKS=1: %d marks in host memory, %d on the device; want %d and 0", onHost, onDevice, devMarks)
	}
	if gotMarks != wantMarks {
		t.Fatalf("marks %s, want %s", gotMarks, wantMarks)
	}
	worst := 0.0
	for i := range want {
		worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
	}
	if worst != 0 || len(got) != len(want) {
		t.Fatalf("the second prompt's logits differ by up to %g", worst)
	}
	moved := 0.0
	for i := range want {
		moved = math.Max(moved, math.Abs(float64(zeroed[i]-want[i])))
	}
	if moved == 0 {
		t.Fatal("a zeroed mark in host memory left the logits as they were: the second prompt did not read the mark")
	}
	t.Logf("%d recurrent-layer marks in host memory; marks %s; the second prompt's logits equal; one zeroed mark moves them by up to %.3g", onHost, gotMarks, moved)
}

// MEMDOORLLM_HOST_MARKS_LATER=1: MARKS MOVED TO HOST MEMORY BETWEEN THE STEPS
// AFTER A PROMPT GIVE THE NEXT TURN'S LOGITS, on ggml.
//
// The scenario above with the marks left on the device at the prompt's
// end. Read at once, the second prompt returns to the mark on the device;
// read after qwen.MarksToHost has moved them, a few a call, no recurrent
// layer's mark is left on the device and it returns to the mark in host
// memory. Both give the logits of the marks kept on the device.
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml ./qwen35 -run HostMemory -v
func TestMarksMovedToHostMemoryLaterGiveTheNextTurnsLogits(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	defer func(old bool) { hostMarks = old }(hostMarks)
	defer SetHostMarksLater(SetHostMarksLater(false))
	first := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13}
	second := append(append([]int32{}, first...), 9707, 11, 1879)
	turn := func(host, later, move bool) (logits []float32, onHost, onDevice, waiting, calls int) {
		hostMarks = host
		SetHostMarksLater(later)
		s := m.NewSession()
		s.Generate(b, first, 4, qwen.SampleParams{})
		for _, c := range s.Caches {
			if lc, ok := c.(*LinearCache); ok {
				waiting += lc.MarksLater()
			}
		}
		if move {
			for qwen.MarksToHost(b, []*qwen.Session{s}, false) > 0 {
				calls++
			}
		}
		for _, c := range s.Caches {
			if lc, ok := c.(*LinearCache); ok {
				for _, mk := range lc.marks {
					if mk.hstate != nil {
						onHost++
					}
					if mk.state != nil {
						onDevice++
					}
				}
			}
		}
		return s.Prefill(b, second, nil), onHost, onDevice, waiting, calls
	}
	want, _, devMarks, _, _ := turn(false, false, false)
	atOnce, _, stillOnDevice, waiting, _ := turn(true, true, false)
	moved, onHost, onDevice, _, calls := turn(true, true, true)
	if devMarks == 0 || waiting != devMarks || stillOnDevice != devMarks {
		t.Fatalf("%d marks on the device without the flags; with them %d wait and %d are on the device: want all", devMarks, waiting, stillOnDevice)
	}
	if onHost != devMarks || onDevice != 0 || calls < 2 {
		t.Fatalf("moved: %d marks in host memory, %d on the device, in %d calls; want %d, 0, and more than one call", onHost, onDevice, calls, devMarks)
	}
	for name, got := range map[string][]float32{"read at once": atOnce, "read once moved": moved} {
		worst := 0.0
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
		}
		if worst != 0 || len(got) != len(want) {
			t.Fatalf("%s: the second prompt's logits differ by up to %g", name, worst)
		}
	}
	t.Logf("%d marks moved to host memory in %d calls: the second prompt's logits equal read at once (the marks on the device) and once moved", devMarks, calls)
}
