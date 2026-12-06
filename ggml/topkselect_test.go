//go:build ggml

package ggml

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"math/rand"
	"slices"
	"sort"
	"testing"
	"time"
)

// topKRef is the indices of row's k largest values, ties to the lowest
// indices, sorted by index.
func topKRef(row []float32, k int) []int32 {
	ord := make([]int32, len(row))
	for i := range ord {
		ord[i] = int32(i)
	}
	sort.SliceStable(ord, func(a, b int) bool { return row[ord[a]] > row[ord[b]] })
	out := slices.Clone(ord[:k])
	slices.Sort(out)
	return out
}

// logitRows is rows of a vocabulary's logits: normal values, or values
// rounded to 1/8 so that many equal the k-th largest.
func logitRows(rows, cols int, ties bool, seed int64) []float32 {
	r := rand.New(rand.NewSource(seed))
	x := make([]float32, rows*cols)
	for i := range x {
		v := r.NormFloat64() * 3
		if ties {
			v = math.Round(v*8) / 8
		}
		x[i] = float32(v)
	}
	return x
}

// A ROW'S K LARGEST BY RADIX SELECT ARE THE K LARGEST, TIES TO THE LOWEST
// INDICES (scripts/ggml-patches/topk-select.py).
//
// 20 rows of 248,320 logits, the 27B's vocabulary. Without ties, ggml's
// TOP_K and the radix select are each the reference's set. With many values
// equal to the k-th largest, the radix select takes the lowest indices, as
// memdoorllm's sampling breaks ties by the lower id; ggml's TOP_K does not
// promise which (the CPU's takes others), so its differences are counted,
// not held. Where ggml has no patch (the CPU) the tied rows are not checked.
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run RadixSelect -v
func TestARowsKLargestByRadixSelectAreTheKLargestTiesToTheLowestIndices(t *testing.T) {
	b := New()
	defer b.Close()
	const rows, cols = 20, 248320
	for _, ties := range []bool{false, true} {
		x := logitRows(rows, cols, ties, 81)
		xt := b.FromFloats(x, rows, cols)
		for _, k := range []int{84, 128} {
			differ := map[bool]int{}
			for _, sel := range []bool{false, true} {
				got := b.Ints(b.topK(xt, k, sel))
				for r := 0; r < rows; r++ {
					want := topKRef(x[r*cols:(r+1)*cols], k)
					row := slices.Clone(got[r*k : (r+1)*k])
					slices.Sort(row)
					differ[sel] += diffCount(row, want)
				}
			}
			switch {
			case !ties && (differ[false] > 0 || differ[true] > 0):
				t.Errorf("k %d without ties: %d indices sorted and %d selected differ from the reference", k, differ[false], differ[true])
			case ties && !b.cpu && differ[true] > 0:
				t.Errorf("k %d with ties: %d selected indices differ from the reference", k, differ[true])
			}
			t.Logf("ties %v, k %d: indices differing from the reference over %d rows: sorted %d, selected %d", ties, k, rows, differ[false], differ[true])
		}
	}
}

func diffCount(a, b []int32) int {
	n := 0
	for i := range a {
		if a[i] != b[i] {
			n++
		}
	}
	return n
}

// THE TIME OF TOP_K OVER 20 ROWS OF THE 27B'S VOCABULARY, sorted and selected.
// Ten nodes a run on the same rows, the indices of the last read back.
//
//	MEMDOORLLM_TOPK_TIME=1 MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run TopKTime -v
func TestTheTopKTimeOverTheVocabulary(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_TOPK_TIME") != "1" {
		t.Skip("set MEMDOORLLM_TOPK_TIME=1 to run")
	}
	b := New()
	defer b.Close()
	const rows, cols, k, runs = 20, 248320, 84, 10
	xt := b.FromFloats(logitRows(rows, cols, false, 82), rows, cols)
	b.Floats(xt)
	for _, sel := range []bool{false, true, false, true} {
		t0 := time.Now()
		var held []any
		var last []int32
		for i := 0; i < runs; i++ {
			y := b.topK(xt, k, sel)
			held = append(held, y)
			if i == runs-1 {
				last = b.Ints(y)
			}
		}
		_ = held
		t.Logf("%s: %.3f ms a TOP_K of %d rows (%d in one flush, %d indices read)", map[bool]string{false: "sorted", true: "selected"}[sel],
			float64(time.Since(t0).Microseconds())/1000/runs, rows, runs, len(last))
	}
}
