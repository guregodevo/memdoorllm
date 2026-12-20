package qwen

import (
	"math"
	"math/rand"
	"testing"
)

// MeanNLLFrom's terms are computed on every core and added in order: the
// same sum, bit for bit, as one core adding them one after another.
func TestTheMeanNLLOnEveryCoreIsTheOneCoresSum(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	const v, n = 5000, 37
	logits := make([]float32, v*n)
	for i := range logits {
		logits[i] = float32(r.NormFloat64() * 4)
	}
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(r.Intn(v))
	}
	for _, from := range []int{0, 1, 5, n - 1} {
		var sum float64
		k := 0
		for t := max(from, 1) - 1; t+1 < n; t++ {
			row := logits[t*v : (t+1)*v]
			mx := float64(row[0])
			for _, x := range row {
				mx = max(mx, float64(x))
			}
			var s float64
			for _, x := range row {
				s += math.Exp(float64(x) - mx)
			}
			sum += mx + math.Log(s) - float64(row[ids[t+1]])
			k++
		}
		want := sum / float64(k)
		if got := MeanNLLFrom(logits, ids, from); math.Float64bits(got) != math.Float64bits(want) {
			t.Errorf("from %d: %v, one core %v", from, got, want)
		}
	}
}
