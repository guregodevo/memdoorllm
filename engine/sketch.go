package engine

import (
	"math"
	"slices"
)

// QuantileSketch counts positive values in logarithmic buckets, each 2% of
// its value wide (DDSketch's): a quantile it gives is within 1% of the true
// one, whatever how many values it counted, in memory that grows with the
// log of the values' range only: bytes from 1 KiB to 1 TiB are 1,040
// buckets. The zero value is empty and ready.
type QuantileSketch struct {
	counts []int64 // counts[i] for bucket lo+i
	lo     int
	zeros  int64 // values ≤ 0
	n      int64
	max    float64
}

// sketchAccuracy is the relative error of a quantile, α: buckets are
// γ = (1+α)/(1-α) apart.
const sketchAccuracy = 0.01

var sketchLogGamma = math.Log((1 + sketchAccuracy) / (1 - sketchAccuracy))

// Add counts v.
func (s *QuantileSketch) Add(v float64) {
	s.n++
	if s.n == 1 || v > s.max {
		s.max = v
	}
	if v <= 0 {
		s.zeros++
		return
	}
	i := int(math.Ceil(math.Log(v) / sketchLogGamma))
	switch {
	case len(s.counts) == 0:
		s.lo, s.counts = i, []int64{0}
	case i < s.lo:
		s.counts = append(make([]int64, s.lo-i), s.counts...)
		s.lo = i
	case i >= s.lo+len(s.counts):
		s.counts = append(s.counts, make([]int64, i-s.lo-len(s.counts)+1)...)
	}
	s.counts[i-s.lo]++
}

// N is how many values s counted.
func (s *QuantileSketch) N() int64 { return s.n }

// Max is the largest value counted, exactly; 0 for none.
func (s *QuantileSketch) Max() float64 { return s.max }

// Quantile is the q-quantile (0 to 1) of the values counted, within 1%;
// 0 for none.
func (s *QuantileSketch) Quantile(q float64) float64 {
	if s.n == 0 {
		return 0
	}
	rank := int64(q * float64(s.n-1))
	if rank < s.zeros {
		return 0
	}
	cum := s.zeros
	for i, c := range s.counts {
		if cum += c; cum > rank {
			// The bucket's middle: within α of every value in it.
			return min(2*math.Exp(float64(s.lo+i)*sketchLogGamma)/(1+math.Exp(sketchLogGamma)), s.max)
		}
	}
	return s.max
}

// Reset empties s, keeping its buckets' memory.
func (s *QuantileSketch) Reset() {
	clear(s.counts)
	s.counts = s.counts[:0]
	s.zeros, s.n, s.max = 0, 0, 0
}

// Clone is a copy of s that shares nothing with it.
func (s *QuantileSketch) Clone() QuantileSketch {
	c := *s
	c.counts = slices.Clone(s.counts)
	return c
}
