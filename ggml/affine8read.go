//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
)

// An 8-bit weight is kept as 8.5 bits (affine8) unless the input it first
// multiplies says otherwise, as a 4-bit weight is kept as Q8_0 past an
// input's magnitude (packed): no model is named. affine8's kernel rounds
// the input to 8 bits a block of 32, and the group sums its offset columns
// multiply to 8 bits a block of 32 groups; an f16 copy rounds neither, at
// twice the bytes. The weight is kept as f16 where, on that input, affine8's
// product is more than affine8Bound off the exact one: an outlier among
// the inputs makes the rounding of the others in its block coarse.
// gpt-oss-20b's attention read q 2.9% off MLX's as affine8, v 3.7%, k 1.0%
// (f16 0.14%, 0.07%, 0.05%, finding 374); with random inputs its weights
// give 0.69% and Qwen3-0.6B's 0.58% (finding 415).
const (
	affine8Bound = 0.02
	// affine8Rows is how many of the input's rows are read.
	affine8Rows = 4
)

// affine8Tally counts the 8-bit weights decided each way, and the largest
// error of affine8 among those made f16, with the input alone's for it.
type affine8Tally struct {
	mu          sync.Mutex
	kept, f16   int
	worst, base float64
}

// Affine8Summary says how the 8-bit weights decided so far are held, or ""
// for none.
func (b *Backend) Affine8Summary() string {
	t := &b.aff8
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.kept+t.f16 == 0 {
		return ""
	}
	s := fmt.Sprintf("%d 8-bit weights at 8.5 bits, %d as f16", t.kept, t.f16)
	if t.f16 > 0 {
		s += fmt.Sprintf(" (affine8 up to %.2f%% off the exact product on their first input, past %g%%; the 8-bit input alone %.2f%% of it)", 100*t.worst, 100*affine8Bound, 100*t.base)
	}
	return s
}

// affine8Reads is whether 8-bit weight tw is kept as affine8 for input x,
// with words, sc, bi its codes, scales and biases as the device holds them.
func (b *Backend) affine8Reads(x *tensor, words []int32, sc, bi []float32, rows, in, gs int) bool {
	xs := b.Floats(x)
	m := len(xs) / in
	n := min(affine8Rows, m)
	var picked [][]float32
	for k := 0; k < n; k++ {
		i := 0
		if n > 1 {
			i = k * (m - 1) / (n - 1) // the first row, the last, and between
		}
		picked = append(picked, xs[i*in:(i+1)*in])
	}
	eIn, eAff := affine8Errors(words, sc, bi, rows, in, gs, picked)
	keep := eAff <= affine8Bound
	t := &b.aff8
	t.mu.Lock()
	if keep {
		t.kept++
	} else {
		t.f16++
		if eAff > t.worst {
			t.worst, t.base = eAff, eIn
		}
	}
	t.mu.Unlock()
	if trace || check {
		fmt.Fprintf(os.Stderr, "ggml: 8-bit weight [%d %d] as affine8: %v (its product %.3f%% off, the 8-bit input alone %.3f%%)\n", rows, in, keep, 100*eAff, 100*eIn)
	}
	return keep
}

// q8Round is v rounded as ggml's Q8_0 rounds it, blocks of 32: an f16 scale
// of the block's largest over 127 and the nearest of 255 steps.
func q8Round(v []float64) []float64 {
	out := make([]float64, len(v))
	for o := 0; o < len(v); o += 32 {
		var most float64
		for _, a := range v[o:min(o+32, len(v))] {
			most = math.Max(most, math.Abs(a))
		}
		d := most / 127
		if d == 0 {
			continue
		}
		d16 := float64(f16tof32(f32tof16(float32(d))))
		for i := o; i < min(o+32, len(v)); i++ {
			out[i] = math.Round(v[i]/d) * d16
		}
	}
	return out
}

// affine8Errors is the relative error, a mean over the input rows xs, of an
// 8-bit weight's product as affine8 computes it, and of the product with
// the input alone rounded to 8 bits (the offsets exact), against the exact
// product of the weight's values code*scale + bias. The weight is rows x
// in, 4 codes a word, groups of gs.
func affine8Errors(words []int32, sc, bi []float32, rows, in, gs int, xs [][]float32) (eIn, eAff float64) {
	G := in / gs
	P := in / 4
	extra := affine8Cols(G)
	for _, x := range xs {
		xf := make([]float64, in)
		for i, v := range x {
			xf[i] = float64(v)
		}
		xq := q8Round(xf)
		sums, exact := make([]float64, G), make([]float64, G)
		for g := 0; g < G; g++ {
			var s float32 // the device adds in f32
			for _, v := range x[g*gs : (g+1)*gs] {
				s += v
				exact[g] += float64(v)
			}
			sums[g] = float64(s)
		}
		u := make([]float64, extra)
		for j, f := 0, 1.0; j < affine8Digits; j, f = j+1, f/128 {
			for g := 0; g < G; g++ {
				u[j*G+g] = sums[g] * f
			}
		}
		uq := q8Round(u)
		workers := runtime.NumCPU()
		var mu sync.Mutex
		var dIn, dAff, yy float64
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				offs := make([]float64, G)
				var sIn, sAff, sy float64
				for r := w; r < rows; r += workers {
					var y, code float64
					most := 0.0
					for g := 0; g < G; g++ {
						s16 := float64(f16tof32(f32tof16(sc[r*G+g])))
						offs[g] = float64(bi[r*G+g]) + 128*s16
						most = math.Max(most, math.Abs(offs[g]))
						var gy, gc float64
						for i := g * gs; i < (g+1)*gs; i++ {
							c := float64((uint32(words[r*P+i/4]) >> uint((i%4)*8)) & 0xff)
							gy += c * xf[i]
							gc += (c - 128) * xq[i]
						}
						y += float64(sc[r*G+g])*gy + float64(bi[r*G+g])*exact[g]
						code += s16 * gc
					}
					yIn := code
					for g := 0; g < G; g++ {
						yIn += offs[g] * sums[g]
					}
					yAff := code
					if most > 0 {
						d := float64(f16tof32(offsetScale(most)))
						for g := 0; g < G; g++ {
							for j, c := range offsetDigits(offs[g] / d) {
								yAff += uq[j*G+g] * float64(c) * d
							}
						}
					}
					sIn += (yIn - y) * (yIn - y)
					sAff += (yAff - y) * (yAff - y)
					sy += y * y
				}
				mu.Lock()
				dIn, dAff, yy = dIn+sIn, dAff+sAff, yy+sy
				mu.Unlock()
			}(w)
		}
		wg.Wait()
		if yy > 0 {
			eIn += math.Sqrt(dIn / yy)
			eAff += math.Sqrt(dAff / yy)
		}
	}
	if n := float64(len(xs)); n > 0 {
		eIn, eAff = eIn/n, eAff/n
	}
	return eIn, eAff
}
