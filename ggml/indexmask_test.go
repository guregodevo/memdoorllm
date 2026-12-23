//go:build ggml

package ggml

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// indexMaskRef is the host's mask (qwen35's Select): each query's k highest
// blocks wholly in its past, ties to the lower index, and its own
// unfinished block up to itself.
func indexMaskRef(s []float32, L, nb, offset, T, r, k int) []float32 {
	m := make([]float32, L*T)
	for i := range m {
		m[i] = float32(math.Inf(-1))
	}
	for l := 0; l < L; l++ {
		p := offset + l
		done := (p + 1) / r
		ord := make([]int, done)
		for i := range ord {
			ord[i] = i
		}
		row := s[l*nb : (l+1)*nb]
		sort.SliceStable(ord, func(a, b int) bool { return row[ord[a]] > row[ord[b]] })
		for _, n := range ord[:min(k, done)] {
			for t := n * r; t < (n+1)*r; t++ {
				m[l*T+t] = 0
			}
		}
		for t := done * r; t <= p; t++ {
			m[l*T+t] = 0
		}
	}
	return m
}

// THE MASK MADE ON THE DEVICE IS THE HOST'S: rows of block scores with many
// zeros (a ReLU's) and many equal values, queries before and past the
// budget, one query (a step) and many (a prompt's chunk), a T not a
// multiple of r.
func TestTheIndexMaskIsTheHostsPick(t *testing.T) {
	g := New()
	defer g.Close()
	rng := rand.New(rand.NewSource(7))
	for _, c := range []struct{ L, offset, T, r, k int }{
		{1, 4095, 4096, 64, 32},
		{1, 2100, 2101, 64, 32},
		{1, 300, 301, 16, 4},
		{7, 290, 297, 16, 4},
		{16, 4080, 4096, 64, 32},
		{3, 40, 43, 16, 8}, // fewer blocks than k
	} {
		nb := c.T / c.r
		s := make([]float32, c.L*nb)
		for i := range s {
			switch rng.Intn(3) {
			case 0: // a ReLU's zero
			case 1:
				s[i] = float32(rng.Intn(4)) / 4 // many equal
			default:
				s[i] = rng.Float32()
			}
		}
		k := min(c.k, nb)
		pos := make([]int, c.L)
		for l := range pos {
			pos[l] = c.offset + l
		}
		got := g.Floats(g.IndexMask(g.FromFloats(s, c.L, nb), pos, c.T, c.r, k))
		want := indexMaskRef(s, c.L, nb, c.offset, c.T, c.r, k)
		bad := 0
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				if bad < 5 {
					t.Errorf("%+v: query %d token %d: %v, want %v", c, i/c.T, i%c.T, got[i], want[i])
				}
				bad++
			}
		}
		if bad > 0 {
			t.Errorf("%+v: %d of %d values differ", c, bad, len(want))
		}
	}
}

// THE PICKED MASK IS THE HOST'S PICK: a decode step's rows, each at its own
// position, with scores of no ties, picked by PickBlocks and masked by the
// pool's attention (pickedMask, ggml_top_k_mask over the pool's own mask),
// give the host's mask: each row's k highest blocks wholly in its past and
// its own unfinished block up to itself. With ties the order is not set.
func TestThePickedMaskIsTheHostsPick(t *testing.T) {
	g := New()
	defer g.Close()
	rng := rand.New(rand.NewSource(11))
	for _, c := range []struct {
		L, r, k int
		pos     []int
	}{
		{256, 4, 8, []int{70, 101, 255}},
		{4096, 4, 512, []int{4000, 2100}},
		{256, 4, 8, []int{10, 33}}, // fewer blocks done than k
	} {
		B, nb := len(c.pos), c.L/c.r
		s := make([]float32, B*nb)
		for i := range s {
			s[i] = rng.Float32() + 0.001*float32(i%nb) // no two equal in a row
		}
		k := min(c.k, nb)
		picks, scores := g.PickBlocks(g.FromFloats(s, B, nb), c.pos, c.r, k)
		lens := make([]int, B)
		for j, p := range c.pos {
			lens[j] = p + 1
		}
		lm := as(g.FromFloats(poolMaskAt(lens, c.L, 0), B, 1, 1, c.L))
		got := g.Floats(g.pickedMask(lm, lens, c.L, &pickArgs{as(picks), as(scores), c.r}))
		bad := 0
		for j, p := range c.pos {
			want := indexMaskRef(s[j*nb:(j+1)*nb], 1, nb, p, c.L, c.r, k)
			for i := range want {
				if math.IsInf(float64(got[j*c.L+i]), -1) != math.IsInf(float64(want[i]), -1) {
					if bad < 5 {
						t.Errorf("L %d, row %d at %d: token %d: %v, want %v", c.L, j, p, i, got[j*c.L+i], want[i])
					}
					bad++
				}
			}
		}
		if bad > 0 {
			t.Errorf("L %d, rows at %v: %d values differ", c.L, c.pos, bad)
		}
	}
}

// STRIDED SCORES ARE THE SCORES OF THE ROWS: q against every r-th key of a
// pool's rows, read where they lie, is q times those keys taken out.
func TestStridedScoresAreTheScoresOfTheRows(t *testing.T) {
	g := New()
	defer g.Close()
	rng := rand.New(rand.NewSource(13))
	const B, H, D, L, r = 3, 4, 128, 200, 4
	ks := make([]engine.Tensor, B)
	host := make([][]float32, B)
	for j := range ks {
		host[j] = make([]float32, L*D)
		for i := range host[j] {
			host[j][i] = rng.Float32()*2 - 1
		}
		ks[j] = g.Cast(g.FromFloats(host[j], 1, 1, L, D), engine.F16)
	}
	pool := g.PoolKV(ks, nil, 1, D, 0, L)
	qv := make([]float32, B*H*D)
	for i := range qv {
		qv[i] = rng.Float32()*2 - 1
	}
	n := L / r
	got := g.Floats(g.StridedScores(g.FromFloats(qv, B, H, D), pool.Tensors()[0], r, r-1, n))
	for j := range B {
		kh := g.Floats(ks[j]) // the f16 keys as the pool holds them
		for h := range H {
			for m := range n {
				want, mag := 0.0, 0.0
				for d := range D {
					x := float64(qv[(j*H+h)*D+d]) * float64(kh[(m*r+r-1)*D+d])
					want += x
					mag += math.Abs(x)
				}
				// A GPU's matmul rounds q to 10 bits (f16, or cuBLAS's TF32
				// as the f32 copies of the keys were), the CPU's not.
				if v := float64(got[(j*H+h)*n+m]); math.Abs(v-want) > mag/1024+1e-5 {
					t.Fatalf("row %d head %d block %d: %v, want %v", j, h, m, v, want)
				}
			}
		}
	}
}

// A PROMPT'S PICKED MASK IS THE HOST'S PICK: a chunk of consecutive queries,
// before and past the budget, their scores of no ties, picked by
// PickBlocks and masked by PickedMask, is the host's mask (indexMaskRef),
// own unfinished blocks and a T not a multiple of r included.
func TestAPromptsPickedMaskIsTheHostsPick(t *testing.T) {
	g := New()
	defer g.Close()
	rng := rand.New(rand.NewSource(17))
	for _, c := range []struct{ L, offset, T, r, k int }{
		{7, 290, 297, 16, 4},
		{16, 4080, 4096, 4, 512},
		{64, 1000, 1064, 4, 128},
		{3, 40, 43, 16, 8}, // fewer blocks than k
		{33, 0, 33, 4, 2},  // the first chunk
	} {
		nb := c.T / c.r
		s := make([]float32, c.L*nb)
		for i := range s {
			s[i] = rng.Float32() + 0.001*float32(i%nb)
		}
		k := min(c.k, nb)
		pos := make([]int, c.L)
		for l := range pos {
			pos[l] = c.offset + l
		}
		picks, sv := g.PickBlocks(g.FromFloats(s, c.L, nb), pos, c.r, k)
		got := g.Floats(g.PickedMask(picks, sv, pos, c.T, c.r))
		want := indexMaskRef(s, c.L, nb, c.offset, c.T, c.r, k)
		bad := 0
		for i := range want {
			if math.IsInf(float64(got[i]), -1) != math.IsInf(float64(want[i]), -1) {
				if bad < 5 {
					t.Errorf("%+v: query %d token %d: %v, want %v", c, i/c.T, i%c.T, got[i], want[i])
				}
				bad++
			}
		}
		if bad > 0 {
			t.Errorf("%+v: %d of %d values differ", c, bad, len(want))
		}
	}
}
