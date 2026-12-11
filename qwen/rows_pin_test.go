package qwen

import (
	"math/rand"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// pinCount is a CPU backend that counts what StepRows asks of the sweeper.
type pinCount struct {
	engine.Backend
	pins, unpins, sweeps int
}

func (p *pinCount) PinAll()                   {}
func (p *pinCount) Pin(ts ...engine.Tensor)   { p.pins += len(ts) }
func (p *pinCount) Unpin(ts ...engine.Tensor) { p.unpins += len(ts) }
func (p *pinCount) Sweep()                    { p.sweeps++ }

// candStepper answers every candidate step as a recorded step run again:
// 4 candidates a row, no cache changed. refuse: it has no recorded step,
// and StepOn computes the rows, each cache's tensor replaced.
type candStepper struct {
	keeps, refuse bool
	cand, full    int
}

func (c *candStepper) KeepsCaches() bool { return c.keeps }

func (c *candStepper) StepOn(b engine.Backend, toks []int32, _ []int, caches [][]LayerCache, _ []bool) []float32 {
	c.full++
	for _, cs := range caches {
		sc := cs[0].(*stateCache)
		sc.t, sc.n = b.FromFloats([]float32{float32(sc.n + 1)}, 1), sc.n+1
	}
	return make([]float32, 8*len(toks))
}

func (c *candStepper) StepRowsCandidates(_ engine.Backend, toks []int32, _ []int, _ [][]LayerCache, _ []bool, k int) (ids []int32, vals []float32, n, rows int, ok bool) {
	if c.refuse {
		return nil, nil, 0, 0, false
	}
	c.cand++
	for range toks {
		for j := range k {
			ids, vals = append(ids, int32(j)), append(vals, float32(k-j))
		}
	}
	return ids, vals, k, len(toks), true
}

// A REPLAYED CANDIDATE STEP THAT KEEPS ITS CACHES PINS NOTHING.
//
// Three rows, one cache tensor each. A stepper that says its candidate
// steps change no cache tensor (CacheKeeper, inkling2.BatchDecoder): the
// step is followed by a sweep and no pin. The same stepper without that
// word has its rows' tensors pinned as before. A step the keeper cannot
// replay is computed in full: the tensors it replaced are pinned, the ones
// before it unpinned.
func TestAReplayedCandidateStepThatKeepsItsCachesPinsNothing(t *testing.T) {
	rows := func(b engine.Backend) ([]*Session, []*Gen) {
		var ss []*Session
		var gs []*Gen
		for j := range 3 {
			s := &Session{NLayers: 1, Caches: []LayerCache{&stateCache{t: b.FromFloats([]float32{1}, 1), n: 1}}}
			ss = append(ss, s)
			gs = append(gs, &Gen{S: s, p: SampleParams{Temp: 1, TopK: 4, Seed: uint64(j + 1)}, rng: rand.New(rand.NewSource(int64(j + 1))), nGen: 100, valid: 1})
		}
		return ss, gs
	}
	for _, c := range []struct {
		name                 string
		st                   *candStepper
		pins, unpins, sweeps int
	}{
		{"keeper, replayed", &candStepper{keeps: true}, 0, 0, 1},
		{"no keeper, replayed", &candStepper{}, 3, 0, 1},
		{"keeper, computed in full", &candStepper{keeps: true, refuse: true}, 3, 3, 1},
	} {
		b := &pinCount{Backend: cpu.New()}
		ss, gs := rows(b)
		StepRows(b, c.st, ss, gs)
		if b.pins != c.pins || b.unpins != c.unpins || b.sweeps != c.sweeps {
			t.Errorf("%s: %d pinned, %d unpinned, %d sweeps; want %d, %d, %d", c.name, b.pins, b.unpins, b.sweeps, c.pins, c.unpins, c.sweeps)
		}
		for j, g := range gs {
			if len(g.gen) != 1 || g.valid != 2 {
				t.Errorf("%s: row %d has %d tokens, %d read; want 1 and 2", c.name, j, len(g.gen), g.valid)
			}
		}
	}
}
