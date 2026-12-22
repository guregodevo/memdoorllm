package llm

import (
	"slices"

	"github.com/guregodevo/memdoorllm/engine"
)

// MemoryMetrics is what an engine's devices hold and what its forwards
// took, read together: the server's /metrics shows it, Analyze keeps it
// in its points, and a plan is set against it.
type MemoryMetrics struct {
	// Held is the backends' device bytes by what for (weights repacked,
	// leaves, caches, pools, batches, recorded steps), "device used" the
	// devices' memory in use (engine.HeldReader).
	Held map[string]int64
	// Forwards is every forward's batch of results since the model opened
	// by its buffer's bytes: their p50 and p99.
	Forwards SizeHistogram
	// Peak is the largest of them: the results alive together at its
	// peak, by the op that made them, "buffer" its buffer (past their sum,
	// fragmentation; engine.PeakReader).
	Peak map[string]int64
}

// SizeHistogram counts sizes in bytes: Counts[i] at most Bounds[i], the
// last past them all.
type SizeHistogram struct {
	Bounds, Counts []int64
	Sum            int64
}

// N is how many sizes h counts.
func (h SizeHistogram) N() int64 {
	var n int64
	for _, c := range h.Counts {
		n += c
	}
	return n
}

// Quantile is the bound of the bucket h's q-quantile falls in (the last
// bound for those past every bound), 0 for none counted.
func (h SizeHistogram) Quantile(q float64) int64 {
	n := h.N()
	if n == 0 || len(h.Bounds) == 0 {
		return 0
	}
	want := int64(q*float64(n-1)) + 1
	var cum int64
	for i, c := range h.Counts {
		if cum += c; cum >= want {
			return h.Bounds[min(i, len(h.Bounds)-1)]
		}
	}
	return h.Bounds[len(h.Bounds)-1]
}

// MemoryMetrics reads e's backends together (each once). Any thread may
// call it.
func (e *Engine) MemoryMetrics() MemoryMetrics {
	var m MemoryMetrics
	seen := map[engine.Backend]bool{}
	for _, g := range e.groups() {
		if seen[g.bk] {
			continue
		}
		seen[g.bk] = true
		if h, ok := g.bk.(engine.HeldReader); ok {
			if m.Held == nil {
				m.Held = map[string]int64{}
			}
			for k, v := range h.HeldBy() {
				m.Held[k] += v
			}
		}
		r, ok := g.bk.(engine.PeakReader)
		if !ok {
			continue
		}
		if p := r.ForwardPeak(); p["buffer"] > m.Peak["buffer"] {
			m.Peak = p
		}
		bs, cs, s := r.ForwardSizes()
		if m.Forwards.Counts == nil {
			m.Forwards.Bounds, m.Forwards.Counts = bs, make([]int64, len(cs))
		}
		for i := range cs {
			m.Forwards.Counts[i] += cs[i]
		}
		m.Forwards.Sum += s
	}
	return m
}

// forwardStats is sizes' count, p50, p99 and largest.
func forwardStats(sizes []int64) ForwardStats {
	if len(sizes) == 0 {
		return ForwardStats{}
	}
	s := slices.Clone(sizes)
	slices.Sort(s)
	at := func(q float64) int64 { return s[min(len(s)-1, int(q*float64(len(s))))] }
	return ForwardStats{N: len(s), P50: at(0.50), P99: at(0.99), Max: s[len(s)-1]}
}
