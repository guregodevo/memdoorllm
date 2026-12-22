package llm

import (
	"github.com/guregodevo/memdoorllm/engine"
)

// MemoryMetrics is what an engine's devices hold and what its forwards
// took, read together: the server's /metrics shows it, Analyze keeps it
// in its points, and a plan is set against it.
type MemoryMetrics struct {
	// Held is the backends' device bytes by what for (weights repacked,
	// leaves, caches, pools, batches, recorded steps, survivors), "device
	// used" the devices' memory in use (engine.HeldReader), and "outside the
	// engine's buffers" what is in use past them all.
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
	// The device's memory in use past every buffer the engine counts: the
	// CUDA context, ggml-cuda's pool of temporaries (which keeps what it
	// grew to, finding 47), another process's.
	if used, ok := m.Held[deviceUsed]; ok {
		var mine int64
		for k, v := range m.Held {
			if k != deviceUsed {
				mine += v
			}
		}
		m.Held[outsideBuffers] = max(0, used-mine)
	}
	return m
}

const (
	deviceUsed     = "device used"
	outsideBuffers = "outside the engine's buffers"
)

// forwardStats is a phase's forwards from their sizes' sketch: count, p50
// and p99 within 1%, largest.
func forwardStats(s engine.QuantileSketch) ForwardStats {
	return ForwardStats{N: int(s.N()), P50: int64(s.Quantile(0.50)), P99: int64(s.Quantile(0.99)), Max: int64(s.Max())}
}
