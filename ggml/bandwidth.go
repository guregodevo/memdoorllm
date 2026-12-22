//go:build ggml

package ggml

import "github.com/guregodevo/memdoorllm/engine"

// ReadBandwidth is the bytes a second this device reads its memory at,
// measured (engine.BandwidthReader): the means of the rows of a buffer of
// bytes, far larger than an L2, read reads times between two of the
// device's clocks (JITClock), the best of three rounds after one that lays
// the graph out. 0 without the JIT's clock. The ceiling of a decode step
// is the bytes it reads over this, as a speed figure names it (AGENTS.md
// rule 5), measured on the card and not taken from a table.
func (b *Backend) ReadBandwidth(bytes int64) float64 {
	const cols, reads = 4096, 8
	rows := int(bytes / 4 / cols)
	if rows < 1 {
		return 0
	}
	x := b.Zeros(engine.F32, rows, cols)
	defer b.Free(x)
	read := float64(rows) * cols * 4 * reads
	best := 0.0
	for round := 0; round < 4; round++ {
		c0 := b.JITClock(x)
		if c0 == nil {
			return 0
		}
		ms := make([]engine.Tensor, reads)
		for i := range ms {
			ms[i] = b.Mean(x, -1)
		}
		c1 := b.JITClock(ms[reads-1])
		b.Eval(c1)
		if d := b.ClockNS(c1) - b.ClockNS(c0); round > 0 && d > 0 {
			best = max(best, read/(float64(d)/1e9))
		}
		b.Free(append(ms, c0, c1)...)
	}
	return best
}
