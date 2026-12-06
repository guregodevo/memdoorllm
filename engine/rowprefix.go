package engine

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"strconv"
)

// RowPrefix is MEMDOORLLM_ROW_PREFIX=N: on fixed rows (MEMDOORLLM_FIXED_ROWS=1) a
// decode step computes the first slots only, up to the last one with a
// reply, rounded up to a multiple of N: a recorded step is kept for each
// such count, over the same stacks and pools. Unset (0), every step
// computes every slot, idle ones too: 20.0 ms a 12-slot step of the 27B
// from the first arrival, where moving rows took 16.8 on average
// (RTX 5090, 2026-12-02). vLLM's step is over the requests running,
// addressed by state index.
var RowPrefix = func() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_ROW_PREFIX"))
	return max(n, 0)
}()

// PrefixWriter is a backend whose stacks can be read and written by their
// first rows: WritePrefix writes src [B, ...] over the first B rows of dst
// [N, ...], in the graph that computes src (a step being recorded keeps
// the write), false with nothing written when it cannot. Its
// GatedDeltaConvScan takes a state of more rows than the conv's and scans
// the first ones.
type PrefixWriter interface {
	WritePrefix(dst, src Tensor) bool
}
