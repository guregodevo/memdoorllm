//go:build ggml

package ggml

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// takeRowsBack slices every row of a computed, pinned stack and pins each
// slice before it is computed, as qwen.Release takes a batch's rows back,
// then flushes once. It returns the rows and the last batch's bytes and
// held results.
func takeRowsBack(t *testing.T, direct bool, rows, cols int) (g *Backend, stack engine.Tensor, got []engine.Tensor, bytes, held int) {
	t.Helper()
	was := engine.MoveRows
	engine.MoveRows = direct
	t.Cleanup(func() { engine.MoveRows = was })
	g = New()
	stack = g.Mul(g.FromFloats(rnd(rows*cols, 951), rows, 1, cols), g.FromFloats(rnd(rows*cols, 952), rows, 1, cols))
	g.Eval(stack)
	g.Pin(stack)
	for j := 0; j < rows; j++ {
		got = append(got, g.Slice(stack, 0, j, j+1))
	}
	for _, r := range got {
		g.Pin(r)
	}
	g.FlushOwned()
	return g, stack, got, int(g.lastBatch.bytes), g.lastBatch.held
}

// Rows taken back with MEMDOORLLM_MOVE_ROWS=1 are the stack's bits, and the
// batch that copied them holds none: each row was written straight into its
// own buffer. Without it the batch holds every row until the last one has
// been copied out of it again (memdoorllm#95: the rows three times at once).
func TestRowsTakenBackGoStraightToTheirOwnBuffers(t *testing.T) {
	const rows, cols = 14, 4096
	for _, direct := range []bool{false, true} {
		g, stack, got, bytes, held := takeRowsBack(t, direct, rows, cols)
		want := g.Floats(stack)
		for j, r := range got {
			x := r.(*tensor)
			if x.grp != nil || x.buf == nil {
				t.Fatalf("direct=%v: row %d owns its buffer: grp=%v buf=%v", direct, j, x.grp, x.buf)
			}
			v := g.Floats(r)
			for i := range v {
				if v[i] != want[j*cols+i] {
					t.Fatalf("direct=%v: row %d value %d: %v, the stack's %v", direct, j, i, v[i], want[j*cols+i])
				}
			}
		}
		if direct {
			if held != 0 {
				t.Fatalf("the batch holds %d rows; want none", held)
			}
			if rowBytes := rows * cols * 4; bytes >= rowBytes/2 {
				t.Fatalf("the batch took %d bytes for %d bytes of rows; want the rows not laid out together", bytes, rowBytes)
			}
		} else if held != rows {
			t.Fatalf("without the flag the batch holds every row: %d of %d", held, rows)
		}
		g.Close()
	}
}

// A row taken back directly is still right once the stack it was cut from
// is unpinned and swept.
func TestARowTakenBackDirectlyOutlivesItsStack(t *testing.T) {
	g, stack, got, _, _ := takeRowsBack(t, true, 3, 64)
	defer g.Close()
	want := g.Floats(stack)
	g.Unpin(stack)
	g.Sweep()
	for j, r := range got {
		v := g.Floats(g.Add(r, g.FromFloats(make([]float32, 64), 1, 1, 64)))
		for i := range v {
			if v[i] != want[j*64+i] {
				t.Fatalf("row %d value %d after the stack was swept: %v, want %v", j, i, v[i], want[j*64+i])
			}
		}
	}
}

// recordCarriedStack records a batched step of two rows that replaces a
// carried stack (state' = state*0.5 + x) and runs it twice more. It returns
// whether the step carried the stack itself, and the stack's values after
// each run.
func recordCarriedStack(t *testing.T, move bool) (same bool, after [][]float32) {
	t.Helper()
	wasMove, wasCPU, wasTest := engine.MoveRows, replayOnCPU, replayTest
	engine.MoveRows, replayOnCPU, replayTest = move, true, true
	t.Cleanup(func() { engine.MoveRows, replayOnCPU, replayTest = wasMove, wasCPU, wasTest })
	const B, N = 2, 16
	g := New()
	t.Cleanup(g.Close)
	stack := g.Add(g.FromFloats(rnd(B*N, 71), B, N), g.FromFloats(make([]float32, B*N), B, N))
	g.Pin(stack)
	g.Floats(stack)
	moved := g.BeginBatchStep([]int{3, 5}, []engine.Tensor{stack})
	if moved == nil {
		t.Fatal("no recording")
	}
	xl := as(g.FromFloats(rnd(B*N, 72), B, N))
	next := g.Add(g.ScalarMul(moved[0], 0.5), xl)
	step, _ := g.EndBatchStep(g.FromInt32([]int32{0, 0}, B), g.Add(next, g.FromFloats(make([]float32, B*N), B, N)), []engine.Tensor{next})
	if step == nil {
		t.Fatal("the step was not recorded")
	}
	defer step.Close()
	after = append(after, g.Floats(moved[0]))
	for run := 1; run < 3; run++ {
		setFloat32(xl, rnd(B*N, int64(72+run)))
		step.RunRows([]int32{0, 0}, []int{3 + run, 5 + run})
		after = append(after, g.Floats(moved[0]))
	}
	return moved[0] == stack, after
}

// With MEMDOORLLM_MOVE_ROWS=1 a recorded batched step carries a stack that owns
// its buffer as it is, and replaces it in place run after run: the states
// are the ones a copied carry gives.
func TestARecordedBatchedStepCarriesAStackAsItIs(t *testing.T) {
	sameOff, want := recordCarriedStack(t, false)
	sameOn, got := recordCarriedStack(t, true)
	if sameOff {
		t.Fatal("without the flag the step carries the stack itself; want a copy")
	}
	if !sameOn {
		t.Fatal("with the flag the step copied the stack; want it carried as it is")
	}
	for run := range want {
		diffOK(t, "the carried stack after run "+string(rune('0'+run)), 0, got[run], want[run])
	}
	cur := rnd(2*16, 71)
	for i := range cur {
		cur[i] = cur[i]*0.5 + rnd(2*16, 72)[i]
	}
	diffOK(t, "the carried stack after the recording run", 1e-6, got[0], cur)
}
