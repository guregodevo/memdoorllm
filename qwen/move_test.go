package qwen

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// sweepCounter is a Sweeper that counts its sweeps.
type sweepCounter struct{ sweeps int }

func (s *sweepCounter) PinAll()                {}
func (s *sweepCounter) Pin(...engine.Tensor)   {}
func (s *sweepCounter) Unpin(...engine.Tensor) {}
func (s *sweepCounter) Sweep()                 { s.sweeps++ }

type shaped []int

func (s *shaped) Shape() []int { return *s }

// Sixteen rows joining a layer each name the layer's one stack, beside their
// marks: the layer copied the stack once. Counted once a row, every layer of
// a 20-row join of the 27B passed MoveChunk and was swept on its own.
func TestALayerStackNamedByEachRowIsCountedOnce(t *testing.T) {
	const rows = 16
	sw := &sweepCounter{}
	m := NewMover(sw)
	rowElems := MoveChunk / rows / 8 // the stack is an eighth of MoveChunk
	for layer := 0; layer < 7; layer++ {
		stack := &shaped{rows, rowElems}
		var old, kept []engine.Tensor
		for j := 0; j < rows; j++ {
			own, mark := &shaped{1, rowElems}, &shaped{1, rowElems}
			old = append(old, own, mark)
			kept = append(kept, stack, mark)
		}
		m.Moved(old, kept)
	}
	if sw.sweeps != 0 {
		t.Fatalf("seven layers of an eighth of MoveChunk each: %d sweeps, want none", sw.sweeps)
	}
	m.Moved(nil, []engine.Tensor{&shaped{rows, rowElems}})
	if sw.sweeps != 1 {
		t.Fatalf("the eighth layer: %d sweeps, want 1", sw.sweeps)
	}
}
