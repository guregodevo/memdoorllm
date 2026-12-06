package qwen

import "github.com/guregodevo/memdoorllm/engine"

// MoveChunk is how many elements of a batch's rows are moved (stacked,
// pooled or taken back) before their copies run and what they were copied
// from is freed, with engine.MoveRows: 256 MiB of f32 states. One flush a
// layer cost 64 flushes a row change on the 27B, 240 ms (RTX 5090,
// 2026-11-30).
const MoveChunk = 64 << 20

// Mover moves a batch's caches a few layers at a time (engine.MoveRows):
// a layer's old tensors are unpinned once its new ones are pinned, and
// swept once the copies have run, every MoveChunk elements.
type Mover struct {
	sw        engine.Sweeper
	old, kept []engine.Tensor
	n         int
}

// NewMover is a Mover on sw.
func NewMover(sw engine.Sweeper) *Mover { return &Mover{sw: sw} }

// Moved records a layer moved: old are the tensors its caches held before,
// kept the ones they hold now.
func (m *Mover) Moved(old, kept []engine.Tensor) {
	m.sw.Pin(kept...)
	m.old, m.kept = append(m.old, old...), append(m.kept, kept...)
	// Only what was copied counts toward MoveChunk, once: the rows of a
	// layer each name the layer's one stack, and their marks, which stay.
	counted := make(map[engine.Tensor]bool, len(old)+len(kept))
	for _, t := range old {
		counted[t] = true
	}
	for _, t := range kept {
		if counted[t] {
			continue
		}
		counted[t] = true
		n := 1
		for _, d := range t.Shape() {
			n *= d
		}
		m.n += n
	}
	if m.n >= MoveChunk {
		m.Done()
	}
}

// Done runs the copies recorded so far and frees what no cache holds now;
// nothing when no layer moved.
func (m *Mover) Done() {
	if len(m.old) == 0 && len(m.kept) == 0 {
		return
	}
	unpinGone(m.sw, m.old, m.kept)
	m.sw.Sweep()
	m.old, m.kept, m.n = nil, nil, 0
}

// releaseByLayers is Release a few layers at a time (engine.MoveRows): the
// stacks and pools of those layers are freed once every row of them has
// its own copy, before the next layers are copied. All at once, every row
// was held twice, in the stacks and pools and in its own buffers: 16
// conversations of the 27B ran out of memory on a 32 GB card there, when
// the first reply ended (memdoorllm#95).
func releaseByLayers(sw engine.Sweeper, sessions []*Session) {
	m := NewMover(sw)
	layers := 0
	for _, s := range sessions {
		layers = max(layers, len(s.Caches))
	}
	for i := 0; i < layers; i++ {
		var old, kept []engine.Tensor
		for _, s := range sessions {
			if i >= len(s.Caches) {
				continue
			}
			c := s.Caches[i]
			old = append(old, c.Tensors()...)
			if kv, ok := c.(*KVCache); ok {
				kv.Own()
			} else if rc, ok := c.(replayCache); ok {
				rc.Carry()
			}
		}
		for _, s := range sessions {
			if i < len(s.Caches) {
				kept = append(kept, s.Caches[i].Tensors()...)
			}
		}
		m.Moved(old, kept)
	}
	m.Done()
}
