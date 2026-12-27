package qwen

import "github.com/guregodevo/memdoorllm/engine"

// Param is one weight an edit may replace, by its checkpoint name: Quant is
// set for an affine-quantized matrix (named by its ".weight"), Plain for a
// tensor the model uses as stored.
type Param struct {
	Name  string
	Quant *QuantLinear
	Plain *engine.Tensor
	// Refold, when set, makes again what the model derived from the weight
	// (a copy in another dtype): called once the weight is replaced, or put
	// back by a revert.
	Refold func(b engine.Backend)
}

// QuantParam is the Param of the quantized matrix l stored under prefix.
func QuantParam(prefix string, l *QuantLinear) Param {
	return Param{Name: prefix + ".weight", Quant: l}
}

// NormParam is the Param of the norm weight stored under prefix.
func NormParam(prefix string, n *RMSNorm) Param {
	return Param{Name: prefix + ".weight", Plain: &n.Weight}
}

// Reset drops what the session holds, so the next prompt is read from its
// first token: after a weight edit the caches were computed by other weights.
func (s *Session) Reset(b engine.Backend) {
	if sw, ok := b.(engine.Sweeper); ok {
		sw.Unpin(cacheTensors(s.Caches)...)
	}
	leaveAll(s.Caches)
	s.IDs, s.Caches, s.marks, s.uses, s.parked = nil, nil, nil, 0, false
}

// MarkAtOrBelow is the longest length at or below n the session's caches
// can return to and another conversation can start from (ForkFrom): a mark
// of at least markMinTokens, 0 for none, or for a parked conversation.
func (s *Session) MarkAtOrBelow(n int) int {
	if s.Caches == nil || s.parked {
		return 0
	}
	at := s.markBelow(n)
	if at < markMinTokens || !canTruncate(s.Caches, at) {
		return 0
	}
	return at
}

// ForkFrom starts this session from the first tokens of src's conversation,
// prefix, a length src is marked at (MarkAtOrBelow): each cache from src's
// (Forker; those in a PlacelessPool that shares hold the same blocks), the
// tokens, and the mark there, so that the next conversation
// can start from this one as well. The caller gives the tokens: while src
// decodes a reply its IDs are still its last turn's. What the session held
// is dropped. src stays as it is, its mark used. False, with nothing
// changed, when a cache cannot.
func (s *Session) ForkFrom(b engine.Backend, src *Session, prefix []int32) bool {
	n := len(prefix)
	if src == s || src.Caches == nil || src.parked || n == 0 {
		return false
	}
	caches := make([]LayerCache, len(src.Caches))
	row, shares := -1, true // src's row shared, for every cache in a PlacelessPool
	for i, c := range src.Caches {
		if kv, ok := c.(*KVCache); ok && shares && kv.placeless() != nil && n <= kv.Len() {
			if row < 0 {
				row, shares = kv.placeless().Share(kv.row, n)
			}
			if shares {
				to := &KVCache{}
				to.Lend(kv.pool, row, n)
				caches[i] = to
				continue
			}
		}
		f, ok := c.(Forker)
		if ok {
			caches[i], ok = f.Fork(b, n)
		}
		if !ok {
			leaveAll(caches[:i])
			return false
		}
	}
	s.Reset(b)
	s.Caches = caches
	s.IDs = append([]int32(nil), prefix...)
	s.uses = 1
	s.marks = []sessionMark{{at: n, used: 1}}
	s.parked = false
	src.uses++
	for i := range src.marks {
		if src.marks[i].at == n {
			src.marks[i].used = src.uses
		}
	}
	if sw, ok := b.(engine.Sweeper); ok {
		pinCaches(sw, s.Caches)
	}
	return true
}

// Lent is whether one of the session's caches is a row of a batch's stack or
// pool.
func (s *Session) Lent() bool { return lentAny(s.Caches) }

// lentAny is whether a cache is a row of a batch's stack or pool.
func lentAny(caches []LayerCache) bool {
	for _, c := range caches {
		if c == nil {
			continue
		}
		if l, ok := c.(interface{ Lent() bool }); ok && l.Lent() {
			return true
		}
		if kv, ok := c.(*KVCache); ok {
			if p, _ := kv.Lent(); p != nil && kv.placeless() == nil {
				return true
			}
		}
	}
	return false
}

// InPlace is whether the conversation's keys and values live in a
// PlacelessPool.
func (s *Session) InPlace() bool {
	for _, c := range s.Caches {
		if kv, ok := c.(*KVCache); ok && kv.placeless() != nil {
			return true
		}
	}
	return false
}

// Park moves the conversation's caches to host memory with keep, for a
// backend out of room (engine.RoomMaker, engine.HostNower), and returns the
// device tensors they held, to free: the conversation stays, and its next
// prompt brings the caches back (Unpark) where a conversation given up is
// read again. parked is false when the conversation is not in host memory
// after the call: it holds nothing, is parked already or a cache is a row
// of a batch's stack (nothing returned, nothing changed), or a cache could
// not move, and the conversation is given up as GiveUp does (its tensors
// returned). Like GiveUp it calls nothing of the backend but keep.
func (s *Session) Park(keep func(engine.Tensor) engine.HostCopy) (ts []engine.Tensor, parked bool) {
	if s.Caches == nil || s.parked || lentAny(s.Caches) {
		return nil, false
	}
	if s.InPlace() {
		return s.GiveUp(), false // its keys and values take no memory it could give
	}
	for _, c := range s.Caches {
		p, ok := c.(Parker)
		var freed []engine.Tensor
		if ok {
			freed, ok = p.Park(keep)
		}
		if !ok {
			ts = append(ts, cacheTensors(s.Caches)...)
			s.IDs, s.Caches, s.marks, s.uses = nil, nil, nil, 0
			return ts, false
		}
		ts = append(ts, freed...)
	}
	s.parked = true
	return ts, true
}

// Held is what GiveUp would return, nothing given up.
func (s *Session) Held() []engine.Tensor {
	if s.Caches == nil || s.parked || lentAny(s.Caches) {
		return nil
	}
	return cacheTensors(s.Caches)
}

// Parked is whether the conversation's caches are in host memory (Park).
func (s *Session) Parked() bool { return s.parked }

// ParkedBytes is the host memory a parked conversation takes.
func (s *Session) ParkedBytes() int {
	n := 0
	if s.parked {
		for _, c := range s.Caches {
			if p, ok := c.(Parker); ok {
				n += p.ParkedBytes()
			}
		}
	}
	return n
}

// Unpark brings a parked conversation's caches back to the device, pinned;
// nothing for one that is not parked.
func (s *Session) Unpark(b engine.Backend) {
	if !s.parked {
		return
	}
	for _, c := range s.Caches {
		if p, ok := c.(Parker); ok {
			p.Unpark(b)
		}
	}
	s.parked = false
	if sw, ok := b.(engine.Sweeper); ok {
		pinCaches(sw, s.Caches)
	}
}

// Forget drops a parked conversation, its host memory with it, and calls
// nothing of the backend; the device tensors a cache still held (a mark)
// are returned to free.
func (s *Session) Forget() []engine.Tensor {
	if s.Caches == nil {
		return nil
	}
	ts := cacheTensors(s.Caches)
	leaveAll(s.Caches)
	s.IDs, s.Caches, s.marks, s.uses, s.parked = nil, nil, nil, 0, false
	return ts
}

// GiveUp drops the conversation and returns the tensors its caches held, for
// a backend out of room to free (engine.RoomMaker). Unlike Reset it calls
// nothing of the backend, which is in the middle of an allocation. It gives
// nothing, and keeps the conversation, when the session holds none or a
// cache of its is a row of a batch's stack or pool.
func (s *Session) GiveUp() []engine.Tensor {
	if s.Caches == nil || s.parked || lentAny(s.Caches) {
		return nil
	}
	ts := cacheTensors(s.Caches)
	leaveAll(s.Caches)
	s.IDs, s.Caches, s.marks, s.uses = nil, nil, nil, 0
	return ts
}
