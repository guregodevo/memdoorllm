package qwen

import "github.com/guregodevo/memdoorllm/engine"

// LayerCache is one decoder layer's cross-step state. KV attention layers
// cache keys/values [B, n_kv_heads, T, head_dim]; linear-attention layers
// (qwen3_5 Gated DeltaNet) keep a recurrent state instead. The session's
// generate loop only needs length, truncation, and the live tensors to
// pin/sweep — everything else stays behind the implementing type.
type LayerCache interface {
	// Len is the number of cached time steps.
	Len() int
	// CanTruncate reports whether the cache can be cut back to exactly n
	// steps. KV caches always can; a recurrent state only at its ends (a
	// full reset, or a no-op) — mid-history states were never stored.
	CanTruncate(n int) bool
	// Truncate cuts the cache back to n steps (n == 0 resets it).
	Truncate(b engine.Backend, n int)
	// Mark keeps the state at the current length as a point Truncate can
	// return to. A KV cache can return anywhere and keeps nothing; a
	// recurrent state keeps a copy of itself. Truncate drops the marks past
	// the length it cuts to; Forget drops the one at n.
	Mark()
	Forget(n int)
	// Tensors returns the live state tensors, the marks' included (for
	// Pin/Unpin/Eval).
	Tensors() []engine.Tensor
}

// HostMarker is a cache that can keep the mark at its current length in
// host memory (engine.HostKeeper) instead of on the device; the session
// asks right after Mark. One that keeps its marks on the device ignores it.
type HostMarker interface{ MarkToHost(b engine.Backend) }

// PassMarker is a cache that keeps its state at a length inside the rows of
// the next forward, so the session's mark one token short of a prompt's end
// costs no forward of its own for the last token. MarkWithin asks for it;
// MarkToHostAt is HostMarker's move for that mark, after the forward.
type PassMarker interface {
	MarkWithin(n int)
	MarkToHostAt(b engine.Backend, n int)
}

// KVCache holds the accumulated key/value tensors for one attention layer,
// shaped [B, n_kv_heads, T, head_dim] and growing along axis 2 (time). One
// that holds keys alone (UpdateKeys: an indexer's raw keys) has no V, here
// and in a pool.
type KVCache struct {
	K, V engine.Tensor

	// kBuf, vBuf hold K and V with spare room on a backend that appends in
	// place (engine.KVAppender); K and V are views of their first Len()
	// tokens. Nil elsewhere, and after a reset.
	kBuf, vBuf engine.Tensor

	// pool is set while the conversation decodes in a batch on a backend
	// that pools keys and values (engine.KVPooler): its n tokens are row
	// row of the pool, and K and V are nil until something else needs
	// them (own).
	pool engine.Pool
	row  int
	n    int
	// upTo is the most tokens the conversation holds by the end of the
	// reply being begun (LengthHinter), 0 when not told: a pool made for
	// it has room for the reply, and is not made again when the row fills.
	upTo int
	// forked says a fork may still read this cache's buffer (Fork): it is
	// not cut back in place.
	forked bool
	// hk, hv are the keys and values in host memory while the conversation
	// is parked (Park), parkedN tokens of them; K and V are then nil.
	hk, hv  engine.HostCopy
	parkedN int
}

// Parker is a cache that moves what it holds on the device to host memory
// and back: a conversation that waits for its next call, parked for the
// room it takes (Session.Park).
type Parker interface {
	// Park copies the cache's tensors to host memory with keep and returns
	// the device tensors it held, for the caller to free. False, with
	// nothing changed, when keep cannot copy one of them or the cache is a
	// row of a batch's stack or pool.
	Park(keep func(engine.Tensor) engine.HostCopy) ([]engine.Tensor, bool)
	// Unpark makes the tensors on the device again.
	Unpark(b engine.Backend)
	// ParkedBytes is the host memory the parked cache takes.
	ParkedBytes() int
}

// Forker is a cache that starts another conversation's cache from its first
// n tokens, a length it can return to (CanTruncate): a conversation that
// begins with the system prompt another one read starts from it, not from
// its first token (Session.ForkFrom). The cache it is taken from stays as
// it is. False when it cannot: nothing kept at n, or the cache parked.
type Forker interface {
	Fork(b engine.Backend, n int) (LayerCache, bool)
}

// Fork is a cache of the first n tokens' keys and values (Forker): a copy of
// the pool's row while the conversation decodes in a batch, else a slice,
// which the first append moves into a buffer of its own.
func (c *KVCache) Fork(b engine.Backend, n int) (LayerCache, bool) {
	switch {
	case n <= 0 || n > c.Len() || c.hk != nil:
		return nil, false
	case c.pool != nil:
		k, v := c.pool.Row(c.row, n)
		return &KVCache{K: k, V: v}, true
	case c.K == nil:
		return nil, false
	}
	f := &KVCache{K: b.Slice(c.K, 2, 0, n)}
	if c.V != nil {
		f.V = b.Slice(c.V, 2, 0, n)
	}
	c.forked = true
	return f, true
}

// Park moves the keys and values to host memory (Parker).
func (c *KVCache) Park(keep func(engine.Tensor) engine.HostCopy) ([]engine.Tensor, bool) {
	if c.pool != nil {
		return nil, false
	}
	if c.K == nil || c.hk != nil {
		return nil, true
	}
	hk := keep(c.K)
	var hv engine.HostCopy
	if c.V != nil {
		hv = keep(c.V)
	}
	if hk == nil || (hv == nil && c.V != nil) {
		return nil, false
	}
	freed := c.Tensors()
	c.parkedN = c.K.Shape()[2]
	c.K, c.V, c.kBuf, c.vBuf = nil, nil, nil, nil
	c.hk, c.hv = hk, hv
	return freed, true
}

// Unpark makes the keys and values on the device again (Parker).
func (c *KVCache) Unpark(b engine.Backend) {
	if c.hk == nil {
		return
	}
	h := b.(engine.HostKeeper)
	c.K = h.FromHost(c.hk)
	if c.hv != nil {
		c.V = h.FromHost(c.hv)
	}
	c.hk, c.hv, c.parkedN = nil, nil, 0
}

// ParkedBytes is the host memory the parked keys and values take (Parker).
func (c *KVCache) ParkedBytes() int {
	if c.hk == nil {
		return 0
	}
	if c.hv == nil {
		return c.hk.Size()
	}
	return c.hk.Size() + c.hv.Size()
}

// WillReach keeps the length the conversation reaches (LengthHinter).
func (c *KVCache) WillReach(tokens int) { c.upTo = tokens }

// UpTo is the length WillReach was told, 0 for none.
func (c *KVCache) UpTo() int { return c.upTo }

// Lend hands the cache's tokens to row of a pool that already holds them;
// the cache is n tokens long.
func (c *KVCache) Lend(p engine.Pool, row, n int) {
	c.K, c.V, c.kBuf, c.vBuf = nil, nil, nil, nil
	if pp, ok := p.(PlacelessPool); ok {
		pp.Hold(row)
	}
	c.leave()
	c.pool, c.row, c.n = p, row, n
}

// PlacelessPool is a pool whose rows are conversations, not places in a
// batch (qwen35's store of cells): any order of them is the batch a step
// recorded on Stack runs over. Hold and Leave are told of each cache lent.
//
// A cache lent to one stays there for its life: its prompt is written into
// the pool (Extend) and its reply ends with nothing copied (Own).
type PlacelessPool interface {
	engine.Pool
	Stack() []engine.Tensor
	Hold(row int)
	Leave(row int)
	// Extend writes k, v [1, hk, L, d] (v nil for keys alone) at the row's
	// tokens from n on and returns its tokens from the from-th to the last,
	// side by side.
	Extend(row, n int, k, v engine.Tensor, from int) (ks, vs engine.Tensor)
	// Keys is the row's keys from token from up to to.
	Keys(row, from, to int) engine.Tensor
	// Cut keeps the row's first n tokens.
	Cut(row, n int)
	// Share is a new row of the row's first n tokens, for every cache of
	// the conversation: the caches of one conversation are the same row of
	// their pools. False when the pool copies instead (Row).
	Share(row, n int) (to int, ok bool)
}

// placeless is the PlacelessPool the cache lives in, nil when it does not.
func (c *KVCache) placeless() PlacelessPool {
	pp, _ := c.pool.(PlacelessPool)
	return pp
}

// KeysIn is the keys of the cache's tokens from up to to.
func (c *KVCache) KeysIn(b engine.Backend, from, to int) engine.Tensor {
	if pp := c.placeless(); pp != nil {
		return pp.Keys(c.row, from, to)
	}
	return b.Slice(c.K, 2, from, to)
}

// leave lets the cache's row of its pool go, its tokens with it.
func (c *KVCache) leave() {
	if pp, ok := c.pool.(PlacelessPool); ok {
		pp.Leave(c.row)
	}
	c.pool = nil
}

// leaveAll lets go of the rows caches about to be dropped are lent.
func leaveAll(caches []LayerCache) {
	for _, c := range caches {
		if kv, ok := c.(*KVCache); ok && kv.pool != nil {
			kv.leave()
		}
	}
}

// Lent is the pool and row the cache is lent to, nil when it is not.
func (c *KVCache) Lent() (engine.Pool, int) { return c.pool, c.row }

// Grow sets the length of a cache lent to a pool, after a step wrote it.
func (c *KVCache) Grow(n int) { c.n = n }

// Own takes the cache's tokens back from the pool it is lent to; from a
// PlacelessPool, none: no step of the batch moves them.
func (c *KVCache) Own() {
	if c.pool != nil && c.placeless() == nil {
		c.K, c.V = c.pool.Row(c.row, c.n)
		c.leave()
	}
}

// Len is the number of cached time steps.
func (c *KVCache) Len() int {
	if c.pool != nil {
		return c.n
	}
	if c.hk != nil {
		return c.parkedN
	}
	if c.K == nil {
		return 0
	}
	return c.K.Shape()[2]
}

// CanTruncate: a KV cache can be cut to any prefix.
func (c *KVCache) CanTruncate(int) bool { return true }

// Mark keeps nothing: Truncate reaches any prefix already.
func (c *KVCache) Mark() {}

func (c *KVCache) Forget(int) {}

// MarkWithin keeps nothing: Truncate reaches any prefix already.
func (c *KVCache) MarkWithin(int) {}

func (c *KVCache) MarkToHostAt(engine.Backend, int) {}

// Truncate keeps only the first n time steps (for prefix reuse across requests).
func (c *KVCache) Truncate(b engine.Backend, n int) {
	if pp := c.placeless(); pp != nil {
		if n = max(n, 0); n < c.n {
			pp.Cut(c.row, n)
			c.n = n
		}
		return
	}
	c.Own()
	if c.K == nil {
		return
	}
	if n <= 0 {
		c.K, c.V, c.kBuf, c.vBuf = nil, nil, nil, nil
		return
	}
	if n >= c.K.Shape()[2] {
		return
	}
	// A cache that was forked is cut by a slice: the fork reads the
	// buffer until its first append, and the tokens this cache reads next
	// would be written over the fork's. The slice moves to a buffer of its
	// own at its first append, and the fork keeps the old one.
	inPlace := !c.forked
	c.forked = false
	c.K = cutCache(b, c.K, n, inPlace)
	if c.V != nil {
		c.V = cutCache(b, c.V, n, inPlace)
	}
}

// cutCache is the first n tokens of a cache: where they lie, if inPlace, on
// a backend that cuts a cache in place, a slice otherwise.
func cutCache(b engine.Backend, t engine.Tensor, n int, inPlace bool) engine.Tensor {
	if cc, ok := b.(engine.CacheCutter); ok && inPlace {
		if out, ok := cc.CutCache(t, n); ok {
			return out
		}
	}
	return b.Slice(t, 2, 0, n)
}

// Tensors returns the live K/V tensors (none while empty).
func (c *KVCache) Tensors() []engine.Tensor {
	if c.pool != nil {
		return c.pool.Tensors()
	}
	if c.K == nil {
		return nil
	}
	ts := make([]engine.Tensor, 0, 4)
	for _, t := range []engine.Tensor{c.K, c.V, c.kBuf, c.vBuf} {
		if t != nil {
			ts = append(ts, t)
		}
	}
	return ts
}

// UpdateKeys appends this step's keys to a cache of keys alone and returns
// them all: Update's keys, with no values kept beside them (#482).
func (c *KVCache) UpdateKeys(b engine.Backend, kNew engine.Tensor) engine.Tensor {
	c.Own()
	if rr, ok := b.(engine.RawReader); ok && rr.DTypeOf(kNew) == engine.F32 {
		kNew = b.Cast(kNew, engine.F16)
	}
	if pp := c.placeless(); pp != nil {
		k, _ := pp.Extend(c.row, c.n, kNew, nil, 0)
		c.n += kNew.Shape()[2]
		return k
	}
	if ap, ok := b.(engine.KVAppender); ok {
		c.kBuf, c.K = ap.AppendKV(c.kBuf, c.K, c.Len(), kNew)
	} else if c.K == nil {
		c.K = kNew
	} else {
		c.K = b.Concat(c.K, kNew, 2)
	}
	return c.K
}

// Update appends the new step's k/v and returns the full cached k/v.
// Update appends this step's keys and values. A backend whose activations
// are f32 (ggml) hands them over as f32; the cache keeps them as f16, half
// the bytes over a long prompt (a 6k-token coder prompt on the 30B MoE is
// 1.2 GB of f32 cache, more than an L4 has left). MLX hands over the
// model's own dtype already and is left alone.
func (c *KVCache) Update(b engine.Backend, kNew, vNew engine.Tensor) (engine.Tensor, engine.Tensor) {
	return c.UpdateLast(b, kNew, vNew, 0)
}

// UpdateLast is Update for an attention that reads the last keep tokens alone
// (a sliding window), 0 for all of them. A pool that gathers a conversation's
// tokens for each chunk of its prompt gathers those from engine.WindowFrom on; a
// cache whose tokens lie side by side is returned whole.
func (c *KVCache) UpdateLast(b engine.Backend, kNew, vNew engine.Tensor, keep int) (engine.Tensor, engine.Tensor) {
	c.Own()
	if rr, ok := b.(engine.RawReader); ok && rr.DTypeOf(kNew) == engine.F32 {
		kNew, vNew = b.Cast(kNew, engine.F16), b.Cast(vNew, engine.F16)
	}
	if pp := c.placeless(); pp != nil {
		k, v := pp.Extend(c.row, c.n, kNew, vNew, engine.WindowFrom(c.n+kNew.Shape()[2], keep))
		c.n += kNew.Shape()[2]
		return k, v
	}
	if ap, ok := b.(engine.KVAppender); ok {
		n := c.Len()
		c.kBuf, c.K = ap.AppendKV(c.kBuf, c.K, n, kNew)
		c.vBuf, c.V = ap.AppendKV(c.vBuf, c.V, n, vNew)
		return c.K, c.V
	}
	if c.K == nil {
		c.K, c.V = kNew, vNew
	} else {
		c.K = b.Concat(c.K, kNew, 2)
		if vc, ok := b.(engine.ValueCache); ok {
			c.V = vc.AppendValues(c.V, vNew)
		} else {
			c.V = b.Concat(c.V, vNew, 2)
		}
	}
	return c.K, c.V
}
