package qwen

import "github.com/guregodevo/memdoorllm/engine"

// RowCache is a layer cache a batched step holds as one row of the batch's
// stacks or pools. The batch decoder tells it what a step did to its row
// and asks what it shares with the other rows, without knowing its kind: a
// new block's cache joins the batch by implementing it. A cache that does
// not is left as it is by every step.
type RowCache interface {
	// RowReplayed: a recorded step wrote the row's token at offset.
	RowReplayed(offset int)
	// RowHeld: a step ran over the row and left it at length n.
	RowHeld(b engine.Backend, n int)
	// RowSettled: the batch's recorded step is let go with the row at
	// length n; what the step read through is viewed at that length.
	RowSettled(rp engine.BatchStepReplayer, n int)
	// RowStack is the tensors the row shares with the batch's other rows
	// and its row in them, nil when it is lent to none.
	RowStack() ([]engine.Tensor, int)
}

// RowReplayed grows a pooled row's view by the token the step wrote.
func (c *KVCache) RowReplayed(offset int) {
	if p, _ := c.Lent(); p != nil {
		c.Grow(offset + 1)
	}
}

// RowHeld keeps a pooled row's view at n, or cuts a cache of its own back
// to n: the keys and values the step wrote past it are not read.
func (c *KVCache) RowHeld(b engine.Backend, n int) {
	if p, _ := c.Lent(); p != nil {
		c.Grow(n)
	} else if c.Len() > n {
		c.Truncate(b, n)
	}
}

// RowSettled views the keys and values at the row's length n.
func (c *KVCache) RowSettled(rp engine.BatchStepReplayer, n int) {
	if c.K != nil {
		c.K = rp.CacheView(c.K, n)
		if c.V != nil {
			c.V = rp.CacheView(c.V, n)
		}
	}
}

// RowStack is the pool the row is lent to and its row there.
func (c *KVCache) RowStack() ([]engine.Tensor, int) {
	p, r := c.Lent()
	if p == nil {
		return nil, 0
	}
	if pp, ok := p.(PlacelessPool); ok {
		return pp.Stack(), AnyRow
	}
	return p.Tensors(), r
}

// AnyRow is RowStack's row of a cache in a PlacelessPool.
const AnyRow = -1

// StacksOf is the stacks and pools the conversations decode in, layer
// after layer, nil unless conversation j is row j of each, and nil when a
// layer's cache is not a RowCache.
func StacksOf(caches [][]LayerCache) []engine.Tensor {
	var out []engine.Tensor
	for i := range caches[0] {
		c0, ok := caches[0][i].(RowCache)
		if !ok {
			return nil
		}
		t0, _ := c0.RowStack()
		if t0 == nil {
			return nil
		}
		for j := range caches {
			c, ok := caches[j][i].(RowCache)
			if !ok {
				return nil
			}
			t, r := c.RowStack()
			if (r != j && r != AnyRow) || len(t) != len(t0) {
				return nil
			}
			for k := range t {
				if t[k] != t0[k] {
					return nil
				}
			}
		}
		out = append(out, t0...)
	}
	return out
}
