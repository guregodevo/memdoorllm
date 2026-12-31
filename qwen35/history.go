package qwen35

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A conversation's caches are a flat list of the kinds the shared session
// and the batched decoder already keep (BatchDecoder): a
// LinearCache or a qwen.KVCache for each layer, then, past the
// layers, a qwen.KVCache of the indexer's raw keys for each full attention
// layer, and for the layer that adds the n-gram embedding a
// LinearCache whose tail is the rows its convolution reads again
// and a histCache of the conversation's tokens. Stacking, pooling, marks,
// moves between rows and recorded steps are then theirs, not written again
// here.

// cacheKind is what a cache past the layers' holds.
type cacheKind int

const (
	kindLayer   cacheKind = iota
	kindIdx               // the indexer's raw keys of an attention layer
	kindTail              // the n-gram convolution's last rows
	kindHist              // the conversation's tokens
	kindRows              // a source layer's compressed rows, a slot a token
	kindRowKeys           // their index keys
)

// histCache is the tokens a conversation has read, kept on the host: the
// n-gram embedding of a token hashes it with the n-1 before it. It returns
// to any length and holds nothing on the device.
type histCache struct {
	toks []int32
	eos  int32
}

func (c *histCache) HostOnly()                       {}
func (c *histCache) Len() int                        { return len(c.toks) }
func (c *histCache) CanTruncate(int) bool            { return true }
func (c *histCache) Mark()                           {}
func (c *histCache) Forget(int)                      {}
func (c *histCache) Tensors() []engine.Tensor        { return nil }
func (c *histCache) Carry() []engine.Tensor          { return nil }
func (c *histCache) SetCarry([]engine.Tensor)        {}
func (c *histCache) Settle(engine.StepReplayer, int) {}

// MarkWithin and MarkToHostAt make the history a qwen.PassMarker, as every
// other cache of the model is: a prompt's end mark is then kept inside its
// one forward. Without them the prompt's last token was a forward of its
// own, not recorded: 22 ms of a 1,149-token prompt's 155 on an RTX 5090.
// The history needs no mark: it is cut to any length.
func (c *histCache) MarkWithin(int)                   {}
func (c *histCache) MarkToHostAt(engine.Backend, int) {}

func (c *histCache) Truncate(_ engine.Backend, n int) {
	if n < len(c.toks) {
		c.toks = c.toks[:max(n, 0)]
	}
}

// Fork is the tokens up to n as a cache of their own (qwen.Forker).
func (c *histCache) Fork(_ engine.Backend, n int) (qwen.LayerCache, bool) {
	if n > len(c.toks) {
		return nil, false
	}
	return &histCache{toks: append([]int32(nil), c.toks[:n]...), eos: c.eos}, true
}

// before is the k tokens before position pos, end of sequence where the
// conversation has none.
func (c *histCache) before(pos, k int) []int32 {
	out := make([]int32, k)
	for i := range out {
		if p := pos - k + i; p >= 0 && p < len(c.toks) {
			out[i] = c.toks[p]
		} else {
			out[i] = c.eos
		}
	}
	return out
}

// put sets the tokens from position pos on: what was there goes. A row
// held by a batched step is given its token again at the same position.
func (c *histCache) put(pos int, toks []int32) {
	for len(c.toks) < pos {
		c.toks = append(c.toks, c.eos)
	}
	c.toks = append(c.toks[:pos], toks...)
}
