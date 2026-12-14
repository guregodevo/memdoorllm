package inkling2

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"

	"github.com/guregodevo/memdoorllm/engine"
)

// ctx is what every part of a forward pass needs: the backend, its extra
// operations, the dtype the residual stream is kept in and a few constants.
type ctx struct {
	engine.Backend
	lastRing int // the last fitted ring's room (fitRing)
	ops      engine.LoopOps
	rel      engine.RelAttention // nil on a backend without it
	rows     engine.RelRows      // nil on a backend that does not pool a batch's rows
	// scaled applies each expert's own scale in the expert matmul; nil on a
	// backend without it.
	scaled engine.ScaledExperts
	dtype  engine.DType
	one    engine.Tensor // [1] float32
	ones   map[int]engine.Tensor

	experts *expertCache // nil when the experts are resident

	// stacks holds, for one forward pass, the block outputs already put
	// side by side for a depth attention: each mix adds its own state to a
	// stack the mixes before it built.
	stacks map[stackKey]engine.Tensor

	// lens is, for one forward of several conversations' prompts padded to
	// the longest (PrefillRows), each conversation's own length: its
	// caches keep its tokens and not the padding. Nil otherwise.
	lens []int

	// on is set for a forward read on a batch's cells (BatchDecoder.ReadOn):
	// the conversations are rows parked there, and stay.
	on *readOn
}

// rowLen is conversation j's own length in a forward of n tokens a row.
func (c *ctx) rowLen(j, n int) int {
	if c.lens == nil {
		return n
	}
	return c.lens[j]
}

// stackKey names a run of block outputs by its ends and its length.
type stackKey struct {
	first, last engine.Tensor
	n           int
}

// stack is blocks side by side, [1, L, len(blocks), D], oldest first.
func (c *ctx) stack(blocks []engine.Tensor) engine.Tensor {
	n := len(blocks)
	key := stackKey{blocks[0], blocks[n-1], n}
	if s, ok := c.stacks[key]; ok {
		return s
	}
	s := c.ExpandDims(blocks[n-1], 2)
	if n > 1 {
		s = c.Concat(c.stack(blocks[:n-1]), s, 2)
	}
	if c.stacks == nil {
		c.stacks = map[stackKey]engine.Tensor{}
	}
	c.stacks[key] = s
	return s
}

func (c *ctx) f32(x engine.Tensor) engine.Tensor   { return c.Cast(x, engine.F32) }
func (c *ctx) model(x engine.Tensor) engine.Tensor { return c.Cast(x, c.dtype) }

// sumLast sums over the last axis, which stays with size 1.
func (c *ctx) sumLast(x engine.Tensor) engine.Tensor {
	last := len(x.Shape()) - 1
	return c.ExpandDims(c.ScalarMul(c.Mean(x, last), float32(x.Shape()[last])), last)
}

// rms is RMS normalization with no weight, in float32.
func (c *ctx) rms(x engine.Tensor, eps float32) engine.Tensor {
	if c.rel != nil {
		return c.rel.RMS(x, eps)
	}
	s := x.Shape()
	return c.RMSNorm(x, c.ones[s[len(s)-1]], eps)
}

// defaultEps is the reference's epsilon where it does not pass the config's.
const defaultEps = 1e-6

// l2clip scales x (by scale when set) and shrinks each row whose L2 norm
// over the last axis is above threshold down to it. Float32 in and out.
func (c *ctx) l2clip(x, scale engine.Tensor, threshold float32) engine.Tensor {
	s := c.f32(x)
	if scale != nil {
		s = c.Mul(s, scale)
	}
	if c.rel != nil {
		return c.rel.L2Clip(s, threshold)
	}
	norm := c.ops.Sqrt(c.sumLast(c.Mul(s, s)))
	limit := c.FromFloats([]float32{threshold}, 1)
	factor := c.ops.Minimum(c.ops.Div(limit, c.ScalarAdd(norm, 1e-6)), c.one)
	return c.Mul(s, factor)
}

// l2unit is l2clip divided by threshold, on a backend whose attention takes
// the threshold with its own scale.
func (c *ctx) l2unit(x, scale engine.Tensor, threshold float32) engine.Tensor {
	s := c.f32(x)
	if scale != nil {
		s = c.Mul(s, scale)
	}
	return c.rel.L2Unit(s, threshold)
}

// pick takes row i of the queries axis of a depth attention output
// [1, L, Q, D] -> [1, L, D].
func (c *ctx) pick(x engine.Tensor, i int) engine.Tensor {
	s := x.Shape()
	if vs, ok := c.Backend.(engine.ViewSlicer); ok {
		if row := vs.SliceView(x, 2, i, i+1); row != nil {
			return c.Reshape(row, s[0], s[1], s[3])
		}
	}
	return c.Reshape(c.Slice(x, 2, i, i+1), s[0], s[1], s[3])
}

// depthAttention mixes the block outputs so far with the current state,
// once per query: a softmax over the states of each position, scored by
// the query. states are [1, L, D] float32, queryT is [D, Q]; the result is
// [1, L, Q, D].
func (c *ctx) depthAttention(blocks []engine.Tensor, current, queryT engine.Tensor) engine.Tensor {
	stacked := c.ExpandDims(current, 2)
	if len(blocks) > 0 {
		stacked = c.Concat(c.stack(blocks), stacked, 2)
	}
	if c.rel != nil {
		if out := c.rel.DepthMix(stacked, queryT); out != nil {
			return out
		}
	}
	dims := current.Shape()[2]
	scores := c.ScalarMul(c.MatMul(stacked, queryT), float32(1/math.Sqrt(float64(dims))))
	weights := c.Softmax(scores, 2)
	return c.MatMul(c.Transpose(weights, 0, 1, 3, 2), stacked)
}

// depthAttentionRMS is depthAttention(blocks, rms(x), queryT), the norm in
// the backend's fused depth mix where it has one.
func (c *ctx) depthAttentionRMS(blocks []engine.Tensor, x, queryT engine.Tensor) engine.Tensor {
	if c.rel != nil && len(blocks) > 0 {
		if out := c.rel.DepthMixRMS(c.stack(blocks), x, defaultEps, queryT); out != nil {
			return out
		}
	}
	return c.depthAttention(blocks, c.rms(x, defaultEps), queryT)
}

// shortConv is the static short convolution: a causal depthwise filter over
// the last kernel inputs, added to the input. x is [1, L, C] in the model
// dtype, w [C, K, 1]; the last K-1 inputs of the steps before are slot's
// tail in cache, which is slid on to this forward's.
func (c *ctx) shortConv(x, w engine.Tensor, cache *VisitCache, slot int) engine.Tensor {
	return c.shortConvOf(x, w, cache, slot, x.Shape()[1])
}

// shortConvOf is shortConv of a row whose first l tokens are the
// conversation's and the rest padding (PrefillRows): the cache's tail is
// the conversation's.
func (c *ctx) shortConvOf(x, w engine.Tensor, cache *VisitCache, slot, l int) engine.Tensor {
	k := w.Shape()[1]
	if window := c.tapWindow(x, cache.Conv[slot]); window != nil {
		if out := c.rel.ConvTaps(window, w); out != nil {
			cache.Conv[slot] = window
			return c.model(out)
		}
	}
	window := c.convWindow(x, cache.tail(c, slot), k)
	out := c.f32(c.Conv1dDepthwise(c.model(window), w))
	out = c.ScalarMul(c.Add(out, c.f32(x)), float32(1/math.Sqrt(float64(k+1))))
	if l < x.Shape()[1] {
		window = c.Slice(window, 1, 0, window.Shape()[1]-(x.Shape()[1]-l))
	}
	cache.slide(c, slot, window, k)
	return c.model(out)
}

// tapWindow is one token's convolution input per channel, [1, C, K] with
// the newest last, on a backend that keeps the last window so
// (engine.RelAttention): the token is shifted into it. Nil for more than
// one token, at the first one, and on any other backend.
func (c *ctx) tapWindow(x, last engine.Tensor) engine.Tensor {
	if c.rel == nil || x.Shape()[1] != 1 || last == nil {
		return nil
	}
	return c.rel.ShiftIn(last, c.f32(x))
}

func (c *ctx) convWindow(x, tail engine.Tensor, k int) engine.Tensor {
	if tail == nil {
		ch := x.Shape()[2]
		tail = zeros(c, 1, k-1, ch)
	}
	return c.Concat(tail, c.f32(x), 1)
}

// row is conversation j's part of x [1, L, ...] in a forward of rows
// conversations: all of x for one conversation, else its L/rows tokens
// (one in a decode step, a prompt's in a forward of several prompts).
func (c *ctx) row(x engine.Tensor, j, rows int) engine.Tensor {
	if rows == 1 {
		return x
	}
	n := x.Shape()[1] / rows
	return c.Slice(x, 1, j*n, (j+1)*n)
}

// toCache is keys or values [1, L, G, D] in the cache's order [1, G, L,
// D]: in f16 by one copy where the cache keeps f16 (c.rel, whose update
// casts them) and the backend transposes and casts together
// (engine.TransposeCaster); else transposed, cast by the update.
func (c *ctx) toCache(x engine.Tensor) engine.Tensor {
	if c.rel != nil {
		if tc, ok := c.Backend.(engine.TransposeCaster); ok {
			if t := tc.TransposeCast(x, engine.F16, 0, 2, 1, 3); t != nil {
				return t
			}
		}
	}
	return c.Transpose(x, 0, 2, 1, 3)
}

// cut is Slice of axis from..to, a strided view where the backend makes
// one (engine.ViewSlicer) for readers that take strides (the norms, the
// gate mix); else the copy.
func (c *ctx) cut(x engine.Tensor, axis, from, to int) engine.Tensor {
	if vs, ok := c.Backend.(engine.ViewSlicer); ok {
		if v := vs.SliceView(x, axis, from, to); v != nil {
			return v
		}
	}
	return c.Slice(x, axis, from, to)
}

// joinRows puts the conversations' parts back side by side on the token
// axis, in order.
func (c *ctx) joinRows(parts []engine.Tensor) engine.Tensor {
	out := parts[0]
	for _, p := range parts[1:] {
		out = c.Concat(out, p, 1)
	}
	return out
}

// shortConvRows is shortConv for a forward of several conversations, x
// [1, B, C] holding one token of each and caches their caches: each token
// is filtered with its own conversation's tail. One cache is shortConv.
func (c *ctx) shortConvRows(x, w engine.Tensor, caches []*VisitCache, slot int) engine.Tensor {
	if rb, vr := pooledRows(caches); vr != nil {
		return c.shortConvPool(rb, vr, x, w, slot)
	}
	if len(caches) == 1 {
		return c.shortConv(x, w, caches[0], slot)
	}
	if out := c.shortConvFresh(x, w, caches, slot); out != nil {
		return out
	}
	parts := make([]engine.Tensor, len(caches))
	n := x.Shape()[1] / len(caches)
	for j, cache := range caches {
		parts[j] = c.shortConvOf(c.row(x, j, len(caches)), w, cache, slot, c.rowLen(j, n))
	}
	return c.joinRows(parts)
}

// shortConvRowsPlus is shortConvRows in float32 with plus [1, L, C], when
// it is not nil, added to it: the residual a layer adds after each of its
// convolutions. A prompt's is one operation where the backend has it
// (convAdd).
func (c *ctx) shortConvRowsPlus(x, w engine.Tensor, caches []*VisitCache, slot int, plus engine.Tensor) engine.Tensor {
	if out := c.convAdd(x, w, caches, slot, plus); out != nil {
		return out
	}
	if out := c.shortConvPoolPlus(x, w, caches, slot, plus); out != nil {
		return out
	}
	out := c.f32(c.shortConvRows(x, w, caches, slot))
	if plus != nil {
		out = c.Add(plus, out)
	}
	return out
}

// convAdd is shortConvRowsPlus for a prompt, of one conversation or of
// several with no tail yet, on a backend that convolves, adds and scales
// in one operation (engine.RelAttention's ConvAdd): the same values, in
// one pass over the prompt's activations where there were five. The
// caches keep their windows as shortConv and shortConvFresh keep them. Nil
// otherwise: one token, rows of a pool, a backend without the operation.
func (c *ctx) convAdd(x, w engine.Tensor, caches []*VisitCache, slot int, plus engine.Tensor) engine.Tensor {
	if c.rel == nil {
		return nil
	}
	if _, vr := pooledRows(caches); vr != nil {
		return nil
	}
	B := len(caches)
	L, ch, k := x.Shape()[1], x.Shape()[2], w.Shape()[1]
	n := L / B
	if n < 2 {
		return nil
	}
	scale := float32(1 / math.Sqrt(float64(k+1)))
	x32 := c.f32(x)
	if B == 1 {
		tail := caches[0].tail(c, slot)
		out := c.rel.ConvAdd(x32, w, tail, plus, L, scale)
		if out != nil {
			caches[0].slide(c, slot, c.convWindow(x, tail, k), k)
		}
		return out
	}
	for _, cache := range caches {
		if cache.Conv[slot] != nil {
			return nil
		}
	}
	out := c.rel.ConvAdd(x32, w, nil, plus, n, scale)
	if out == nil {
		return nil
	}
	c.slideFresh(caches, slot, c.Concat(zeros(c, B, k-1, ch), c.Reshape(x32, B, n, ch), 1), n, k)
	return out
}

// shortConvFresh is shortConvRows for the prompts of several conversations,
// fresh or going on (each row filtered after its own conversation's tail),
// none of which has a tail yet, x [1, B*n, C] with n > 1: one convolution
// over [B, kernel-1+n, C], each row's tail zeros, then each cache's tail
// taken from its row. Nil otherwise.
func (c *ctx) shortConvFresh(x, w engine.Tensor, caches []*VisitCache, slot int) engine.Tensor {
	B := len(caches)
	L, ch := x.Shape()[1], x.Shape()[2]
	n, k := L/B, w.Shape()[1]
	if B < 2 || n < 2 {
		return nil
	}
	xb := c.Reshape(c.f32(x), B, n, ch)
	window := c.Concat(c.tails(caches, slot, k, ch), xb, 1)
	out := c.f32(c.Conv1dDepthwise(c.model(window), w))
	out = c.ScalarMul(c.Add(out, xb), float32(1/math.Sqrt(float64(k+1))))
	c.slideFresh(caches, slot, window, n, k)
	return c.model(c.Reshape(out, 1, L, ch))
}

// tails is the convolution tails of the conversations of a forward, one
// row each [B, k-1, ch]: zeros for a conversation at its start, and all
// zeros as one tensor when every one is.
func (c *ctx) tails(caches []*VisitCache, slot, k, ch int) engine.Tensor {
	fresh := true
	for _, cache := range caches {
		fresh = fresh && cache.Conv[slot] == nil
	}
	if fresh {
		return zeros(c, len(caches), k-1, ch)
	}
	var out engine.Tensor
	for _, cache := range caches {
		t := cache.tail(c, slot)
		if t == nil {
			t = zeros(c, 1, k-1, ch)
		}
		if out == nil {
			out = t
		} else {
			out = c.Concat(out, t, 0)
		}
	}
	return out
}

// freshTails is MEMDOORLLM_INKLING_FRESH_TAILS=1: the convolution tails of
// prompts read together are made for every row at once (slideFresh).
func freshTails() bool { return envvar.Getenv("MEMDOORLLM_INKLING_FRESH_TAILS") == "1" }

// slideFresh is slide for each of the conversations of a forward of fresh
// prompts, window [B, k-1+n, ch] their inputs after k-1 zeros. A row's
// tail is its last k-1 inputs, as the cache keeps them (kept): made a row
// at a time that is a fill, a transposed copy and a concat for each row,
// each convolution, each visit, 12,000 kernels of a few values for 14
// prompts (finding 245). With freshTails the rows of one length get theirs
// from one tensor of every row's, three kernels a length, and each cache
// keeps its row of it.
func (c *ctx) slideFresh(caches []*VisitCache, slot int, window engine.Tensor, n, k int) {
	B, ch := len(caches), window.Shape()[2]
	byLen := map[int]engine.Tensor{}
	if freshTails() && caches[0].rel != nil {
		lens := map[int]int{}
		for j := range caches {
			lens[c.rowLen(j, n)]++
		}
		if len(lens) > 1 && gatherTails() {
			all := c.gatheredTails(caches, window, n, k)
			c.keepTails(caches, slot, window, n, k, func(int) engine.Tensor { return all })
			return
		}
		if len(lens) < B {
			for l := range lens {
				tails := c.Slice(window, 1, l, l+k-1) // [B, k-1, ch]
				byLen[l] = c.Concat(zeros(c, B, ch, 1), c.Transpose(tails, 0, 2, 1), 2)
			}
		}
	}
	if len(byLen) > 0 {
		c.keepTails(caches, slot, window, n, k, func(l int) engine.Tensor { return byLen[l] })
		return
	}
	for j, cache := range caches {
		l := c.rowLen(j, n)
		cache.slide(c, slot, c.Slice(c.Slice(window, 0, j, j+1), 1, 0, k-1+l), k)
	}
}

// gatherTails (MEMDOORLLM_INKLING_GATHER_TAILS, on by default) has rows of
// different lengths read together take their tails from one gather of every
// row's last kernel-1 inputs: continuations of conversations read in place
// differ in length, and a row at a time is six operations a row, convolution
// and visit, two thirds of such a read's (finding 323).
func gatherTails() bool { return envvar.Getenv("MEMDOORLLM_INKLING_GATHER_TAILS") != "0" }

// gatheredTails is every row's tail as the cache keeps it, [B, ch, k]: row
// j's last k-1 inputs of window [B, k-1+n, ch], gathered in one operation.
func (c *ctx) gatheredTails(caches []*VisitCache, window engine.Tensor, n, k int) engine.Tensor {
	B, ch, w := len(caches), window.Shape()[2], window.Shape()[1]
	idx := make([]int32, 0, B*(k-1))
	for j := range caches {
		l := c.rowLen(j, n)
		for t := l; t < l+k-1; t++ {
			idx = append(idx, int32(j*w+t))
		}
	}
	tails := c.Reshape(c.TakeAxis(c.Reshape(window, B*w, ch), c.FromInt32(idx, len(idx)), 0), B, k-1, ch)
	return c.Concat(zeros(c, B, ch, 1), c.Transpose(tails, 0, 2, 1), 2)
}

// keepTails gives each cache its row of the tails all(l) of its length l, and
// the window of a forward it keeps whole.
func (c *ctx) keepTails(caches []*VisitCache, slot int, window engine.Tensor, n, k int, all func(int) engine.Tensor) {
	for j, cache := range caches {
		l := c.rowLen(j, n)
		if cache.last != nil && !cache.last.light {
			cache.last.windows[slot], cache.last.tail = c.Slice(c.Slice(window, 0, j, j+1), 1, 0, k-1+l), k-1
		}
		cache.Conv[slot] = c.Slice(all(l), 0, j, j+1)
	}
}

// EmbedRows looks the embedding's rows up on the device where the backend
// does (engine.EmbedRower). The wrapper hid the backend's: a recorded step
// had its embedding filled by the host at each run, which a step launched
// ahead cannot wait for.
func (c *ctx) EmbedRows(w, scales, biases, ids engine.Tensor, groupSize, bits int) engine.Tensor {
	if er, ok := c.Backend.(engine.EmbedRower); ok {
		return er.EmbedRows(w, scales, biases, ids, groupSize, bits)
	}
	return nil
}
