package qwen35

import (
	"fmt"
	"math"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Compressed rows (blocks.Model.Rows, docs/deepseek-v41-flash.md): a rank
// attention past its window reads rows a source layer made of Ratio tokens
// each, the TopK an index layer picked for the query.
//
// A source layer keeps two caches of keys alone past the layers' caches
// (hyperStack.layout), a slot a token, so that they are cut, forked, lent
// and joined as every cache of keys is:
//
//   - its rows: the row of the tokens that end at the slot's. With two
//     tokens a row the first's slot holds its values until the second
//     comes;
//   - their index keys, and in the first's slot the scores its values are
//     weighed by.
//
// The picks are made on the host from the scores read back (as Qwen4's
// indexer past its budget, without a backend's own pick): a step that
// reads rows is computed as it comes, not recorded. The attention is the
// scores in f32 over the window's keys and every row under a mask, the
// layer's sink a column of the softmax: right on every backend, and a
// prompt's scores grow with its context (the step to take before the real
// build reads long prompts).

// Rows is a rank attention's compressed rows: what it makes, picks and
// reads.
type Rows struct {
	Dims  blocks.RowDims
	Ratio int
	// layer is the attention's own, from the layer whose rows it reads,
	// pickFrom the one whose picks.
	layer, from, pickFrom int
	// A source layer's: the values and their gate (two tokens a row), the
	// row's norm, and the index key's projection and norm.
	WKV, WGate *qwen.QuantLinear
	Norm       *qwen.RMSNorm
	WK         *qwen.QuantLinear
	KNorm      *qwen.RMSNorm
	// An index layer's: the queries from the attention's rank values, and
	// a weight a head from the layer's input.
	WQ, WProj *qwen.QuantLinear
	// keysWidth is the width of a source layer's slots of index keys
	// (blocks.Model.SlotWidths).
	keysWidth int
	pass      *rowPass
}

// rowPass is what the layers of one forward share: each source layer's
// slots and index keys after it ran ([1, 1, T, hd] and [1, 1, T, ≥IndexDim]),
// each index layer's picks (a query row's slots) and the candidate blocks
// of each query row, nil for none.
type rowPass struct {
	rows, keys map[int]engine.Tensor
	picks      map[int][][]int
	cand       []map[int]bool
}

// yarnFreqs are RoPE's divisors over dims values at base, stretched as
// YaRN does: a pair's angle is the position's over factor, but for the
// fastest pairs, which keep it, with a ramp between the pairs whose turn in
// context tokens is betaFast and betaSlow (ggml's rope_yarn, the values not
// scaled: llama.cpp cancels that for this model).
func yarnFreqs(dims int, d blocks.RowDims) []float32 {
	dim := func(beta float64) float64 {
		return float64(dims) * math.Log(float64(d.YarnContext)/(beta*2*math.Pi)) / (2 * math.Log(d.RopeBase))
	}
	low := float32(math.Max(0, math.Floor(dim(d.YarnBetaFast))))
	high := float32(math.Min(float64(dims-1), math.Ceil(dim(d.YarnBetaSlow))))
	out := make([]float32, dims/2)
	for i := range out {
		ramp := 1 - min(1, max(0, (float32(i)-low)/max(0.001, high-low)))
		stretch := (1-ramp)/float32(d.YarnFactor) + ramp
		out[i] = float32(math.Pow(d.RopeBase, float64(2*i)/float64(dims))) / stretch
	}
	return out
}

// loadRows loads layer i's compressed rows onto its rank attention a,
// whose rotation becomes the rows' own.
func loadRows(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, d blocks.Model, i int, a *Attention, pass *rowPass) error {
	l := d.Layers[i]
	if _, ok := b.(engine.LoopOps); !ok {
		return fmt.Errorf("%s: compressed rows on a backend with no Minimum (engine.LoopOps)", prefix+l.Mixer.Path)
	}
	r := &Rows{Dims: *d.Rows, Ratio: l.Ratio, layer: i, from: l.RowsFrom, pickFrom: l.PickFrom, pass: pass}
	_, r.keysWidth = d.SlotWidths(i)
	a.RopeBase = float32(d.Rows.RopeBase)
	a.RopeFreqs = b.FromFloats(yarnFreqs(a.RopeDims, *d.Rows), a.RopeDims/2)
	lin := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + name)
		return qwen.LoadQuantLinear(b, st, prefix+name, gs, bits, false)
	}
	var err error
	if l.RowsFrom == i {
		c, x := l.Compressor.Path, l.Indexer.Path
		if r.WKV, err = lin(c + ".wkv"); err != nil {
			return err
		}
		if l.Ratio > 1 {
			if r.WGate, err = lin(c + ".wgate"); err != nil {
				return err
			}
		}
		if r.Norm, err = qwen.LoadRMSNorm(b, st, prefix+c+".norm", cfg.RMSEps); err != nil {
			return err
		}
		if r.WK, err = lin(x + ".wk"); err != nil {
			return err
		}
		if r.KNorm, err = qwen.LoadRMSNorm(b, st, prefix+x+".k_norm", cfg.RMSEps); err != nil {
			return err
		}
	}
	if l.PickFrom == i {
		x := l.Indexer.Path
		if r.WQ, err = lin(x + ".wq_b"); err != nil {
			return err
		}
		if r.WProj, err = lin(x + ".weights_proj"); err != nil {
			return err
		}
	}
	a.rows = r
	return nil
}

// rotated is x [1, n, D], row i of position first+i·step, as keys are laid
// out and rotated: [1, 1, n, D].
func (r *Rows) rotated(b engine.Backend, a *Attention, x engine.Tensor, first, step int) engine.Tensor {
	n, D := x.Shape()[1], x.Shape()[2]
	x = b.Transpose(a.Rank.front(b, b.Reshape(x, 1, n, 1, D)), 0, 2, 1, 3)
	return b.RoPEFreqs(x, a.RopeDims, a.RopeTraditional, float32(step), first/step, a.RopeFreqs)
}

// make adds the slots of x's L tokens at offset to the layer's caches and
// returns them all: the rows [1, 1, T, hd] and their index keys. A row is
// its tokens' values (WKV of the input) added value by value, weighed by
// the softmax over the tokens of their scores (WGate), normed, and rotated
// at its first token; its index key is the row before rotation through WK,
// normed, rotated the same.
func (r *Rows) make(b engine.Backend, a *Attention, x engine.Tensor, rowsC, keysC *qwen.KVCache, offset, L int) (rows, keys engine.Tensor) {
	hd, id := a.HeadDim, r.Dims.IndexDim
	finish := func(comp engine.Tensor, first, step int) (engine.Tensor, engine.Tensor) {
		comp = r.Norm.Forward(b, comp)
		return r.rotated(b, a, comp, first, step), r.rotated(b, a, r.KNorm.Forward(b, r.WK.Forward(b, comp)), first, step)
	}
	kv := b.Cast(r.WKV.Forward(b, x), engine.F32) // [1, L, hd]
	var slots, aux engine.Tensor
	if r.Ratio == 1 {
		slots, aux = finish(kv, offset, 1)
	} else {
		sc := b.Cast(r.WGate.Forward(b, x), engine.F32)
		if _, ok := b.(engine.RawReader); ok {
			// As the caches keep them (f16), the token that waits and the
			// one that does not alike: a row is the same bits whether its
			// two tokens came in one forward or two.
			kv, sc = b.Cast(b.Cast(kv, engine.F16), engine.F32), b.Cast(b.Cast(sc, engine.F16), engine.F32)
		}
		odd := offset % 2
		if odd == 1 { // the token before waits in its slot
			kv = b.Concat(b.Reshape(b.Cast(rowsC.KeysIn(b, offset-1, offset), engine.F32), 1, 1, hd), kv, 1)
			sc = b.Concat(b.Reshape(b.Cast(keysC.KeysIn(b, offset-1, offset), engine.F32), 1, 1, hd), sc, 1)
		}
		n := L + odd
		np := n / 2
		join := func(t, part engine.Tensor) engine.Tensor {
			if t == nil {
				return part
			}
			return b.Concat(t, part, 2)
		}
		if np > 0 {
			pk := b.Reshape(b.Slice(kv, 1, 0, 2*np), np, 2, hd)
			ps := b.Reshape(b.Slice(sc, 1, 0, 2*np), np, 2, hd)
			// The softmax and the sum over a pair, the pair the last axis.
			w := b.Softmax(b.Transpose(ps, 0, 2, 1), 2)
			comp := b.ScalarMul(b.Mean(b.Mul(b.Transpose(pk, 0, 2, 1), w), 2), 2)
			made, key := finish(b.Reshape(comp, 1, np, hd), offset-odd, 2)
			if w := r.keysWidth; w > id {
				key = b.Concat(key, engine.Zeros(b, 1, 1, np, w-id), 3)
			}
			// A pair's slots: the first token's values and scores, then the row.
			pair := func(first, second engine.Tensor) engine.Tensor {
				t := b.Concat(b.Slice(first, 1, 0, 1), b.Reshape(b.Cast(second, engine.F32), np, 1, hd), 1)
				return b.Slice(b.Reshape(t, 1, 1, 2*np, hd), 2, odd, 2*np)
			}
			slots, aux = pair(pk, made), pair(ps, key)
		}
		if n%2 == 1 { // the last token waits for the next
			slots = join(slots, b.Reshape(b.Slice(kv, 1, n-1, n), 1, 1, 1, hd))
			aux = join(aux, b.Reshape(b.Slice(sc, 1, n-1, n), 1, 1, 1, hd))
		}
	}
	return rowsC.UpdateKeys(b, slots), keysC.UpdateKeys(b, aux)
}

// pick is, for each of the L queries at offset, the slots of the rows it
// reads: of the rows whose tokens it has all read, the TopK by score, a
// row's the sum over the index heads of relu(index query · index key) times
// the head's weight. qr is the attention's rank values [1, L, rank], keys
// the source's index keys. The candidate source keeps besides the
// CandBlocks blocks of CandBlock rows with the highest score in them, the
// newest row's always; an index layer after it picks among those blocks'
// rows alone.
func (r *Rows) pick(b engine.Backend, a *Attention, x, qr, keys engine.Tensor, offset, L int) [][]int {
	d := r.Dims
	IH, ID := d.IndexHeads, d.IndexDim
	T := keys.Shape()[2]
	iq := b.Reshape(r.WQ.Forward(b, qr), 1, L, IH, ID)
	iq = a.rope(b, b.Transpose(a.Rank.front(b, iq), 0, 2, 1, 3), offset) // [1, IH, L, ID]
	iw := b.ScalarMul(b.Cast(r.WProj.Forward(b, x), engine.F32), float32(1/math.Sqrt(float64(IH*ID))))
	kt := b.Transpose(b.Reshape(b.Cast(b.Slice(keys, 3, 0, ID), engine.F32), 1, T, ID), 0, 2, 1)
	s := b.MatMul(b.Reshape(b.Cast(iq, engine.F32), 1, IH*L, ID), kt) // [1, IH·L, T]
	s = relu(b, b.(engine.LoopOps), s)
	s = b.Mul(b.Reshape(s, IH, L, T), b.Reshape(b.Transpose(iw, 2, 1, 0), IH, L, 1))
	scores := b.Floats(b.ScalarMul(b.Mean(s, 0), float32(IH))) // [L, T]

	p := r.pass
	if d.CandFrom == r.layer {
		p.cand = make([]map[int]bool, L)
	}
	inf := float32(math.Inf(-1))
	bs := d.CandBlock
	out := make([][]int, L)
	for i := range out {
		n := (offset + i + 1) / r.Ratio
		if n == 0 {
			continue
		}
		sc := make([]float32, n)
		for j := range sc {
			sc[j] = scores[i*T+j*r.Ratio+r.Ratio-1]
		}
		switch {
		case d.CandFrom == r.layer:
			best := make([]float32, (n+bs-1)/bs)
			for j := range best {
				best[j] = inf
			}
			for j, v := range sc {
				best[j/bs] = max(best[j/bs], v)
			}
			best[(n-1)/bs] += 1e30
			p.cand[i] = map[int]bool{}
			for _, blk := range engine.HostTopK(best, min(d.CandBlocks, len(best))) {
				p.cand[i][blk] = true
			}
		case d.CandFrom >= 0 && d.CandFrom < r.layer && i < len(p.cand) && p.cand[i] != nil:
			for j := range sc {
				if !p.cand[i][j/bs] {
					sc[j] = inf
				}
			}
		}
		for _, j := range engine.HostTopK(sc, min(d.TopK, n)) {
			out[i] = append(out[i], j*r.Ratio+r.Ratio-1)
		}
	}
	return out
}

// forwardRows is Forward for a layer that reads compressed rows: x
// [1, L, hidden] at offset on the layer's cache, and for a source layer its
// rows' and index keys' caches. Each query reads its window and the rows
// picked for it in one softmax, the layer's sink a share of it.
func (a *Attention) forwardRows(b engine.Backend, x engine.Tensor, cache, rowsC, keysC *qwen.KVCache, offset int) engine.Tensor {
	r, p := a.rows, a.rows.pass
	L, H, hd := x.Shape()[1], a.NHeads, a.HeadDim
	q, k, qr := a.Rank.projectRank(b, x, L, H, hd)
	q = a.rope(b, b.Transpose(q, 0, 2, 1, 3), offset)
	k = a.rope(b, b.Transpose(k, 0, 2, 1, 3), offset)
	keep := 0
	if L > 1 {
		keep = L + a.Window - 1
	}
	k, _ = cache.UpdateLast(b, k, k, keep)
	if r.WKV != nil {
		p.rows[r.layer], p.keys[r.layer] = r.make(b, a, x, rowsC, keysC, offset, L)
	}
	if r.WQ != nil {
		p.picks[r.layer] = r.pick(b, a, x, qr, p.keys[r.from], offset, L)
	}
	rows, picks := p.rows[r.from], p.picks[r.pickFrom]

	// The keys are the window's, then every slot; the mask leaves a query
	// its window and its picks.
	Tk, Tr := k.Shape()[2], rows.Shape()[2]
	T := Tk + Tr
	inf := float32(math.Inf(-1))
	mask := make([]float32, L*T)
	for i := range mask {
		mask[i] = inf
	}
	for i := 0; i < L; i++ {
		at := Tk - L + i // the query's own key
		for t := max(0, at-a.Window+1); t <= at; t++ {
			mask[i*T+t] = 0
		}
		for _, s := range picks[i] {
			mask[i*T+Tk+s] = 0
		}
	}
	dt := engine.F32
	rr, hasDT := b.(engine.RawReader)
	if hasDT {
		dt = rr.DTypeOf(q)
	}
	keys := b.Reshape(b.Concat(b.Cast(k, engine.F32), b.Cast(rows, engine.F32), 2), 1, T, hd)
	scores := b.ScalarMul(b.MatMul(b.Reshape(b.Cast(q, engine.F32), 1, H*L, hd), b.Transpose(keys, 0, 2, 1)), a.Scale)
	scores = b.Add(b.Reshape(scores, H, L, T), b.FromFloats(mask, L, T))
	sink := b.Add(engine.Zeros(b, H, L, 1), b.Reshape(a.Sinks, H, 1, 1))
	w := b.Slice(b.Softmax(b.Concat(sink, scores, 2), 2), 2, 1, T+1)
	out := b.Reshape(b.MatMul(b.Reshape(w, 1, H*L, T), keys), 1, H, L, hd)
	if hasDT {
		out = b.Cast(out, dt)
	}
	out = b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, L, H*hd)
	if AttnSeen != nil {
		AttnSeen(q, k, k, out)
	}
	return a.Rank.out(b, a, out, positions(offset, L))
}
