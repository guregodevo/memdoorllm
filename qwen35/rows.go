package qwen35

import (
	"fmt"
	"math"
	"sync/atomic"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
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
// The picks are made on the device where the backend picks blocks
// (engine.BlockPicker: ggml's top-k and its mask of the picks), no score
// read back; else on the host from the scores read back, as Qwen4's
// indexer without a backend's pick, and such a step is computed as it
// comes, not recorded. The attention is the scores in f32 over the
// window's keys and every row under a mask, the layer's sink a column of
// the softmax: right on every backend, and a prompt's scores grow with its
// context (the step to take before the real build reads long prompts).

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
// each index layer's picks as a mask of the slots [L, T], 0 where a query
// reads and -Inf, and the candidate blocks of each query: on the host a set
// a query row, nil for none; on the device candMask [L, rows], 0 for a row
// in them and -1e30.
type rowPass struct {
	rows, keys map[int]engine.Tensor
	picks      map[int]engine.Tensor
	// windows are the window's masks made in this pass, by their queries,
	// keys, padding and window: the layers of a chunk read the same one
	// (windowMask).
	windows map[[5]int]engine.Tensor
	// last is the layer that asked for a window's mask last: a layer at
	// or before it begins another forward, whose masks are its own.
	last int
	// place is each layer's device, nil for one (Model.place): a mask is
	// shared by the layers of a device.
	place    []int
	cand     []map[int]bool
	candMask engine.Tensor
}

// HostRowPicks makes every pick of rows on the host from the scores read
// back, on a backend that picks on the device too. Between equal scores the
// host takes what llama.cpp on a CPU takes (engine.HostTopK) and a device's
// top-k takes any: the tiny fixture with 2 index heads has such scores (a
// row no head matches scores exactly 0) and is held with this set.
var HostRowPicks bool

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
	// The products of the layer's input are one product, and those of the
	// queries' rank another (qwen.JoinLinears): each part reads its columns.
	if rk := a.Rank; rk != nil {
		names, parts := []string{rk.prefix + ".wq_a", rk.prefix + ".wkv"}, []*qwen.QuantLinear{rk.QA, rk.KV}
		if r.WKV != nil {
			names, parts = append(names, prefix+l.Compressor.Path+".wkv"), append(parts, r.WKV)
		}
		if r.WGate != nil {
			names, parts = append(names, prefix+l.Compressor.Path+".wgate"), append(parts, r.WGate)
		}
		if r.WProj != nil {
			names, parts = append(names, prefix+l.Indexer.Path+".weights_proj"), append(parts, r.WProj)
		}
		if _, err := qwen.JoinLinears(b, st, names, parts); err != nil {
			return err
		}
		if r.WQ != nil {
			if _, err := qwen.JoinLinears(b, st, []string{rk.prefix + ".wq_b", prefix + l.Indexer.Path + ".wq_b"}, []*qwen.QuantLinear{rk.QB, r.WQ}); err != nil {
				return err
			}
		}
	}
	a.rows = r
	if l.PickFrom == i {
		_, op := b.(engine.IndexScorer)
		if can, ok := b.(engine.IndexScoresFor); ok {
			op = can.CanIndexScores(d.Rows.IndexHeads, d.Rows.IndexDim)
		}
		indexOpCard.Store(op)
	}
	if can, ok := b.(engine.MaskedAttentionFor); ok {
		rowsFlashCard.Store(rowsFlashOn && can.CanSDPAMasked(a.NHeads, 1, flashKeys, flashKeys, a.HeadDim))
	}
	return nil
}

// rotated is x [1, n, D], row i of position first+i·step, as keys are laid
// out and rotated: [1, 1, n, D].
func (r *Rows) rotated(b engine.Backend, a *Attention, x engine.Tensor, first, step int) engine.Tensor {
	n, D := x.Shape()[1], x.Shape()[2]
	x = b.Transpose(a.Rank.front(b, b.Reshape(x, 1, n, 1, D)), 0, 2, 1, 3)
	rope := func() engine.Tensor {
		return b.RoPEFreqs(x, a.RopeDims, a.RopeTraditional, float32(step), first/step, a.RopeFreqs)
	}
	if a.RopeLast {
		return a.within(b, x, false, rope)
	}
	return rope()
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

// pick is the mask [L, T] of the slots each of the L queries at offset
// reads, 0 and -Inf: of the rows whose tokens it has all read, the TopK by
// score, a row's the sum over the index heads of relu(index query · index
// key) times the head's weight. qr is the attention's rank values
// [1, L, rank], keys the source's index keys, a slot a token. The candidate
// source keeps besides the CandBlocks blocks of CandBlock rows with the
// highest score in them, the newest row's always; an index layer after it
// picks among those blocks' rows first.
func (r *Rows) pick(b engine.Backend, a *Attention, x, qr, keys engine.Tensor, offset, L int) engine.Tensor {
	d := r.Dims
	IH, ID := d.IndexHeads, d.IndexDim
	T := keys.Shape()[2]
	nb := T / r.Ratio // the rows made: row j is in slot j·Ratio+Ratio-1
	inf := float32(math.Inf(-1))
	if nb == 0 {
		m := make([]float32, L*T)
		for i := range m {
			m[i] = inf
		}
		return b.FromFloats(m, L, T)
	}
	iq := b.Reshape(r.WQ.Forward(b, qr), 1, L, IH, ID)
	iq = a.rope(b, b.Transpose(a.Rank.front(b, iq), 0, 2, 1, 3), offset) // [1, IH, L, ID]
	iw := b.ScalarMul(b.Cast(r.WProj.Forward(b, x), engine.F32), float32(1/math.Sqrt(float64(IH*ID))))
	rk := b.Reshape(b.Slice(b.Slice(keys, 3, 0, ID), 2, 0, nb*r.Ratio), nb, r.Ratio, ID)
	var s engine.Tensor
	if is, ok := b.(engine.IndexScorer); ok && indexOpOn {
		// One op, no score a head held (as llama.cpp's lightning indexer).
		s, _ = is.IndexScores(b.Reshape(b.Transpose(iq, 0, 2, 1, 3), L, IH, ID), b.Slice(rk, 1, r.Ratio-1, r.Ratio), iw)
	}
	if s == nil {
		kt := b.Transpose(b.Reshape(b.Cast(b.Slice(rk, 1, r.Ratio-1, r.Ratio), engine.F32), 1, nb, ID), 0, 2, 1)
		s = b.MatMul(b.Reshape(b.Cast(iq, engine.F32), 1, IH*L, ID), kt) // [1, IH·L, nb]
		s = relu(b, b.(engine.LoopOps), s)
		s = b.Mul(b.Reshape(s, IH, L, nb), b.Reshape(b.Transpose(iw, 2, 1, 0), IH, L, 1))
		s = b.Reshape(b.ScalarMul(b.Mean(s, 0), float32(IH)), L, nb)
	}
	var m engine.Tensor
	bp, picks := b.(engine.BlockPicker)
	_, pools := b.(engine.MaxPooler)
	if _, steps := b.(rowStepper); picks && pools && steps && !HostRowPicks {
		if a.rowsFlashFor(b, L) {
			// A mask of the rows alone, [L, nb], for rowsFlash: a row a
			// key, as llama.cpp's compressed keys, not a slot a token.
			ps, sv := r.picksOf(b, bp, s, positions(offset, L), nb)
			return bp.PickedMask(ps, sv, positions(offset, L), nb, 1)
		}
		m = r.pickOn(b, bp, s, offset, L, T, nb)
		if RowPicksSeen != nil {
			RowPicksSeen(r.layer, offset, m, r.pickHost(b, b.Floats(s), offset, L, T, nb))
		}
	} else {
		m = r.pickHost(b, b.Floats(s), offset, L, T, nb)
	}
	if RowPicked != nil {
		m = RowPicked(r.layer, offset, s, m)
	}
	return m
}

// RowPicked, when set (by a test), gets each pick, its layer, the first
// query's position, the rows' scores [L, rows] and the mask [L, T], and
// returns the mask the queries read by.
var RowPicked func(layer, offset int, scores, mask engine.Tensor) engine.Tensor

// RowPicksSeen, when set (by a test), gets each pick made on the device
// and the host's of the same scores: layer, the first query's position and
// the two masks [L, T].
var RowPicksSeen func(layer, offset int, device, host engine.Tensor)

// rowStepper is a backend whose host-made inputs of a batched step are
// filled from each run's offsets (engine.RelRows's StepRowFloats).
type rowStepper interface {
	StepRowFloats(offsets []int, f func(offsets []int) []float32, shape ...int) engine.Tensor
}

// pickOn is pick on the device from the rows' scores s [L, nb]: the
// backend's pick of blocks of Ratio tokens wholly in a query's past, which
// the rows are, and its mask of the picks' tokens, of which a row's slot is
// the last (the others, a waiting token's, are masked for every query). A
// row outside the candidate blocks scores 1e30 lower, under every row in
// them and still above one not made yet, which is never read.
func (r *Rows) pickOn(b engine.Backend, bp engine.BlockPicker, s engine.Tensor, offset, L, T, nb int) engine.Tensor {
	inf := float32(math.Inf(-1))
	pos := positions(offset, L)
	picks, sv := r.picksOf(b, bp, s, pos, nb)
	slot := make([]float32, T)
	for t := range slot {
		if t%r.Ratio != r.Ratio-1 {
			slot[t] = inf
		}
	}
	return b.Add(bp.PickedMask(picks, sv, pos, T, r.Ratio), b.FromFloats(slot, 1, T))
}

// picksOf is the picks [L, k] of L queries at pos from the rows' scores s
// [L, nb], and the scores they were picked by, -Inf for a row not made
// (engine.BlockPicker.PickBlocks), the candidate blocks kept or applied.
func (r *Rows) picksOf(b engine.Backend, bp engine.BlockPicker, s engine.Tensor, pos []int, nb int) (picks, sv engine.Tensor) {
	d, p := r.Dims, r.pass
	inf := float32(math.Inf(-1))
	L := len(pos)
	if d.CandFrom >= 0 && d.CandFrom < r.layer && p.candMask != nil {
		s = b.Add(s, p.candMask)
	}
	picks, sv = bp.PickBlocks(s, pos, r.Ratio, d.TopK)
	if d.CandFrom == r.layer {
		// The blocks' best scores, the newest row's block first of all,
		// and the CandBlocks highest as a mask of their rows.
		bs := d.CandBlock
		nblk := (nb + bs - 1) / bs
		x := sv
		if pad := nblk*bs - nb; pad > 0 {
			low := make([]float32, L*pad)
			for i := range low {
				low[i] = inf
			}
			x = b.Concat(x, b.FromFloats(low, L, pad), 1)
		}
		best := b.(engine.MaxPooler).MaxPool(x, bs)
		ratio := r.Ratio
		pin := b.(rowStepper).StepRowFloats(pos, func(ps []int) []float32 {
			out := make([]float32, len(ps)*nblk)
			for l, q := range ps {
				if n := (q + 1) / ratio; n > 0 && (n-1)/bs < nblk {
					out[l*nblk+(n-1)/bs] = 1e30
				}
			}
			return out
		}, L, nblk)
		best = b.Add(best, pin)
		bpicks, bv := bp.PickBlocks(best, pos, 1, d.CandBlocks)
		bm := bp.PickedMask(bpicks, bv, pos, nblk, 1)      // [L, nblk] of 0 and -Inf
		bm = b.ScalarMul(b.ScalarAdd(b.Exp(bm), -1), 1e30) // 0, and -1e30 for -Inf
		rows := b.Add(engine.Zeros(b, L, nblk, bs), b.Reshape(bm, L, nblk, 1))
		p.candMask = b.Slice(b.Reshape(rows, L, nblk*bs), 1, 0, nb)
	}
	return picks, sv
}

// pickHost is pick on the host from the rows' scores read back [L, nb].
func (r *Rows) pickHost(b engine.Backend, scores []float32, offset, L, T, nb int) engine.Tensor {
	d, p := r.Dims, r.pass
	if d.CandFrom == r.layer {
		p.cand = make([]map[int]bool, L)
	}
	inf := float32(math.Inf(-1))
	bs := d.CandBlock
	mask := make([]float32, L*T)
	for i := range mask {
		mask[i] = inf
	}
	for i := 0; i < L; i++ {
		n := (offset + i + 1) / r.Ratio
		if n == 0 {
			continue
		}
		sc := append([]float32(nil), scores[i*nb:i*nb+n]...)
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
			mask[i*T+j*r.Ratio+r.Ratio-1] = 0
		}
	}
	return b.FromFloats(mask, L, T)
}

// forwardRows is Forward for a layer that reads compressed rows: x
// [1, L, hidden] at offset on the layer's cache, and for a source layer its
// rows' and index keys' caches. Each query reads its window and the rows
// picked for it in one softmax, the layer's sink a share of it.
func (a *Attention) forwardRows(b engine.Backend, x engine.Tensor, cache, rowsC, keysC *qwen.KVCache, offset int) engine.Tensor {
	r, p := a.rows, a.rows.pass
	L, H, hd := x.Shape()[1], a.NHeads, a.HeadDim
	q, k, qr := a.Rank.projectRank(b, x, L, H, hd)
	// A chunk that takes rowsFlash keeps its queries as they lie, [1, L,
	// H, hd] (engine.TokenLayout): moved to the rotation's layout and to
	// the attention's and back, a 2,048-token chunk of DeepSeek V4.1 Flash
	// copied 52 GB (MEMDOORLLM_GGML_COPIES, 2027-01-01).
	tl, laid := b.(engine.TokenLayout)
	laid = laid && a.rowsFlashFor(b, L)
	if laid {
		q = a.ropeTokens(tl, q, offset, false)
	} else {
		q = a.rope(b, b.Transpose(q, 0, 2, 1, 3), offset)
	}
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
	dt := engine.F32
	rr, hasDT := b.(engine.RawReader)
	if hasDT {
		dt = rr.DTypeOf(q)
	}
	if a.rowsFlashFor(b, L) {
		// The window's keys alone: the cache gave every key it holds, and
		// a query reads none before its window (a 2,048-token chunk at
		// 30k tokens was given 30k keys and as many rows under a mask).
		if w := L + a.Window - 1; Tk > w {
			k, Tk = b.Slice(k, 2, Tk-w, Tk), w
		}
	}
	if out, ok := a.rowsFlash(b, q, k, rows, picks, L, Tk, Tr, laid); ok {
		if hasDT {
			out = b.Cast(out, dt)
		}
		if laid {
			out = b.Reshape(out, 1, L, H*hd)
		} else {
			out = b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, L, H*hd)
		}
		if AttnSeen != nil {
			qs := q
			if laid {
				qs = b.Transpose(q, 0, 2, 1, 3)
			}
			AttnSeen(qs, k, k, out)
		}
		return a.Rank.out(b, a, out, positions(offset, L))
	}
	mask := b.Concat(p.windowMask(b, r.layer, L, Tk, 0, a.Window), picks, 1)
	keys := b.Reshape(b.Concat(b.Cast(k, engine.F32), b.Cast(rows, engine.F32), 2), 1, T, hd)
	scores := b.ScalarMul(b.MatMul(b.Reshape(b.Cast(q, engine.F32), 1, H*L, hd), b.Transpose(keys, 0, 2, 1)), a.Scale)
	scores = b.Add(b.Reshape(scores, H, L, T), mask)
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

// rowsFlash is forwardRows' attention as one op that holds no scores
// (engine.MaskedAttention, ggml's flash attention with the layer's sinks),
// as llama.cpp builds it (deepseek4.cpp build_attn_mha): q [1, H, L, hd]
// over the window's keys k [1, 1, Tk, hd] then the rows [1, 1, Tr, hd],
// the values the keys, under mask [L, T] -> [1, H, L, hd]. Computed as
// scores, a concat with the sink and a softmax, a 1,024-token chunk at
// 12k tokens held four nodes of 3 GB, [T, L, 64] in f32, and a 26k prompt
// found no room on two 96 GB cards (2027-01-01). The keys are padded to
// the kernel's multiple, the padding masked. ok false where the backend
// has no such op for these shapes.
func (a *Attention) rowsFlash(b engine.Backend, q, k, rows, picks engine.Tensor, L, Tk, Tr int, laid bool) (engine.Tensor, bool) {
	if !a.rowsFlashFor(b, L) {
		return nil, false
	}
	ma, rr := b.(engine.MaskedAttention), b.(engine.RawReader)
	if nb := picks.Shape()[1]; nb != Tr {
		// The picks are of the rows alone (Rows.pick): the rows' own
		// slots are the keys, the last of each Ratio.
		ratio := a.rows.Ratio
		rows = b.Reshape(b.Slice(b.Reshape(b.Slice(rows, 2, 0, nb*ratio), nb, ratio, a.HeadDim), 1, ratio-1, ratio), 1, 1, nb, a.HeadDim)
		Tr = nb
	}
	pad := (flashKeys - (Tk+Tr)%flashKeys) % flashKeys
	// The padding first, masked in the window's part: the mask is joined
	// once (a join for the padding was a second [L, T]).
	if pad > 0 {
		k = b.Concat(b.Cast(engine.Zeros(b, 1, 1, pad, a.HeadDim), rr.DTypeOf(k)), k, 2)
	}
	keys := b.Concat(k, b.Cast(rows, rr.DTypeOf(k)), 2)
	mask := b.Concat(a.rows.pass.windowMask(b, a.rows.layer, L, Tk, pad, a.Window), picks, 1)
	defer a.sinks(b)()
	// The most keys a query reads: its window and its picks (llama.cpp's
	// n_kv_max). The kernel then reads only those where it pays.
	keep := min(a.Window, Tk) + min(a.rows.Dims.TopK, Tr)
	if laid {
		return b.(engine.TokenLayout).SDPAMaskedTokens(q, keys, keys, a.Scale, mask, keep)
	}
	return ma.SDPAMasked(q, keys, keys, a.Scale, mask, keep)
}

// windowMask is the window's part of a chunk's mask, [L, pad+Tk] of 0 and
// -Inf: after pad keys no query reads, query i of L, whose own key is the
// i-th of the last L of Tk, reads it and the window-1 before it. Made once
// a pass: each layer made its own on the host, 18 of 17 MiB a chunk of
// DeepSeek V4.1 Flash, 3.6 s of a 10,000-token prompt's 12.6 (Go's
// profile, 2027-01-01).
func (p *rowPass) windowMask(b engine.Backend, layer, L, Tk, pad, window int) engine.Tensor {
	if layer <= p.last {
		p.windows = nil
	}
	p.last = layer
	dev := 0
	if p.place != nil {
		dev = p.place[min(layer, len(p.place)-1)]
	}
	key := [5]int{L, Tk, pad, window, dev}
	if m, ok := p.windows[key]; ok {
		return m
	}
	inf := float32(math.Inf(-1))
	w := pad + Tk
	mask := make([]float32, L*w)
	for i := 0; i < L; i++ {
		row := mask[i*w : (i+1)*w]
		at := pad + Tk - L + i // the query's own key
		for t := range row {
			if t > at || t <= at-window || t < pad {
				row[t] = inf
			}
		}
	}
	m := b.FromFloats(mask, L, w)
	if p.windows == nil {
		p.windows = map[[5]int]engine.Tensor{}
	}
	p.windows[key] = m
	return m
}

// rowsFlashFor reports whether a chunk of L queries takes rowsFlash on b:
// its op is there for the layer's heads, whatever the keys (they are
// padded to its multiple).
func (a *Attention) rowsFlashFor(b engine.Backend, L int) bool {
	_, ma := b.(engine.MaskedAttention)
	_, rr := b.(engine.RawReader)
	can, ok := b.(engine.MaskedAttentionFor)
	return ma && rr && ok && rowsFlashOn && can.CanSDPAMasked(a.NHeads, 1, L, flashKeys, a.HeadDim)
}

// rowsFlashCard: the backend a model with compressed rows was loaded on
// has rowsFlash's op for its heads (Rank's load), so a prompt's plan
// counts no score a head (RowsPromptBytes). False until a model loads: a
// plan made without one counts the scores held.
var rowsFlashCard atomic.Bool

// indexOpCard: the backend a model that picks rows was loaded on takes its
// index scores as one op (engine.IndexScorer), so a plan counts a score a
// row; else a score an index head, as the three ops hold.
var indexOpCard atomic.Bool

// flashKeys is the multiple of keys ggml-cuda's flash kernel for heads 512
// wide takes (ggml flashHeads).
const flashKeys = 256

// indexOpOn is MEMDOORLLM_INDEX_OP, 0 for a prompt's index scores as a
// matmul, a relu and a product (Rows.pick).
var indexOpOn = envvar.Getenv("MEMDOORLLM_INDEX_OP") != "0"

// stepHalfKeys is MEMDOORLLM_STEP_HALF_KEYS=1: a step's rows attention
// gathers its window's keys and its picked rows in f16, as the pools hold
// them (engine.HalfSlotGatherer), in place of f32 gathers, a concat and a
// cast back to f16 for the one op (finding 494). The same values: a half
// widened and narrowed is itself. Opt-in until the tiny models' tests have
// run with it on a card, where the step's one op reads them.
var stepHalfKeys = envvar.Getenv("MEMDOORLLM_STEP_HALF_KEYS") == "1"

// SetStepHalfKeys turns stepHalfKeys on or off, for tests, and returns
// what it was.
func SetStepHalfKeys(on bool) bool { old := stepHalfKeys; stepHalfKeys = on; return old }

// stepFlashOn: a decode step's rows attention is one op where the backend
// has it (engine.StepAttention); MEMDOORLLM_STEP_FLASH=0 for the product,
// the softmax and the product.
var stepFlashOn = envvar.Getenv("MEMDOORLLM_STEP_FLASH") != "0"

// rowsFlashOn is MEMDOORLLM_ROWS_FLASH, 0 for the scores held (rowsFlash).
var rowsFlashOn = envvar.Getenv("MEMDOORLLM_ROWS_FLASH") != "0"

// A batched step (AGENTS.md rules 3 and 3a): B conversations' next tokens
// in one forward whose nodes do not grow with B, and no host-made value but
// a step's inputs filled from the rows' positions, so it is recorded and
// replayed. The window's keys, the rows and their index keys lie in pools,
// a slot a token; a row reads the window's keys and its picks by gathering
// those slots (engine.SlotGatherer), Window + TopK keys whatever the
// conversation's length, and attends over them in f32 with the sink.

// rowBatch is what the layers of one batched step share: each source
// layer's pools of rows and of index keys, each index layer's picks [B, k]
// and their mask [B, k], 0 for a pick to read and -Inf.
type rowBatch struct {
	rows, keys  map[int]engine.Pool
	picks, mask map[int]engine.Tensor
}

// RowsBatched reports whether a step of several conversations with
// compressed rows runs as one forward on b, recorded: a backend with pools,
// rotations at given positions, the pick of blocks and the gather of slots,
// and the picks not held to the host's.
func RowsBatched(b engine.Backend) bool {
	_, pools := b.(engine.KVPooler)
	_, rows := b.(engine.RowAttention)
	_, freqs := b.(engine.RowRoPEFreqs)
	_, picks := b.(engine.BlockPicker)
	_, maxes := b.(engine.MaxPooler)
	_, steps := b.(engine.RelRows)
	_, scores := b.(engine.StridedScorer)
	_, slots := b.(engine.SlotGatherer)
	return pools && rows && freqs && picks && maxes && steps && scores && slots && !HostRowPicks
}

// rotatedAt is x [1, B, D], row j at position pos[j] (ints [B]), as keys
// are laid out and rotated: [1, 1, B, D].
func (r *Rows) rotatedAt(b engine.Backend, a *Attention, x, pos engine.Tensor) engine.Tensor {
	n, D := x.Shape()[1], x.Shape()[2]
	x = b.Transpose(a.Rank.front(b, b.Reshape(x, 1, n, 1, D)), 0, 2, 1, 3)
	rope := func() engine.Tensor {
		return b.(engine.SlotGatherer).RoPEAtFreqs(x, a.RopeDims, a.RopeTraditional, 1.0, pos, a.RopeFreqs)
	}
	if a.RopeLast {
		return a.within(b, x, false, rope)
	}
	return rope()
}

// makeBatch is make for B conversations' next tokens x [1, B, hidden], row
// j at offsets[j]: each row's slot written in the pools. With two tokens a
// row every row computes the pair it would end with the slot before its
// own, and a step's input says which rows keep it: the rows at an odd
// position; the others write their values and scores to wait.
func (r *Rows) makeBatch(b engine.Backend, a *Attention, x engine.Tensor, rowsC, keysC []*qwen.KVCache, offsets []int) (rows, keys engine.Pool) {
	B, hd, id := len(offsets), a.HeadDim, r.Dims.IndexDim
	kp, st, sg := b.(engine.KVPooler), b.(engine.RelRows), b.(engine.SlotGatherer)
	rows, keys = poolOf(kp, rowsC, offsets, 0, 1, hd, 0), poolOf(kp, keysC, offsets, 0, 1, r.keysWidth, 0)
	ratio := r.Ratio
	first := st.StepRowInts(offsets, func(ps []int) []int32 {
		out := make([]int32, len(ps))
		for j, p := range ps {
			out[j] = int32(p) // a token that waits is not rotated: any position
			if p%ratio == ratio-1 {
				out[j] = int32(p - (ratio - 1)) // the row's first token
			}
		}
		return out
	}, B)
	finish := func(comp engine.Tensor) (engine.Tensor, engine.Tensor) {
		comp = r.Norm.Forward(b, comp)
		return r.rotatedAt(b, a, comp, first), r.rotatedAt(b, a, r.KNorm.Forward(b, r.WK.Forward(b, comp)), first)
	}
	kv := b.Cast(r.WKV.Forward(b, x), engine.F32) // [1, B, hd]
	var slots, aux engine.Tensor
	if ratio == 1 {
		slots, aux = finish(kv)
	} else {
		sc := b.Cast(r.WGate.Forward(b, x), engine.F32)
		if _, ok := b.(engine.RawReader); ok {
			kv, sc = b.Cast(b.Cast(kv, engine.F16), engine.F32), b.Cast(b.Cast(sc, engine.F16), engine.F32)
		}
		before := st.StepRowInts(offsets, func(ps []int) []int32 {
			out := make([]int32, len(ps))
			for j, p := range ps {
				out[j] = int32(max(p-1, 0))
			}
			return out
		}, B, 1)
		pk := b.Concat(sg.GatherSlots(rows.Tensors()[0], 1, 0, before), b.Reshape(kv, B, 1, hd), 1) // [B, 2, hd]
		ps := b.Concat(b.Slice(sg.GatherSlots(keys.Tensors()[0], 1, 0, before), 2, 0, hd), b.Reshape(sc, B, 1, hd), 1)
		w := b.Softmax(b.Transpose(ps, 0, 2, 1), 2)
		comp := b.ScalarMul(b.Mean(b.Mul(b.Transpose(pk, 0, 2, 1), w), 2), 2)
		made, key := finish(b.Reshape(comp, 1, B, hd))
		if w := r.keysWidth; w > id {
			key = b.Concat(key, engine.Zeros(b, 1, 1, B, w-id), 3)
		}
		ends := st.StepRowFloats(offsets, func(ps []int) []float32 {
			out := make([]float32, 2*len(ps))
			for j, p := range ps {
				out[j] = float32(p % 2)
				out[len(ps)+j] = float32(1 - p%2)
			}
			return out
		}, 2, 1, B, 1)
		yes, no := b.Slice(ends, 0, 0, 1), b.Slice(ends, 0, 1, 2)
		pick := func(made, waits engine.Tensor) engine.Tensor {
			return b.Add(b.Mul(b.Cast(made, engine.F32), yes), b.Mul(b.Reshape(waits, 1, 1, B, hd), no))
		}
		slots, aux = pick(made, kv), pick(key, sc)
	}
	rows.Append(b.Reshape(slots, B, 1, 1, hd), nil, offsets)
	keys.Append(b.Reshape(aux, B, 1, 1, r.keysWidth), nil, offsets)
	for j := range offsets {
		rowsC[j].Grow(offsets[j] + 1)
		keysC[j].Grow(offsets[j] + 1)
	}
	return rows, keys
}

// pickBatch is pick for B conversations' next tokens: each row's picks
// [B, k] of the rows in the pool keys, and their mask [B, k].
func (r *Rows) pickBatch(b engine.Backend, a *Attention, x, qr engine.Tensor, keys engine.Pool, offsets []int) (picks, mask engine.Tensor) {
	d := r.Dims
	B, IH, ID := len(offsets), d.IndexHeads, d.IndexDim
	nb := keys.Room() / r.Ratio
	iq := b.Reshape(r.WQ.Forward(b, qr), 1, B, IH, ID)
	if rr, ok := b.(engine.RowRoPE); ok && rowRoPE {
		// Rotated as they lie, a row then an index head (RoPERows).
		iq = b.Reshape(b.Cast(a.ropeRows(rr, a.Rank.front(b, iq), offsets), engine.F32), B, IH, ID)
	} else {
		iq = a.ropePositions(b.(engine.RowAttention), b.Transpose(a.Rank.front(b, iq), 0, 2, 1, 3), offsets) // [1, IH, B, ID]
		iq = b.Reshape(b.Transpose(b.Cast(iq, engine.F32), 2, 1, 0, 3), B, IH, ID)
	}
	iw := b.ScalarMul(b.Cast(r.WProj.Forward(b, x), engine.F32), float32(1/math.Sqrt(float64(IH*ID))))
	s := b.(engine.StridedScorer).StridedScores(iq, keys.Tensors()[0], r.Ratio, r.Ratio-1, nb) // [B, IH, nb]
	s = b.Mul(relu(b, b.(engine.LoopOps), s), b.Reshape(iw, B, IH, 1))
	s = b.Reshape(b.ScalarMul(b.Mean(b.Transpose(s, 1, 0, 2), 0), float32(IH)), B, nb)
	bp := b.(engine.BlockPicker)
	picks, sv := r.picksOf(b, bp, s, offsets, nb)
	// The picks' own cells of a mask of the rows: 0 for a row made, -Inf.
	mask = b.(engine.LoopOps).TakeAlong(bp.PickedMask(picks, sv, offsets, nb, 1), picks, 1)
	return picks, mask
}

// forwardRowsBatch is forwardRows for B conversations' next tokens x
// [1, B, hidden], row j at offsets[j], in one forward (the comment above):
// caches are the layer's own, rowsC and keysC a source layer's.
func (a *Attention) forwardRowsBatch(b engine.Backend, x engine.Tensor, caches, rowsC, keysC []*qwen.KVCache, offsets []int, p *rowBatch) engine.Tensor {
	r := a.rows
	B, H, hd, W := len(offsets), a.NHeads, a.HeadDim, a.Window
	ra, st, sg := b.(engine.RowAttention), b.(engine.RelRows), b.(engine.SlotGatherer)
	q, k, qr := a.Rank.projectRank(b, x, B, H, hd)
	var kk engine.Tensor
	if rr, ok := b.(engine.RowRoPE); ok && rowRoPE {
		// Rotated where the projection left them, [1, B, H, hd]: the
		// heads-first layout the attention names is a view of it, which
		// its op reads as it lies (Qwen4's lesson, RoPERows).
		q = b.Transpose(a.ropeRows(rr, q, offsets), 0, 2, 1, 3) // [1, H, B, hd]
		k = a.ropeRows(rr, k, offsets)                          // [1, B, 1, hd]
		kk = b.Reshape(k, B, 1, 1, hd)
	} else {
		q = a.ropePositions(ra, b.Transpose(q, 0, 2, 1, 3), offsets) // [1, H, B, hd]
		k = a.ropePositions(ra, b.Transpose(k, 0, 2, 1, 3), offsets) // [1, 1, B, hd]
		kk = b.Transpose(k, 2, 1, 0, 3)                              // [B, 1, 1, hd]
	}
	pool := a.pooled(b.(engine.KVPooler), caches, offsets)
	pool.Append(kk, kk, offsets)
	for j, c := range caches {
		c.Grow(offsets[j] + 1)
	}
	if r.WKV != nil {
		p.rows[r.layer], p.keys[r.layer] = r.makeBatch(b, a, x, rowsC, keysC, offsets)
	}
	if r.WQ != nil {
		p.picks[r.layer], p.mask[r.layer] = r.pickBatch(b, a, x, qr, p.keys[r.from], offsets)
	}
	// One op for the step where the backend has it (engine.StepAttention):
	// the keys padded to its multiple by slots gathered again and masked,
	// before the window's.
	sa, flash := b.(engine.StepAttention)
	pad := 0
	if flash = flash && stepFlashOn; flash {
		n := W
		if picks := p.picks[r.pickFrom]; picks != nil {
			n += picks.Shape()[1]
		}
		pad = (flashKeys - n%flashKeys) % flashKeys
		if flash = sa.CanSDPAStep(H, n+pad, hd); !flash {
			pad = 0
		}
	}
	W, lo := W+pad, pad
	// The window's slots, the query's own last; those before the
	// conversation's first token are masked.
	slots := st.StepRowInts(offsets, func(ps []int) []int32 {
		out := make([]int32, 0, len(ps)*W)
		for _, p := range ps {
			for w := 0; w < W; w++ {
				out = append(out, int32(max(p-W+1+w, 0)))
			}
		}
		return out
	}, B, W)
	live := st.StepRowFloats(offsets, func(ps []int) []float32 {
		out := make([]float32, 0, len(ps)*W)
		for _, p := range ps {
			for w := 0; w < W; w++ {
				if p-W+1+w < 0 || w < lo {
					out = append(out, float32(math.Inf(-1)))
				} else {
					out = append(out, 0)
				}
			}
		}
		return out
	}, B, W)
	var keys engine.Tensor
	mask := live
	picks := p.picks[r.pickFrom]
	if hg, ok := b.(engine.HalfSlotGatherer); ok && stepHalfKeys {
		// As the pools hold them, f16, which the step's one op reads: no
		// widening to f32 at the gather and cast back (rule 22).
		var more engine.Tensor
		if picks != nil {
			more = p.rows[r.from].Tensors()[0]
		}
		if keys = hg.StepKeysHalf(pool.Tensors()[0], slots, more, r.Ratio, r.Ratio-1, picks); keys != nil && !flash {
			keys = b.Cast(keys, engine.F32)
		}
	}
	if keys == nil {
		keys = sg.GatherSlots(pool.Tensors()[0], 1, 0, slots) // [B, W, hd]
		if picks != nil {
			keys = b.Concat(keys, sg.GatherSlots(p.rows[r.from].Tensors()[0], r.Ratio, r.Ratio-1, picks), 1)
		}
	}
	if picks != nil {
		mask = b.Concat(mask, p.mask[r.pickFrom], 1)
	}
	N := keys.Shape()[1]
	dt := engine.F32
	rr, hasDT := b.(engine.RawReader)
	if hasDT {
		dt = rr.DTypeOf(q)
	}
	if flash {
		done := a.sinks(b)
		out := sa.SDPAStep(q, keys, a.Scale, mask)
		done()
		if hasDT {
			out = b.Cast(out, dt)
		}
		return a.Rank.out(b, a, b.Reshape(out, 1, B, H*hd), offsets)
	}
	qq := b.Reshape(b.Transpose(b.Cast(q, engine.F32), 2, 1, 0, 3), B, H, hd)
	scores := b.ScalarMul(b.MatMul(qq, b.Transpose(keys, 0, 2, 1)), a.Scale) // [B, H, N]
	scores = b.Add(scores, b.Reshape(mask, B, 1, N))
	sink := b.Add(engine.Zeros(b, B, H, 1), b.Reshape(a.Sinks, 1, H, 1))
	w := b.Slice(b.Softmax(b.Concat(sink, scores, 2), 2), 2, 1, N+1)
	out := b.MatMul(w, keys) // [B, H, hd]
	if hasDT {
		out = b.Cast(out, dt)
	}
	return a.Rank.out(b, a, b.Reshape(out, 1, B, H*hd), offsets)
}

// RowKeys is the keys a row of a step of d attends over at the most, the
// widest window's and the picks': what a step reads of a conversation's
// keys whatever its length (forwardRowsBatch). 0 for a model without
// compressed rows.
func RowKeys(d blocks.Model) int {
	if d.Rows == nil {
		return 0
	}
	w := 0
	for _, l := range d.Layers {
		if l.Ratio > 0 {
			w = max(w, l.Window)
		}
	}
	return w + d.Rows.TopK
}

// The working memory a forward takes for each score a layer holds
// (RowsPromptBytes): three f32 copies of an attention score, two of an
// index score. Measured, not counted from the graph: tiny/ (2 index heads)
// and rows/ (24) tell the two apart, 10.8 and 5.3 bytes on ggml's CPU
// backend at 512 and 1,024 tokens (TestDeepSeek41sPromptMemoryIsThePlans).
const (
	rowAttnBytes  = 13
	rowIndexBytes = 8
)

// RowsPromptBytes is the working memory the scores of d's widest layer take
// in a forward of chunk tokens that ends a conversation of context tokens,
// for heads attention heads: 0 for a model without compressed rows. A layer
// that reads rows scores each query against its window's keys (the chunk's
// and the window before it) and every slot of the conversation, a head
// each; one that picks them scores each query against every row, an index
// head each. Both grow with chunk × context, not with the tokens read:
// what bounds a prompt's chunk on a card, and what a plan counts by itself.
func RowsPromptBytes(d blocks.Model, heads, chunk, context int) int64 {
	if d.Rows == nil {
		return 0
	}
	context = max(context, chunk)
	var most int64
	for i, l := range d.Layers {
		if l.Ratio == 0 {
			continue
		}
		keys := min(chunk+l.Window-1, context) + context
		// One flash attention holds the mask, not a score a head
		// (rowsFlash); the index op a score a row, not a head (IndexScores).
		n := int64(chunk) * int64(keys) * rowAttnBytes
		if !rowsFlashCard.Load() {
			n *= int64(heads)
		}
		if l.PickFrom == i {
			ih := int64(d.Rows.IndexHeads)
			if indexOpOn && indexOpCard.Load() {
				ih = 1
			}
			n += ih * int64(chunk) * int64(context/d.Layers[l.RowsFrom].Ratio) * rowIndexBytes
		}
		most = max(most, n)
	}
	return most
}

// RowsChunk is the most tokens of a prompt, a power of two up to most, a
// forward reads at context within room bytes of working memory; 0 when one
// token's does not fit. most for a model without compressed rows.
func RowsChunk(d blocks.Model, heads, most, context int, room int64) int {
	if d.Rows == nil {
		return most
	}
	for n := most; n >= 1; n /= 2 {
		if RowsPromptBytes(d, heads, n, context) <= room {
			return n
		}
	}
	return 0
}
