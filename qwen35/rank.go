package qwen35

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"os"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// DeepSeek V4.1's blocks as variants of the stack's own
// (docs/deepseek-v41-flash.md): the attention is an Attention whose
// projections a Rank gives, on the caches, pools and windows every
// attention uses; the streams run in the hyper-connections' stack
// (hyperstack.go) with a Sinkhorn mix in a GatedResidual's place.

// Rank is a rank attention's projections (blocks.RankAttention): the
// queries through a rank, one key a token that is its value too, and the
// heads' output in groups, each through its own rank. A head is laid out
// as the stack rotates it, its rotated part first; the checkpoint has it
// last.
type Rank struct {
	// last: the rotated values stay a head's last (Attention.RopeLast);
	// false: front moves them first and out moves them back.
	last   bool
	QA, QB *qwen.QuantLinear
	QANorm *qwen.RMSNorm
	KV     *qwen.QuantLinear
	KVNorm *qwen.RMSNorm
	// OutA is each group's rank, OutB the projection of them all.
	OutA []*qwen.QuantLinear
	OutB *qwen.QuantLinear
	// OutAll is every group's rank as one dense weight, on a backend that
	// takes the groups in one op (engine.GroupedLinear); OutA is then its
	// fallback, made of the same rows.
	OutAll engine.Tensor
	Dims   blocks.RankDims
	// prefix names the layer's weights, for the rows' loader to join the
	// projections of one input (qwen.JoinLinears).
	prefix string
	// flip negates the second of each rotated pair, [hd]: RoPE between two
	// flips turns a head back.
	flip engine.Tensor
}

// loadRank loads a rank attention under prefix into an Attention of one
// key head: its window, its sinks and its caches are the stack's.
func loadRank(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, d blocks.RankDims, l blocks.Layer) (*Attention, error) {
	H, hd := cfg.NHeads, cfg.HeadDim
	if _, ok := b.(engine.Sinks); !ok {
		return nil, fmt.Errorf("%s: attention sinks on a backend with none", prefix)
	}
	a := &Attention{
		NHeads: H, NKVHeads: 1, HeadDim: hd,
		RopeDims: d.Rope, RopeBase: cfg.RopeBase,
		Scale:           float32(1 / math.Sqrt(float64(hd))),
		RopeTraditional: true, // adjacent pairs
		Window:          l.Window,
	}
	lin := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, false)
	}
	r := &Rank{Dims: d, prefix: prefix}
	var err error
	if r.QA, err = lin("wq_a"); err != nil {
		return nil, err
	}
	if r.QANorm, err = qwen.LoadRMSNorm(b, st, prefix+".q_norm", cfg.RMSEps); err != nil {
		return nil, err
	}
	if r.QB, err = lin("wq_b"); err != nil {
		return nil, err
	}
	if r.KV, err = lin("wkv"); err != nil {
		return nil, err
	}
	if r.KVNorm, err = qwen.LoadRMSNorm(b, st, prefix+".kv_norm", cfg.RMSEps); err != nil {
		return nil, err
	}
	if l.Ratio == 0 {
		// The queries' rank and the keys are products of the layer's input:
		// one product (a layer with compressed rows joins more, loadRows).
		if _, err := qwen.JoinLinears(b, st, []string{prefix + ".wq_a", prefix + ".wkv"}, []*qwen.QuantLinear{r.QA, r.KV}); err != nil {
			return nil, err
		}
	}
	// wo_a's rows are the groups' ranks one after another.
	if _, ok := b.(engine.GroupedLinear); ok {
		if _, _, err := st.Info(prefix + ".wo_a.scales"); err != nil {
			all, err := lin("wo_a")
			if err != nil {
				return nil, err
			}
			r.OutAll = all.Weight
		}
	}
	for g := 0; g < d.OutGroups; g++ {
		rows := make([]int, d.OutRank)
		for i := range rows {
			rows[i] = g*d.OutRank + i
		}
		p, err := linearRows(b, st, prefix+".wo_a", cfg, rows)
		if err != nil {
			return nil, err
		}
		r.OutA = append(r.OutA, p)
	}
	if r.OutB, err = lin("wo_b"); err != nil {
		return nil, err
	}
	sinks, err := qwen.LoadTensor(b, st, prefix+".attn_sink")
	if err != nil {
		return nil, err
	}
	a.Sinks = constF32(b, sinks)
	flip := make([]float32, hd)
	for i := range flip {
		flip[i] = 1
		if i < d.Rope && i%2 == 1 {
			flip[i] = -1
		}
	}
	r.flip = b.FromFloats(flip, hd)
	// Its values are its keys, read from an f16 cache: their products in
	// f32 (ggml SetAccF32).
	if s, ok := b.(interface{ SetAccF32(bool) }); ok {
		s.SetAccF32(true)
	}
	exactGEMM()
	if _, ok := b.(engine.HeadRoPE); ok && ropeInPlace {
		a.RopeLast = true
		r.last = true
	}
	a.Rank = r
	return a, nil
}

// exactGEMM turns off TF32 in NVIDIA's libraries for this process, before
// cuBLAS makes its handle (ggml-cuda makes it at the first product it
// gives cuBLAS): an f32 product of several columns then keeps f32's 24
// bits where TF32 keeps 10. A rank attention over compressed rows is f32
// products of a prompt's queries by its keys, the Sinkhorn mixes and the
// rows' scores: with TF32 DeepSeek V4.1's tiny models were 0.03 to 0.04
// from the host pass on an RTX 5090 and 7 of 17 tests failed, without it
// 0.0005 to 0.008 and the 16 that hold on a device pass (2027-01-01).
// MEMDOORLLM_GGML_TF32=1 keeps TF32; an NVIDIA_TF32_OVERRIDE already set is
// left as it is.
//
// Without TF32 cuBLAS takes 120 us for a product of a small f32 matrix by
// a few columns: the Sinkhorn mixer's [24, 20480] by a step's 4 rows, 74
// times a step, was 8.85 ms of DeepSeek V4.1 Flash's 33.9 ms of kernels,
// and 4 streams decoded at 125 tok/s where TF32 gave 171 (finding 491). So
// such a product, up to 8 columns, goes to ggml-cuda's own f32 kernel
// (scripts/ggml-patches/f32-cols.py), which already took up to 3.
// MEMDOORLLM_GGML_F32_COLS=0 leaves them to cuBLAS.
func exactGEMM() {
	if envvar.Getenv("MEMDOORLLM_GGML_TF32") == "1" {
		return
	}
	if _, set := os.LookupEnv("NVIDIA_TF32_OVERRIDE"); !set {
		os.Setenv("NVIDIA_TF32_OVERRIDE", "0")
	}
	if _, set := os.LookupEnv("MEMDOORLLM_GGML_F32_COLS"); !set {
		os.Setenv("MEMDOORLLM_GGML_F32_COLS", "1")
	}
}

// as is x in like's type.
func (r *Rank) as(b engine.Backend, x, like engine.Tensor) engine.Tensor {
	if rr, ok := b.(engine.RawReader); ok {
		return b.Cast(x, rr.DTypeOf(like))
	}
	return x
}

// ropeInPlace rotates a rank attention's values where they are, a head's
// last Rope ones (engine.HeadRoPE), as llama.cpp's graph does. Moved to
// the front and back, a layer of a prompt made 4 slices and 2 concats of
// its queries and keys, 2 products with a sign and 2 slices and a concat
// of its output: copies of every token's heads. MEMDOORLLM_ROPE_IN_PLACE=0
// moves them.
var ropeInPlace = envvar.Getenv("MEMDOORLLM_ROPE_IN_PLACE") != "0"

// front is x [1, L, heads, hd] with each head's last Rope values first.
func (r *Rank) front(b engine.Backend, x engine.Tensor) engine.Tensor {
	if r.last {
		return x // rotated where they are (Attention.RopeLast)
	}
	hd := x.Shape()[3]
	return b.Concat(b.Slice(x, 3, hd-r.Dims.Rope, hd), b.Slice(x, 3, 0, hd-r.Dims.Rope), 3)
}

// project is q [1, L, H, hd] and the one key [1, L, 1, hd] for L rows. The
// value is the key once rotated (Attention.keyAsValue).
func (r *Rank) project(b engine.Backend, x engine.Tensor, L, H, hd int) (q, k engine.Tensor) {
	q, k, _ = r.projectRank(b, x, L, H, hd)
	return q, k
}

// projectRank is project with the queries' rank values qr [1, L, rank],
// which an index layer's queries are made of too (Rows.pick).
func (r *Rank) projectRank(b engine.Backend, x engine.Tensor, L, H, hd int) (q, k, qr engine.Tensor) {
	qr = r.QANorm.Forward(b, r.QA.Forward(b, x))
	q = r.QB.Forward(b, qr)
	k = r.KVNorm.Forward(b, r.KV.Forward(b, x))
	return r.front(b, b.Reshape(q, 1, L, H, hd)), r.front(b, b.Reshape(k, 1, L, 1, hd)), qr
}

// out is the attention's rows [1, L, H·hd], row i's query at pos[i], as the
// layer's output [1, L, hidden]: each head turned back by its query's
// position (the values were rotated keys), laid out as the checkpoint has
// it, then the groups' ranks and the projection.
func (r *Rank) out(b engine.Backend, a *Attention, o engine.Tensor, pos []int) engine.Tensor {
	L, H, hd := len(pos), a.NHeads, a.HeadDim
	if tl, ok := b.(engine.TokenLayout); ok && r.last && L > 1 && consecutive(pos) {
		// A prompt's rows, turned back as they lie: no move to the
		// rotation's layout and back.
		x := a.ropeTokens(tl, b.Reshape(o, 1, L, H, hd), pos[0], true)
		return r.groups(b, a, b.Reshape(x, 1, L, H*hd))
	}
	if rr, ok := b.(engine.RowRoPE); ok && r.last && rowRoPE {
		// A step's rows, turned back as they lie [1, L, H, hd]: the
		// rotation's layout was a permuted copy there and one back, a
		// layer (Qwen4's lesson, RoPERows; finding 493).
		x := b.Reshape(o, 1, L, H, hd)
		x = a.within(b, x, true, func() engine.Tensor { return a.ropeRowsFirst(rr, x, pos) })
		return r.groups(b, a, b.Reshape(x, 1, L, H*hd))
	}
	if r.last {
		// Turned back where the values are: no flip, no move.
		x := b.Transpose(b.Reshape(o, 1, L, H, hd), 0, 2, 1, 3) // [1, H, L, hd]
		ra := b.(engine.RowAttention)
		x = a.within(b, x, true, func() engine.Tensor { return a.ropePositionsFirst(ra, x, pos) })
		return r.groups(b, a, b.Reshape(b.Transpose(x, 0, 2, 1, 3), 1, L, H*hd))
	}
	x := b.Mul(b.Transpose(b.Reshape(o, 1, L, H, hd), 0, 2, 1, 3), r.flip) // [1, H, L, hd]
	if ra, ok := b.(engine.RowAttention); ok {
		x = a.ropePositions(ra, x, pos)
	} else {
		var rows engine.Tensor
		for i, p := range pos {
			row := a.rope(b, b.Slice(x, 2, i, i+1), p)
			if rows == nil {
				rows = row
			} else {
				rows = b.Concat(rows, row, 2)
			}
		}
		x = rows
	}
	x = b.Transpose(b.Mul(x, r.flip), 0, 2, 1, 3) // [1, L, H, hd]
	n := r.Dims.Rope
	return r.groups(b, a, b.Reshape(b.Concat(b.Slice(x, 3, n, hd), b.Slice(x, 3, 0, n), 3), 1, L, H*hd))
}

// consecutive reports whether pos is pos[0], pos[0]+1, ...
func consecutive(pos []int) bool {
	for i, p := range pos {
		if p != pos[0]+i {
			return false
		}
	}
	return len(pos) > 0
}

// groups is the heads' rows x [1, L, H·hd], as the checkpoint lays them
// out, through the groups' ranks and the projection.
func (r *Rank) groups(b engine.Backend, a *Attention, x engine.Tensor) engine.Tensor {
	in := a.NHeads * a.HeadDim / r.Dims.OutGroups
	if r.OutAll != nil {
		if low := b.(engine.GroupedLinear).LinearGroups(x, r.OutAll, r.Dims.OutGroups); low != nil {
			return r.OutB.Forward(b, r.as(b, low, x))
		}
	}
	var low engine.Tensor
	for g, p := range r.OutA {
		y := p.Forward(b, b.Slice(x, 2, g*in, (g+1)*in))
		if low == nil {
			low = y
		} else {
			low = b.Concat(low, y, 2)
		}
	}
	return r.OutB.Forward(b, low)
}

// positions are L consecutive positions from offset.
func positions(offset, L int) []int {
	pos := make([]int, L)
	for i := range pos {
		pos[i] = offset + i
	}
	return pos
}

// SinkhornHC is a block's read of the streams and its write back
// (blocks.SinkhornHyperConnection): from the streams laid end to end and
// normed, Fn's (2+HC)·HC numbers scaled and shifted.
type SinkhornHC struct {
	Fn           *qwen.QuantLinear
	scale, base  engine.Tensor // [(2+HC)·HC] f32: a scale a part, repeated
	ones         engine.Tensor // [HC·d]
	scale3       engine.Tensor // the 3 scales as filed (engine.SinkhornMixer)
	HC, D        int
	Iters        int
	Eps, NormEps float32
}

// sinkWeights are a block's weights over S rows: pre [1, S, HC] reads the
// streams as one, post [1, S, HC] and comb [S, HC, HC] (destination, then
// source) write the block's output back.
type sinkWeights struct {
	pre, post, comb engine.Tensor
	// mix is comb as a backend's own op made it (engine.SinkhornMixer),
	// [S, source, destination]; comb is then nil.
	mix engine.Tensor
}

func loadSinkhornHC(b engine.Backend, st *safetensors.File, prefix string, d blocks.Model, cfg qwen.Config) (*SinkhornHC, error) {
	n := d.HC
	s := &SinkhornHC{HC: n, D: cfg.Hidden, Iters: d.HCSinkhorn, Eps: float32(d.HCEps), NormEps: cfg.RMSEps}
	w, err := qwen.LoadTensor(b, st, prefix+".fn")
	if err != nil {
		return nil, err
	}
	s.Fn = &qwen.QuantLinear{Weight: w}
	floats := func(name string, want int) ([]float32, error) {
		t, err := qwen.LoadTensor(b, st, prefix+"."+name)
		if err != nil {
			return nil, err
		}
		v := b.Floats(b.Cast(t, engine.F32))
		if len(v) != want {
			return nil, fmt.Errorf("%s.%s: %d numbers, want %d", prefix, name, len(v), want)
		}
		return v, nil
	}
	sc, err := floats("scale", 3)
	if err != nil {
		return nil, err
	}
	base, err := floats("base", (2+n)*n)
	if err != nil {
		return nil, err
	}
	scale := make([]float32, (2+n)*n)
	for i := range scale {
		scale[i] = sc[min(i/n, 2)]
	}
	ones := make([]float32, n*s.D)
	for i := range ones {
		ones[i] = 1
	}
	s.scale, s.base, s.ones = b.FromFloats(scale, len(scale)), b.FromFloats(base, len(base)), b.FromFloats(ones, len(ones))
	s.scale3 = b.FromFloats(sc, 3)
	return s, nil
}

// weights computes the block's weights from the streams h [1, S, HC·d].
func (s *SinkhornHC) weights(b engine.Backend, h engine.Tensor) sinkWeights {
	lo := b.(engine.LoopOps)
	S, n := h.Shape()[1], s.HC
	ones := s.ones
	if rr, ok := b.(engine.RawReader); ok {
		ones = b.Cast(ones, rr.DTypeOf(h))
	}
	raw := b.Cast(s.Fn.Forward(b, b.RMSNorm(h, ones, s.NormEps)), engine.F32)
	v := b.Add(b.Mul(raw, s.scale), s.base) // [1, S, (2+HC)·HC]
	w := sinkWeights{
		pre:  b.ScalarAdd(b.Sigmoid(b.Slice(v, 2, 0, n)), s.Eps),
		post: b.ScalarMul(b.Sigmoid(b.Slice(v, 2, n, 2*n)), 2),
	}
	if sm, ok := b.(engine.SinkhornMixer); ok {
		if w.mix = sm.SinkComb(raw, s.scale3, s.base, s.Eps, s.Iters, n); w.mix != nil {
			return w
		}
	}
	// comb [S, source, destination]: a softmax over each source's
	// destinations, then each destination's sum and each source's brought
	// to 1 in turn.
	c := b.ScalarAdd(b.Softmax(b.Reshape(b.Slice(v, 2, 2*n, (2+n)*n), S, n, n), 2), s.Eps)
	over := func(c engine.Tensor, axis int) engine.Tensor {
		sum := b.ScalarAdd(b.ScalarMul(b.Mean(c, axis), float32(n)), s.Eps)
		if axis == 1 {
			return lo.Div(c, b.Reshape(sum, S, 1, n))
		}
		return lo.Div(c, b.Reshape(sum, S, n, 1))
	}
	c = over(c, 1)
	for i := 1; i < s.Iters; i++ {
		c = over(over(c, 2), 1)
	}
	w.comb = b.Transpose(c, 0, 2, 1)
	return w
}

// read is the streams h [1, S, HC·d] as one [1, S, d]: each times its
// weight pre [1, S, HC], added.
func (s *SinkhornHC) read(b engine.Backend, h, pre engine.Tensor) engine.Tensor {
	S := h.Shape()[1]
	if sm, ok := b.(engine.SinkhornMixer); ok {
		if x := sm.SinkRead(h, pre, s.HC); x != nil {
			return s.as(b, x, h)
		}
	}
	x := b.Mul(b.Reshape(b.Cast(h, engine.F32), 1, S, s.HC, s.D), b.Reshape(pre, 1, S, s.HC, 1))
	return s.as(b, b.ScalarMul(b.Mean(x, 2), float32(s.HC)), h)
}

// write gives each stream its share of the block's output x [1, S, d] and
// of the streams as they were.
func (s *SinkhornHC) write(b engine.Backend, h, x engine.Tensor, w sinkWeights) engine.Tensor {
	S := h.Shape()[1]
	if w.mix != nil {
		if out := b.(engine.SinkhornMixer).SinkWrite(h, x, w.post, w.mix, s.HC); out != nil {
			return s.as(b, out, h)
		}
		w.comb = b.Transpose(w.mix, 0, 2, 1)
	}
	kept := b.MatMul(w.comb, b.Reshape(b.Cast(h, engine.F32), S, s.HC, s.D)) // [S, HC, d]
	added := b.Mul(b.Reshape(b.Cast(x, engine.F32), S, 1, s.D), b.Reshape(w.post, S, s.HC, 1))
	return s.as(b, b.Reshape(b.Add(kept, added), 1, S, s.HC*s.D), h)
}

// as is x in like's type.
func (s *SinkhornHC) as(b engine.Backend, x, like engine.Tensor) engine.Tensor {
	if rr, ok := b.(engine.RawReader); ok {
		return b.Cast(x, rr.DTypeOf(like))
	}
	return x
}

// sinkStreams runs x [1, S, d], the embedded rows, through the layers on
// Sinkhorn hyper-connections, mixer(i, in) layer i's mixer on its input:
// the streams [1, S, HC·d] and the weights the head reads them by. A block
// reads the streams by the weights the block before computed: the first
// reads the first stream, the head by the last block's.
func (m *Model) sinkStreams(b engine.Backend, x engine.Tensor, lookup func(i int, h engine.Tensor) engine.Tensor, mixer func(i int, in engine.Tensor) engine.Tensor, each func(layer int, h engine.Tensor)) (h, pre engine.Tensor) {
	S := x.Shape()[1]
	h = tile(b, x, m.hc.n)
	for i, l := range m.Blocks {
		placeOn(b, m.place, i)
		if l.engram != nil {
			h = lookup(i, h) // the layer's lookup, added before it
		}
		a := l.mixSK.weights(b, h)
		// The first block reads the first stream; the others by the
		// weights of the block before. The slice was made for each and
		// read by the first alone: a copy of a row a layer.
		var in engine.Tensor
		if pre != nil {
			in = l.mixSK.read(b, h, pre)
		} else {
			in = b.Slice(h, 2, 0, m.Cfg.Hidden)
		}
		h = l.mixSK.write(b, h, mixer(i, l.InputNorm.Forward(b, b.Reshape(in, 1, S, m.Cfg.Hidden))), a)
		f := l.ffnSK.weights(b, h)
		h = l.ffnSK.write(b, h, l.hyperFFN(b, l.PostNorm.Forward(b, l.ffnSK.read(b, h, a.pre))), f)
		pre = f.pre
		if each != nil {
			each(i, h)
		}
	}
	return h, pre
}

// sinkHead is the logits of the streams read by pre: the last row's
// [1, 1, vocab], or every row's with all.
func (m *Model) sinkHead(b engine.Backend, h, pre engine.Tensor, all bool) engine.Tensor {
	placeOn(b, m.place, len(m.Blocks))
	S := h.Shape()[1]
	x := m.Norm.Forward(b, m.Blocks[len(m.Blocks)-1].ffnSK.read(b, h, pre))
	if !all {
		x = b.Slice(x, 1, S-1, S)
	}
	return m.head(b, x)
}
