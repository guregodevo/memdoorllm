package qwen35

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"strconv"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Attention is Qwen3.5's gated softmax attention (every
// full_attention_interval-th layer): q_proj emits [query, gate] per head, RoPE
// rotates only the first partial_rotary_factor of head_dim, and the SDPA
// output is sigmoid-gated before o_proj.
type Attention struct {
	cells                      *cellPool // the store its batched caches are lent to, nil for pools (SetCells)
	QProj, KProj, VProj, OProj *qwen.QuantLinear
	// QKV is q_proj, k_proj and v_proj as one layer (qwen.FuseProjections),
	// the three nil; qkvRows their output widths in order.
	QKV          *qwen.QuantLinear
	qkvRows      []int
	QNorm, KNorm *qwen.RMSNorm // nil: no q and k norms
	// KeysOnly: the caches hold keys and no values (an indexer's raw keys,
	// hyperJoinLayers): their pool has none either.
	KeysOnly bool
	// QKWhole: the q and k norms run over the whole projections, not a
	// head at a time (their weights are as wide as the projections).
	QKWhole                   bool
	NHeads, NKVHeads, HeadDim int
	RopeDims                  int
	RopeBase, Scale           float32
	// Keep is the most keys an indexer's mask leaves a query, 0 for a
	// layer with no indexer (engine.KeptPool).
	Keep int
	// Gated: q_proj also gives a sigmoid gate on the output (Qwen3.5's
	// gated attention); plain attention otherwise (blocks.Attention).
	Gated bool
	// GateProj gives that gate from the layer's input instead (AFMoE's
	// gate_proj), nil for none; GateHeads: one gate a head, not a channel
	// (LFM3's), as its rows say.
	GateProj  *qwen.QuantLinear
	GateHeads bool
	// RotScale multiplies q and k by dimension before RoPE ([head_dim]):
	// longrope's attention factor on a partial rotation, which scales only
	// the rotated dimensions. nil for none.
	RotScale engine.Tensor
	// RopeFreqs is a scaled RoPE's per-dim frequencies (qwen.ScaledRopeFreqs),
	// nil for plain RoPE at RopeBase.
	RopeFreqs engine.Tensor
	// RopeTraditional: RoPE rotates adjacent pairs, not halves.
	RopeTraditional bool
	// NoRope: q and k are not rotated (blocks.Layer.NoRope).
	NoRope bool
	// RopeLast: the RopeDims values rotated are a head's last, turned where
	// they are (engine.HeadRoPE); false: its first.
	RopeLast bool
	// QKNormAfterRope: the per-head q and k norms run on the rotated q and
	// k (Hunyuan's), not before RoPE; set by the engine's self-check.
	QKNormAfterRope bool
	// Window is the most recent keys a query reads (blocks.Layer.Window),
	// 0 for all.
	Window int
	// Sinks is a learned logit a head, f32 [H], that each head's softmax
	// adds to its keys' (gpt-oss; engine.Sinks), nil for none.
	Sinks engine.Tensor
	// MLA: a latent attention's projections give q, k and v (loadMLA).
	MLA *MLA
	// Rank: a rank attention's projections give q and the one key, which
	// once rotated is the value too (loadRank).
	Rank *Rank
	// rows: the layer reads compressed rows past its window (rows.go).
	rows *Rows
	// KeysAsValues: no v_proj; the values are k_proj's output before the
	// key norm (blocks.Layer.KeysAsValues).
	KeysAsValues bool
	// vOnes, when set, norms each value head by its RMS, no weight (Gemma
	// 4's v_norm), at vEps: set by the engine's self-check.
	vOnes engine.Tensor
	vEps  float32
	// loadedScale is Scale as loaded, kept while the self-check tries
	// others (Model.SetNormedValues).
	loadedScale float32
	// kvFrom is the earlier layer whose keys and values this one reads, as
	// its project gave them, nil for its own (blocks.Layer.KVShared; set by
	// shareKV). feeds: a later layer reads this one's, left in lastK and
	// lastV by each project. Each layer caches them and rotates the keys
	// itself, at the same positions and base, so its cache is its own.
	kvFrom       *Attention
	feeds        bool
	lastK, lastV engine.Tensor
}

// shareKV makes a read the keys and values src computes for the same rows:
// a plain attention of src's heads, whose key norm, when it runs after RoPE,
// is src's.
func (a *Attention) shareKV(src *Attention) error {
	switch {
	case a == nil || src == nil:
		return fmt.Errorf("not two attentions")
	case a.QKV != nil, a.Gated, a.GateProj != nil, a.QKWhole, a.MLA != nil, src.MLA != nil:
		return fmt.Errorf("a reader whose q, k and v are one projection, gated or latent")
	case a.NKVHeads != src.NKVHeads || a.HeadDim != src.HeadDim:
		return fmt.Errorf("%d heads of %d against %d of %d", a.NKVHeads, a.HeadDim, src.NKVHeads, src.HeadDim)
	case src.kvFrom != nil:
		return fmt.Errorf("the source reads another layer's")
	}
	a.kvFrom, src.feeds = src, true
	a.KNorm = src.KNorm
	return nil
}

// SetValueNorm norms each value head by its RMS (no weight) or not.
func (a *Attention) SetValueNorm(b engine.Backend, on bool, eps float32) {
	a.vOnes, a.vEps = nil, eps
	if on {
		ones := make([]float32, a.HeadDim)
		for i := range ones {
			ones[i] = 1
		}
		a.vOnes = b.FromFloats(ones, a.HeadDim)
	}
}

// LoadAttention loads Qwen3.5's gated attention under prefix
// (".../self_attn").
func LoadAttention(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config) (*Attention, error) {
	return loadAttention(b, st, prefix, cfg, true, false, false)
}

// loadAttention loads gated attention or, gated false, plain attention:
// q and k norms when cfg.QKNorm, q, k and v biases when cfg.AttentionBias;
// fused, q, k and v as the checkpoint's one qkv_proj (blocks.FusedAttention);
// fuse, q, k and v loaded as one layer under MEMDOORLLM_FUSE_PROJ=1 (not for a
// layer that reads another's keys and values: it projects its queries alone).
// reads: the keys and values are another layer's (shareKV), only the
// queries' projection and norm and the output's are loaded.
func loadAttention(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, gated, fused, reads bool) (*Attention, error) {
	load := func(name string, bias bool) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, bias)
	}
	rotary := cfg.PartialRotary
	if rotary == 0 {
		rotary = 1
	}
	a := &Attention{
		NHeads: cfg.NHeads, NKVHeads: cfg.NKVHeads, HeadDim: cfg.HeadDim,
		RopeDims: int(float32(cfg.HeadDim) * rotary),
		RopeBase: cfg.RopeBase,
		Scale:    float32(1.0 / math.Sqrt(float64(cfg.HeadDim))),
		Gated:    gated, RopeTraditional: cfg.RopeTraditional,
	}
	if freqs := qwen.ScaledRopeFreqs(cfg, a.RopeDims); freqs != nil {
		a.RopeFreqs = b.FromFloats(freqs, len(freqs))
	}
	var err error
	if reads {
		if fused || gated {
			return nil, fmt.Errorf("%s: another layer's keys and values, and q, k and v as one projection or gated", prefix)
		}
		if a.QProj, err = load("q_proj", cfg.AttentionBias); err != nil {
			return nil, err
		}
	} else if fused {
		gs, bits := cfg.QuantFor(prefix + ".qkv_proj")
		if a.QKV, err = qwen.LoadQuantLinear(b, st, prefix+".qkv_proj", gs, bits, cfg.AttentionBias); err != nil {
			return nil, err
		}
		a.qkvRows = []int{cfg.NHeads * cfg.HeadDim, cfg.NKVHeads * cfg.HeadDim, cfg.NKVHeads * cfg.HeadDim}
		if rows := a.QKV.Weight.Shape()[0]; rows != a.qkvRows[0]+a.qkvRows[1]+a.qkvRows[2] {
			return nil, fmt.Errorf("%s.qkv_proj: %d rows, q, k and v make %v", prefix, rows, a.qkvRows)
		}
	} else if has := func(n string) bool { _, _, err := st.Info(n); return err == nil }; !has(prefix + ".v_proj.weight") {
		a.KeysAsValues = true
	} else if qwen.FuseProjections && !cfg.AttentionBias {
		ps := []string{prefix + ".q_proj", prefix + ".k_proj", prefix + ".v_proj"}
		gs, bits := cfg.QuantFor(ps[0])
		g1, b1 := cfg.QuantFor(ps[1])
		g2, b2 := cfg.QuantFor(ps[2])
		if g1 == gs && g2 == gs && b1 == bits && b2 == bits {
			if a.QKV, a.qkvRows, err = qwen.LoadQuantLinearRows(b, st, ps, gs, bits); err != nil {
				a.QKV = nil
			}
		}
	}
	if a.QKV == nil && !reads {
		if a.QProj, err = load("q_proj", cfg.AttentionBias); err != nil {
			return nil, err
		}
		if a.KProj, err = load("k_proj", cfg.AttentionBias); err != nil {
			return nil, err
		}
		if !a.KeysAsValues {
			if a.VProj, err = load("v_proj", cfg.AttentionBias); err != nil {
				return nil, err
			}
		}
	}
	has := func(n string) bool { _, _, err := st.Info(n); return err == nil }
	if a.OProj, err = load("o_proj", has(prefix+".o_proj.bias")); err != nil {
		return nil, err
	}
	if has(prefix+".gate_proj.weight") && !gated {
		if a.GateProj, err = load("gate_proj", has(prefix+".gate_proj.bias")); err != nil {
			return nil, err
		}
		switch rows := a.GateProj.Weight.Shape()[0]; rows {
		case a.NHeads * a.HeadDim:
		case a.NHeads:
			a.GateHeads = true
		default:
			return nil, fmt.Errorf("%s.gate_proj: %d rows, neither a gate a channel (%d) nor a head (%d)", prefix, rows, a.NHeads*a.HeadDim, a.NHeads)
		}
	}
	if n := prefix + ".sinks"; has(n) {
		if _, ok := b.(engine.Sinks); !ok {
			return nil, fmt.Errorf("%s: attention sinks on a backend with none", prefix)
		}
		t, err := qwen.LoadTensor(b, st, n)
		if err != nil {
			return nil, err
		}
		if t.Shape()[0] != a.NHeads {
			return nil, fmt.Errorf("%s: %v sinks for %d heads", n, t.Shape(), a.NHeads)
		}
		a.Sinks = constF32(b, t)
	}
	if cfg.QKNormPlain {
		// No weight: a weight of ones (Muse Glimmer's).
		ones := make([]float32, a.HeadDim)
		for i := range ones {
			ones[i] = 1
		}
		a.QNorm = &qwen.RMSNorm{Weight: b.FromFloats(ones, a.HeadDim), Eps: cfg.RMSEps}
		if !reads {
			a.KNorm = &qwen.RMSNorm{Weight: a.QNorm.Weight, Eps: cfg.RMSEps}
		}
	} else if gated || cfg.QKNorm {
		if a.QNorm, err = qwen.LoadRMSNorm(b, st, prefix+".q_norm", cfg.RMSEps); err != nil {
			return nil, err
		}
		if !reads {
			if a.KNorm, err = qwen.LoadRMSNorm(b, st, prefix+".k_norm", cfg.RMSEps); err != nil {
				return nil, err
			}
		}
		a.QKWhole = a.QNorm.Weight.Shape()[0] != a.HeadDim
	}
	return a, nil
}

// Forward runs gated attention on x [1, L, hidden] with the layer's KV cache
// at the given RoPE offset -> [1, L, hidden].
func (a *Attention) Forward(b engine.Backend, x engine.Tensor, cache *qwen.KVCache, offset int) engine.Tensor {
	defer a.sinks(b)()
	L := x.Shape()[1]
	q, gate, k, v := a.project(b, x, L)
	out := a.attend(b, q, k, v, cache, offset, L)
	if AttnSeen != nil {
		AttnSeen(q, k, v, out)
	}
	if a.Rank != nil {
		return a.Rank.out(b, a, out, positions(offset, L))
	}
	return a.output(b, out, gate, L)
}

// AttnSeen, when set (by a test), gets each attention's q, k and v before
// RoPE ([1, L, heads, hd]) and its heads' output before the output
// projection, in the order the layers run.
var AttnSeen func(q, k, v, out engine.Tensor)

// ForwardMasked is Forward with each row's keys chosen by mask [L, T], T the
// cache's tokens after this pass: 0 where row l reads key t, -Inf where it
// does not (Qwen4's indexer; the mask is causal already). The scores are
// computed in f32 with plain matmuls: the backends' attention ops take a
// causal mask or none.
func (a *Attention) ForwardMasked(b engine.Backend, x engine.Tensor, cache *qwen.KVCache, offset int, mask engine.Tensor, keep int) engine.Tensor {
	if a.Sinks != nil {
		panic("qwen35: attention sinks under a mask of keys")
	}
	L := x.Shape()[1]
	q, gate, k, v := a.project(b, x, L)
	q = b.Transpose(q, 0, 2, 1, 3)
	k = b.Transpose(k, 0, 2, 1, 3)
	v = b.Transpose(v, 0, 2, 1, 3)
	q, k = a.afterRope(b, a.rope(b, q, offset), a.rope(b, k, offset))
	dt := engine.F32
	rr, hasDT := b.(engine.RawReader)
	if hasDT {
		dt = rr.DTypeOf(q)
	}
	if cache != nil {
		k, v = cache.Update(b, k, v)
	}
	if ma, ok := b.(engine.MaskedAttention); ok {
		if out, ok := ma.SDPAMasked(q, k, v, a.Scale, mask, keep); ok {
			if hasDT {
				out = b.Cast(out, dt)
			}
			out = b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, L, a.NHeads*a.HeadDim)
			return a.output(b, out, gate, L)
		}
	}
	T := k.Shape()[2]
	G, per := a.NKVHeads, a.NHeads/a.NKVHeads
	// Query head g*per+j reads key head g: the heads of a group as rows.
	qg := b.Reshape(b.Cast(q, engine.F32), G, per*L, a.HeadDim)
	kt := b.Transpose(b.Reshape(b.Cast(k, engine.F32), G, T, a.HeadDim), 0, 2, 1)
	scores := b.ScalarMul(b.MatMul(qg, kt), a.Scale) // [G, per*L, T]
	scores = b.Add(b.Reshape(scores, G, per, L, T), mask)
	w := b.Reshape(b.Softmax(scores, 3), G, per*L, T)
	out := b.MatMul(w, b.Reshape(b.Cast(v, engine.F32), G, T, a.HeadDim)) // [G, per*L, hd]
	out = b.Reshape(out, 1, a.NHeads, L, a.HeadDim)
	if hasDT {
		out = b.Cast(out, dt)
	}
	out = b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, L, a.NHeads*a.HeadDim)
	return a.output(b, out, gate, L)
}

// ForwardBatch runs B conversations' next tokens, x [1, B, hidden], one row
// each: the projections once over the B rows, RoPE, the cache and attention
// per conversation at its own offset -> [1, B, hidden].
func (a *Attention) ForwardBatch(b engine.Backend, x engine.Tensor, caches []*qwen.KVCache, offsets []int) engine.Tensor {
	defer a.sinks(b)()
	B := x.Shape()[1]
	q, gate, k, v := a.project(b, x, B)
	if ra, ok := b.(engine.RowAttention); ok {
		var out engine.Tensor
		if kp, ok := b.(engine.KVPooler); ok {
			out = a.attendPooled(b, ra, kp, q, k, v, caches, offsets)
		} else {
			out = a.attendRows(b, ra, q, k, v, caches, offsets)
		}
		if a.Rank != nil {
			return a.Rank.out(b, a, out, offsets)
		}
		return a.output(b, out, gate, B)
	}
	var out engine.Tensor
	for j := 0; j < B; j++ {
		o := a.attend(b, b.Slice(q, 1, j, j+1), b.Slice(k, 1, j, j+1), b.Slice(v, 1, j, j+1), caches[j], offsets[j], 1)
		if out == nil {
			out = o
		} else {
			out = b.Concat(out, o, 1)
		}
	}
	if a.Rank != nil {
		return a.Rank.out(b, a, out, offsets)
	}
	return a.output(b, out, gate, B)
}

// ForwardBatchMasked is ForwardBatch over the rows' pool with extra [B, n]
// added to row j's mask over its first keys (an indexer's pick), on a
// backend that pools (engine.KVPooler, engine.MaskedPool).
func (a *Attention) ForwardBatchMasked(b engine.Backend, x engine.Tensor, caches []*qwen.KVCache, offsets []int, extra engine.Tensor) engine.Tensor {
	return a.forwardBatchMask(b, x, caches, offsets, poolMask{extra: extra})
}

// poolMask is what a row's pooled attention reads past its own mask: an
// indexer's mask extra added to it (engine.MaskedPool), or its picks of
// blocks of r (engine.PickedPool).
type poolMask struct {
	extra, picks, scores engine.Tensor
	r                    int
}

func (a *Attention) forwardBatchMask(b engine.Backend, x engine.Tensor, caches []*qwen.KVCache, offsets []int, m poolMask) engine.Tensor {
	defer a.sinks(b)()
	B := x.Shape()[1]
	q, gate, k, v := a.project(b, x, B)
	ra, kp := b.(engine.RowAttention), b.(engine.KVPooler)
	return a.output(b, a.attendPooledMasked(b, ra, kp, q, k, v, caches, offsets, m), gate, B)
}

// sinks gives the backend the layer's sinks for the attention ops built
// until the returned func runs, which takes them back.
func (a *Attention) sinks(b engine.Backend) func() {
	if a.Sinks == nil {
		return func() {}
	}
	s := b.(engine.Sinks)
	s.SetSinks(a.Sinks)
	return func() { s.SetSinks(nil) }
}

// project is q, its gate, k and v for L rows, each [1, L, heads, hd].
func (a *Attention) project(b engine.Backend, x engine.Tensor, L int) (q, gate, k, v engine.Tensor) {
	if a.MLA != nil {
		q, k, v = a.MLA.project(b, x, L, a.NHeads)
		return q, nil, k, v
	}
	if a.Rank != nil {
		q, k = a.Rank.project(b, x, L, a.NHeads, a.HeadDim)
		return q, nil, k, k // the value is the key rotated (keyAsValue)
	}
	if src := a.kvFrom; src != nil { // another layer's keys and values (shareKV)
		q = b.Reshape(a.QProj.Forward(b, x), 1, L, a.NHeads, a.HeadDim)
		if a.QNorm != nil && !a.QKNormAfterRope {
			q = a.QNorm.Forward(b, q)
		}
		if a.RotScale != nil {
			q = b.Mul(q, a.RotScale)
		}
		return q, nil, src.lastK, src.lastV
	}
	var qo, ko, vo engine.Tensor
	if a.QKV != nil {
		parts := qwen.SplitLast(b, a.QKV.Forward(b, x), a.qkvRows)
		qo, ko, vo = parts[0], parts[1], parts[2]
	} else if a.KeysAsValues {
		qo, ko = a.QProj.Forward(b, x), a.KProj.Forward(b, x)
		vo = ko
	} else {
		qo, ko, vo = a.QProj.Forward(b, x), a.KProj.Forward(b, x), a.VProj.Forward(b, x)
	}
	if a.QKWhole {
		qo, ko = a.QNorm.Forward(b, qo), a.KNorm.Forward(b, ko)
	}
	if a.Gated {
		// q_proj packs [query, gate] per head: [1, L, H, 2*hd] -> two [1, L, H, hd].
		qg := b.Reshape(qo, 1, L, a.NHeads, 2*a.HeadDim)
		q = b.Slice(qg, 3, 0, a.HeadDim)
		gate = b.Slice(qg, 3, a.HeadDim, 2*a.HeadDim)
	} else {
		q = b.Reshape(qo, 1, L, a.NHeads, a.HeadDim)
	}
	if a.GateProj != nil {
		gate = a.GateProj.Forward(b, x)
	}
	k = b.Reshape(ko, 1, L, a.NKVHeads, a.HeadDim)
	if a.QNorm != nil && !a.QKWhole && !a.QKNormAfterRope {
		q, k = a.QNorm.Forward(b, q), a.KNorm.Forward(b, k)
	}
	if a.RotScale != nil {
		q, k = b.Mul(q, a.RotScale), b.Mul(k, a.RotScale)
	}
	v = b.Reshape(vo, 1, L, a.NKVHeads, a.HeadDim)
	if a.vOnes != nil {
		v = b.RMSNorm(v, a.vOnes, a.vEps)
	}
	if a.feeds {
		a.lastK, a.lastV = k, v
	}
	return q, gate, k, v
}

// attend is one conversation's attention over L new rows at offset: q, k, v
// [1, L, heads, hd] -> [1, L, H*hd].
func (a *Attention) attend(b engine.Backend, q, k, v engine.Tensor, cache *qwen.KVCache, offset, L int) engine.Tensor {
	q = b.Transpose(q, 0, 2, 1, 3)
	k = b.Transpose(k, 0, 2, 1, 3)
	v = b.Transpose(v, 0, 2, 1, 3)

	// Partial RoPE: only the first RopeDims of head_dim rotate. (The text-only
	// path of Qwen3.5's mrope: all three position streams are the token index,
	// which reduces to plain RoPE over the partial dims — mlx-lm does the same.)
	q, k = a.afterRope(b, a.rope(b, q, offset), a.rope(b, k, offset))
	v = a.keyAsValue(k, v)

	if cache != nil {
		keep := 0
		if a.Window > 0 && L > 1 {
			keep = L + a.Window - 1 // the first new row's window and the rows after it
		}
		k, v = cache.UpdateLast(b, k, v, keep)
	}

	var out engine.Tensor
	if T := k.Shape()[2]; a.Window > 0 && T > a.Window {
		out = a.sdpaWindow(b, q, k, v, L)
	} else {
		out = b.SDPA(q, k, v, a.Scale, L > 1) // [1, H, L, hd]
	}
	return b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, L, a.NHeads*a.HeadDim)
}

// sdpaWindow is attention over a sliding window, the keys past the
// window: the backend's own (engine.WindowAttention), else one query row
// over its last Window keys, else the scores in f32 under a mask. q
// [1, H, L, hd], k and v [1, Hk, T, hd], the queries the last L of the T
// positions -> [1, H, L, hd].
func (a *Attention) sdpaWindow(b engine.Backend, q, k, v engine.Tensor, L int) engine.Tensor {
	if wa, ok := b.(engine.WindowAttention); ok {
		return wa.SDPAWindow(q, k, v, a.Scale, L > 1, a.Window)
	}
	T := k.Shape()[2]
	if L == 1 {
		return b.SDPA(q, b.Slice(k, 2, T-a.Window, T), b.Slice(v, 2, T-a.Window, T), a.Scale, false)
	}
	m := make([]float32, L*T)
	inf := float32(math.Inf(-1))
	for i := 0; i < L; i++ {
		p := T - L + i // query i's position among the keys
		for t := 0; t < T; t++ {
			if t > p || t <= p-a.Window {
				m[i*T+t] = inf
			}
		}
	}
	mask := b.FromFloats(m, L, T)
	G, per := a.NKVHeads, a.NHeads/a.NKVHeads
	dt := engine.F32
	rr, hasDT := b.(engine.RawReader)
	if hasDT {
		dt = rr.DTypeOf(q)
	}
	qg := b.Reshape(b.Cast(q, engine.F32), G, per*L, a.HeadDim)
	kt := b.Transpose(b.Reshape(b.Cast(k, engine.F32), G, T, a.HeadDim), 0, 2, 1)
	scores := b.ScalarMul(b.MatMul(qg, kt), a.Scale) // [G, per*L, T]
	scores = b.Add(b.Reshape(scores, G, per, L, T), mask)
	w := b.Reshape(b.Softmax(scores, 3), G, per*L, T)
	out := b.Reshape(b.MatMul(w, b.Reshape(b.Cast(v, engine.F32), G, T, a.HeadDim)), 1, a.NHeads, L, a.HeadDim)
	if hasDT {
		out = b.Cast(out, dt)
	}
	return out
}

// attendRows is attention for B conversations' next rows on a backend
// that runs it as one op: q and k rotated in one RoPE each, row j at its
// conversation's offset, each row's k and v appended to its own cache, and
// every row's attention in one SDPARows. q, k, v [1, B, heads, hd] ->
// [1, B, H*hd].
func (a *Attention) attendRows(b engine.Backend, ra engine.RowAttention, q, k, v engine.Tensor, caches []*qwen.KVCache, offsets []int) engine.Tensor {
	B := q.Shape()[1]
	// [1, B, heads, hd] -> [1, heads, B, hd]: the rows as the tokens RoPE
	// rotates, each at its own position.
	q, k = a.afterRope(b, a.ropePositions(ra, b.Transpose(q, 0, 2, 1, 3), offsets), a.ropePositions(ra, b.Transpose(k, 0, 2, 1, 3), offsets))
	v = a.keyAsValue(k, b.Transpose(v, 0, 2, 1, 3))
	ks := make([]engine.Tensor, B)
	vs := make([]engine.Tensor, B)
	rp, _ := b.(engine.BatchStepReplayer)
	for j := 0; j < B; j++ {
		if rp != nil {
			rp.AppendRow(j) // a recorded step writes row j's caches at its own inputs
		}
		ks[j], vs[j] = caches[j].Update(b, b.Slice(k, 2, j, j+1), b.Slice(v, 2, j, j+1))
	}
	var out engine.Tensor
	if wa, ok := b.(engine.WindowAttention); ok && a.Window > 0 {
		out = wa.SDPARowsWindow(b.Transpose(q, 2, 1, 0, 3), ks, vs, a.Scale, a.Window)
	} else {
		if a.Window > 0 {
			for j := range ks {
				if T := ks[j].Shape()[2]; T > a.Window {
					ks[j], vs[j] = b.Slice(ks[j], 2, T-a.Window, T), b.Slice(vs[j], 2, T-a.Window, T)
				}
			}
		}
		out = ra.SDPARows(b.Transpose(q, 2, 1, 0, 3), ks, vs, a.Scale) // [B, H, 1, hd]
	}
	return b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, B, a.NHeads*a.HeadDim)
}

// rowRoPE is MEMDOORLLM_ROW_ROPE, on unless 0: a pooled decode step's q, k and
// v go to RoPE and the pool where the projection left them (engine.RowRoPE),
// 10 permuted copies a layer fewer.
var rowRoPE = envvar.Getenv("MEMDOORLLM_ROW_ROPE") != "0"

// SetRowRoPE sets MEMDOORLLM_ROW_ROPE and returns the value it replaces: for tests.
func SetRowRoPE(on bool) bool { old := rowRoPE; rowRoPE = on; return old }

// poolByHint (MEMDOORLLM_POOL_HINT=1) sizes a new pool for the length each
// row's reply reaches, when told (qwen.KVCache.WillReach). Off unless set:
// on moving rows it measured no gain and 0.7 GB more at 20 streams of the
// 27B (r64: 656.2 / 654.7 against 653.6 tok/s, peak 26.5 against 25.8 GB);
// fixed rows give a pool room when a reply reaches past it
// (qwen.GrowPools).
var poolByHint = envvar.Getenv("MEMDOORLLM_POOL_HINT") == "1"

// poolSpare is the room a new pool has past its longest row, in tokens
// (MEMDOORLLM_POOL_SPARE, 512 unset): a pool is made again, its rows copied,
// when a row fills it.
// PoolSpare is poolSpare, for the engine that grows a pool.
func PoolSpare() int { return poolSpare() }

func poolSpare() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_POOL_SPARE")); err == nil && n > 0 {
		return n
	}
	return 512
}

// attendPooled is attention for B conversations' next rows with the B
// conversations' keys and values in one pool (engine.KVPooler): one RoPE
// each for q and k, one append, one attention for every row. A pool is
// made, the caches copied in, when the conversations are not in one in
// this order or it has no room. q, k, v [1, B, heads, hd] -> [1, B, H*hd].
func (a *Attention) attendPooled(b engine.Backend, ra engine.RowAttention, kp engine.KVPooler, q, k, v engine.Tensor, caches []*qwen.KVCache, offsets []int) engine.Tensor {
	return a.attendPooledMasked(b, ra, kp, q, k, v, caches, offsets, poolMask{})
}

// attendPooledMasked is attendPooled with extra added to each row's mask
// (ForwardBatchMasked); nil for none.
func (a *Attention) attendPooledMasked(b engine.Backend, ra engine.RowAttention, kp engine.KVPooler, q, k, v engine.Tensor, caches []*qwen.KVCache, offsets []int, extra poolMask) engine.Tensor {
	B := len(caches)
	pool := a.pooled(kp, caches, offsets)
	// [1, B, heads, hd] -> [1, heads, B, hd]: the rows as the tokens RoPE
	// rotates, each at its own position; then [B, heads, 1, hd].
	lens := make([]int, B)
	for j, o := range offsets {
		lens[j] = o + 1
	}
	var out engine.Tensor
	if rr, ok := b.(engine.RowRoPE); ok && rowRoPE {
		// q, k and v [1, B, H, hd] are [B, H, 1, hd] in the same memory:
		// RoPE where they lie, then reshapes.
		q, k = a.afterRope(b, a.ropeRows(rr, q, offsets), a.ropeRows(rr, k, offsets))
		v = a.keyAsValue(k, v)
		pool.Append(b.Reshape(k, B, a.NKVHeads, 1, a.HeadDim), b.Reshape(v, B, a.NKVHeads, 1, a.HeadDim), offsets)
		out = a.poolAttend(pool, b.Reshape(q, B, a.NHeads, 1, a.HeadDim), lens, extra) // [B, H, 1, hd]
	} else {
		q, k = a.afterRope(b, a.ropePositions(ra, b.Transpose(q, 0, 2, 1, 3), offsets), a.ropePositions(ra, b.Transpose(k, 0, 2, 1, 3), offsets))
		pool.Append(b.Transpose(k, 2, 1, 0, 3), b.Transpose(a.keyAsValue(k, b.Transpose(v, 0, 2, 1, 3)), 2, 1, 0, 3), offsets)
		out = a.poolAttend(pool, b.Transpose(q, 2, 1, 0, 3), lens, extra) // [B, H, 1, hd]
	}
	for j, c := range caches {
		c.Grow(lens[j])
	}
	return b.Reshape(b.Transpose(out, 0, 2, 1, 3), 1, B, a.NHeads*a.HeadDim)
}

// poolAttend is the pool's attention for q, over each row's window when
// the layer has one (engine.WindowPool), with extra added to each row's
// mask when it is not nil (engine.MaskedPool).
func (a *Attention) poolAttend(pool engine.Pool, q engine.Tensor, lens []int, m poolMask) engine.Tensor {
	if m.picks != nil {
		if a.Window > 0 {
			panic("qwen35: an indexer's picks on a sliding window")
		}
		return pool.(engine.PickedPool).AttendPicked(q, lens, a.Scale, m.picks, m.scores, m.r, a.Keep)
	}
	if extra := m.extra; extra != nil {
		if a.Window > 0 {
			panic("qwen35: an indexer's mask on a sliding window")
		}
		if kp, ok := pool.(engine.KeptPool); ok && a.Keep > 0 {
			return kp.AttendKept(q, lens, a.Scale, extra, a.Keep)
		}
		return pool.(engine.MaskedPool).AttendMasked(q, lens, a.Scale, extra)
	}
	if a.Window > 0 {
		if wp, ok := pool.(engine.WindowPool); ok {
			return wp.AttendWindow(q, lens, a.Window, a.Scale)
		}
		panic("qwen35: a sliding window on a pool with no windowed attention")
	}
	return pool.Attend(q, lens, a.Scale)
}

// pooled is the pool the conversations decode this step in: the one their
// caches are lent to, rows in order with room for the step, else a new
// one their keys and values are copied into.
func (a *Attention) pooled(kp engine.KVPooler, caches []*qwen.KVCache, offsets []int) engine.Pool {
	return a.pooledRoomy(kp, caches, offsets, 0)
}

// pooledRoomy is pooled, a new pool made with up to rows rows
// (engine.RoomyRows): as many past the caches' as spareBytes holds.
func (a *Attention) pooledRoomy(kp engine.KVPooler, caches []*qwen.KVCache, offsets []int, rows int) engine.Pool {
	if a.cells != nil {
		return a.cells // the caches are lent to it (cells.join)
	}
	dv := a.HeadDim
	if a.KeysOnly {
		dv = 0
	}
	return poolOf(kp, caches, offsets, rows, a.NKVHeads, a.HeadDim, dv)
}

// poolOf is pooledRoomy for hk heads of keys d wide and values dv wide; dv
// 0 is a pool of keys alone (AppendKeys).
func poolOf(kp engine.KVPooler, caches []*qwen.KVCache, offsets []int, rows, hk, d, dv int) engine.Pool {
	if pool := sharedPool(caches, offsets); pool != nil && (rows == 0 || !tooRoomy(pool.Rows(), len(caches))) {
		return pool
	}
	B := len(caches)
	ks, vs := make([]engine.Tensor, B, max(B, rows)), make([]engine.Tensor, B, max(B, rows))
	room := 0
	told := 0
	for j, c := range caches {
		c.Own()
		ks[j], vs[j] = c.K, c.V
		room = max(room, offsets[j]+1)
		told = max(told, c.UpTo())
	}
	if !poolByHint {
		told = 0
	}
	room = max(room+poolSpare(), told+1)
	if rows > B {
		// A row's keys and values, f16.
		row := hk * room * 2 * (d + dv)
		spare := min(rows-B, roomyPoolBytes/row)
		ks, vs = ks[:B+spare], vs[:B+spare]
	}
	pool := kp.PoolKV(ks, vs, hk, d, dv, room)
	for j, c := range caches {
		c.Lend(pool, j, offsets[j])
	}
	return pool
}

// sharedPool is the pool caches are lent to, rows in order, with room for
// this step; nil when they are not.
func sharedPool(caches []*qwen.KVCache, offsets []int) engine.Pool {
	p, _ := caches[0].Lent()
	if p == nil || p.Rows() < len(caches) || (p.Rows() > len(caches) && engine.RowPrefix == 0 && !engine.RoomyRows) {
		return nil // more rows than caches: the pool's first rows (engine.RowPrefix, engine.RoomyRows)
	}
	for j, c := range caches {
		q, r := c.Lent()
		if q != p || r != j || c.Len() != offsets[j] || offsets[j] >= p.Room() {
			return nil
		}
	}
	return p
}

// output gates the attention rows and projects them back: [1, L, H*hd] -> [1, L, hidden].
func (a *Attention) output(b engine.Backend, out, gate engine.Tensor, L int) engine.Tensor {
	if gate != nil && a.GateHeads {
		out = b.Reshape(b.Mul(b.Reshape(out, 1, L, a.NHeads, a.HeadDim), b.Sigmoid(b.Reshape(gate, 1, L, a.NHeads, 1))), 1, L, a.NHeads*a.HeadDim)
	} else if gate != nil {
		out = b.Mul(out, b.Sigmoid(b.Reshape(gate, 1, L, a.NHeads*a.HeadDim)))
	}
	if a.MLA != nil {
		out = a.MLA.out(b, out, L, a.NHeads)
	}
	return a.OProj.Forward(b, out)
}

// roomyPoolBytes is the most a pool's spare rows take (engine.RoomyRows):
// 32 MiB a layer, 512 MiB over the 27B's 16 attention layers, which is 4
// spare rows at 1,280 tokens and none from 6,400: a spare row of a pool
// costs its whole context, a state's 150 MiB whatever the context.
const roomyPoolBytes = 32 << 20

// rope is RoPE over x at positions offset onwards: at RopeBase, or the
// scaled frequencies.
// keyAsValue is the value a rank attention reads, the key as rotated (k and
// v laid out alike); v for any other attention.
func (a *Attention) keyAsValue(k, v engine.Tensor) engine.Tensor {
	if a.Rank != nil {
		return k
	}
	return v
}

// afterRope norms the rotated q and k by head when the norms come after
// RoPE (QKNormAfterRope); else returns them as they are.
func (a *Attention) afterRope(b engine.Backend, q, k engine.Tensor) (engine.Tensor, engine.Tensor) {
	if !a.QKNormAfterRope || a.QNorm == nil || a.QKWhole {
		return q, k
	}
	return a.QNorm.Forward(b, q), a.KNorm.Forward(b, k)
}

func (a *Attention) rope(b engine.Backend, x engine.Tensor, offset int) engine.Tensor {
	if a.NoRope {
		return x
	}
	if a.RopeLast {
		return a.within(b, x, false, func() engine.Tensor { return a.ropeFirst(b, x, offset) })
	}
	return a.ropeFirst(b, x, offset)
}

// ropeTokens is rope for x laid out [1, L, H, hd] on a backend that
// rotates it there (engine.TokenLayout).
func (a *Attention) ropeTokens(tl engine.TokenLayout, x engine.Tensor, offset int, back bool) engine.Tensor {
	if a.NoRope {
		return x
	}
	f := func() engine.Tensor {
		return tl.RoPETokens(x, a.RopeDims, a.RopeTraditional, a.RopeBase, 1.0, offset, a.RopeFreqs)
	}
	if a.RopeLast {
		return a.within(tl, x, back, f)
	}
	return f()
}

// ropeFirst is rope over a head's first RopeDims values.
func (a *Attention) ropeFirst(b engine.Backend, x engine.Tensor, offset int) engine.Tensor {
	if a.RopeFreqs != nil {
		return b.RoPEFreqs(x, a.RopeDims, a.RopeTraditional, 1.0, offset, a.RopeFreqs)
	}
	return b.RoPE(x, a.RopeDims, a.RopeTraditional, a.RopeBase, 1.0, offset)
}

// within is rope's RoPE of x turning each head's last RopeDims values where
// they are (engine.HeadRoPE), back for the inverse turn. b is the backend.
func (a *Attention) within(b any, x engine.Tensor, back bool, rope func() engine.Tensor) engine.Tensor {
	sh := x.Shape()
	return b.(engine.HeadRoPE).RoPEWithin(sh[len(sh)-1]-a.RopeDims, back, rope)
}

// ropePositions is rope with token i of x at pos[i] (engine.RowAttention).
func (a *Attention) ropePositions(ra engine.RowAttention, x engine.Tensor, pos []int) engine.Tensor {
	if a.NoRope {
		return x
	}
	if a.RopeLast {
		return a.within(ra, x, false, func() engine.Tensor { return a.ropePositionsFirst(ra, x, pos) })
	}
	return a.ropePositionsFirst(ra, x, pos)
}

func (a *Attention) ropePositionsFirst(ra engine.RowAttention, x engine.Tensor, pos []int) engine.Tensor {
	if a.RopeFreqs != nil {
		return ra.(engine.RowRoPEFreqs).RoPEPositionsFreqs(x, a.RopeDims, a.RopeTraditional, 1.0, pos, a.RopeFreqs)
	}
	return ra.RoPEPositions(x, a.RopeDims, a.RopeTraditional, a.RopeBase, 1.0, pos)
}

// ropeRows is rope over a decode step's rows, row j at pos[j]
// (engine.RowRoPE).
func (a *Attention) ropeRows(rr engine.RowRoPE, x engine.Tensor, pos []int) engine.Tensor {
	if a.NoRope {
		return x
	}
	if a.RopeLast {
		return a.within(rr, x, false, func() engine.Tensor { return a.ropeRowsFirst(rr, x, pos) })
	}
	return a.ropeRowsFirst(rr, x, pos)
}

func (a *Attention) ropeRowsFirst(rr engine.RowRoPE, x engine.Tensor, pos []int) engine.Tensor {
	if a.RopeFreqs != nil {
		return rr.(engine.RowRoPEFreqs).RoPERowsFreqs(x, a.RopeDims, a.RopeTraditional, 1.0, pos, a.RopeFreqs)
	}
	return rr.RoPERows(x, a.RopeDims, a.RopeTraditional, a.RopeBase, 1.0, pos)
}
