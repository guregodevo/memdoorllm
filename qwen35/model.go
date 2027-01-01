package qwen35

import (
	"encoding/binary"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"strconv"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Block is one decoder layer: pre-norm + (DeltaNet | gated attention) +
// residual, then pre-norm + dense MLP + residual.
type Block struct {
	InputNorm *qwen.RMSNorm
	Linear    *GatedDeltaNet // set on linear-attention layers
	Attn      *Attention     // set on full-attention layers
	Conv      *ShortConv     // set on short-convolution layers
	Mamba     *Mamba2        // set on Mamba-2 layers
	PostNorm  *qwen.RMSNorm
	FFN       *qwen.MLP
	Experts   *Experts // in FFN's place on a routed-experts layer
	// MixerOut and FFNOut norm the mixer's and the MLP's outputs before
	// they are added (blocks.Layer's MixerOutNorm, FFNOutNorm); nil when
	// the layer has none.
	MixerOut, FFNOut *qwen.RMSNorm
	// ResidualScale multiplies both outputs before they are added
	// (blocks.Model.ResidualScale), 0 for none.
	ResidualScale float32
	// Parallel: the MLP reads the input norm's output too, PostNorm nil
	// (blocks.Layer.Parallel).
	Parallel bool
	// Scalar multiplies the layer's output, residual and all
	// (blocks.LayerScalar), 0 for none.
	Scalar float32
	// Side is experts beside the MLP (blocks.Layer.Side), its router
	// reading the stream: SideNorm norms its input, FFNMid and SideOut the
	// two outputs before they are added; nil for none.
	Side                      *Experts
	SideNorm, FFNMid, SideOut *qwen.RMSNorm
	// laurel, altUp and perLayer are Gemma 3n's blocks beside the mixer and
	// the MLP (streams.go), nil for none.
	laurel   *laurel
	altUp    *altUp
	perLayer *perLayerGate
	// plIn is the layer's per-layer input while the stack runs on one
	// stream (streamsOf.run), nil otherwise.
	plIn engine.Tensor
	// mixHC and ffnHC are the hyper-connections around the mixer and the
	// feed-forward block, in the norms' place (blocks.HyperConnection);
	// ple the n-gram embedding added before the layer; indexed the
	// attention with its indexer (Attn its base). Nil for none.
	mixHC, ffnHC *GatedResidual
	// mixSK and ffnSK are Sinkhorn hyper-connections in their place
	// (blocks.SinkhornHyperConnection, rank.go), nil for none.
	mixSK, ffnSK *SinkhornHC
	ple          *PLE
	// engram the lookup added before the layer (blocks.Engram).
	engram  *Engram
	indexed *IndexedAttention
}

// loadLayer loads a described layer of d: its norms, its mixer (a gated
// delta net, gated or plain attention) and its MLP, each from its block's
// path.
func loadLayer(b engine.Backend, st *safetensors.File, prefix string, d blocks.Model, l blocks.Layer, cfg qwen.Config) (*Block, error) {
	var inNorm *qwen.RMSNorm
	var err error
	if l.InputNorm.Kind != "" { // a post-norm layer has none
		if inNorm, err = loadNorm(b, st, prefix, l.InputNorm, cfg.RMSEps); err != nil {
			return nil, err
		}
	}
	var postNorm *qwen.RMSNorm
	if !l.Parallel && l.FFN.Kind != "" && l.PostNorm.Kind != "" { // a mixer alone has neither
		if postNorm, err = loadNorm(b, st, prefix, l.PostNorm, cfg.RMSEps); err != nil {
			return nil, err
		}
	}
	var ffn *qwen.MLP
	var experts *Experts
	switch l.FFN.Kind {
	case "": // a mixer alone (Nemotron-H's)
	case blocks.RoutedExperts:
		experts, err = LoadExperts(b, st, prefix+l.FFN.Path, cfg, d.ExpertsPerToken, d.NormTopk, d.ExpertSigmoid, float32(d.ExpertScale), float32(d.SwiGLULimit))
		if err == nil {
			experts.Groups, experts.TopGroups = d.ExpertGroups, d.ExpertTopGroups
			experts.SqrtSoftplus, experts.Clamp, experts.SharedClamp = d.ExpertSqrtSoftplus, float32(d.SwiGLUClamp), float32(d.SwiGLUClampShared)
			err = experts.setAct(b, d.Act)
		}
	case blocks.MLP:
		ffn, err = qwen.LoadMLPFor(b, st, prefix+l.FFN.Path, cfg)
	case blocks.FusedMLP:
		ffn, err = qwen.LoadFusedMLPFor(b, st, prefix+l.FFN.Path, cfg)
	case blocks.PlainMLP:
		ffn, err = qwen.LoadPlainMLP(b, st, prefix+l.FFN.Path, cfg)
	default:
		err = fmt.Errorf("qwen35: %s is a %s, not an MLP", l.FFN.Path, l.FFN.Kind)
	}
	if err != nil {
		return nil, err
	}
	if ffn != nil {
		ffn.Gelu, ffn.Relu2 = d.Act == "gelu_tanh", d.Act == "relu2"
		n := prefix + l.FFN.Path + ".act_fn."
		if _, _, err := st.Info(n + "alpha_p"); (err == nil) != (d.Act == "xielu") {
			return nil, fmt.Errorf("%s: the activation %s, and xIELU's parameters there: %v", prefix+l.FFN.Path, d.Act, err == nil)
		}
		if d.Act == "xielu" {
			var p [4]float32
			for i, k := range []string{"alpha_n", "alpha_p", "beta", "eps"} {
				if p[i], err = scalarOf(st, n+k); err != nil {
					return nil, err
				}
			}
			ffn.XIELU = &p
		}
	}
	if l.ActSparsity > 0 {
		if ffn == nil {
			return nil, fmt.Errorf("%s: a sparse gate on a %s", prefix+l.FFN.Path, l.FFN.Kind)
		}
		// The normal's quantile of the share dropped: √2·erfinv(2p − 1).
		ffn.SparseStd = float32(math.Sqrt2 * math.Erfinv(2*l.ActSparsity-1))
	}
	bl := &Block{InputNorm: inNorm, PostNorm: postNorm, FFN: ffn, Experts: experts, ResidualScale: float32(d.ResidualScale), Parallel: l.Parallel}
	if l.Laurel.Kind != "" {
		if bl.laurel, err = loadLaurel(b, st, prefix+l.Laurel.Path, cfg); err != nil {
			return nil, err
		}
	}
	if l.AltUp.Kind != "" {
		if bl.altUp, err = loadAltUp(b, st, prefix+l.AltUp.Path, cfg, d); err != nil {
			return nil, err
		}
	}
	if l.PerLayer.Kind != "" {
		if bl.perLayer, err = loadPerLayerGate(b, st, prefix+l.PerLayer.Path, cfg); err != nil {
			return nil, err
		}
	}
	if l.Scalar.Kind != "" {
		if bl.Scalar, err = scalarOf(st, prefix+l.Scalar.Path+".layer_scalar"); err != nil {
			return nil, err
		}
	}
	for _, o := range []struct {
		n   blocks.Block
		dst **qwen.RMSNorm
	}{{l.MixerOutNorm, &bl.MixerOut}, {l.FFNOutNorm, &bl.FFNOut}, {l.SideNorm, &bl.SideNorm}, {l.FFNMidNorm, &bl.FFNMid}, {l.SideOutNorm, &bl.SideOut}} {
		if o.n.Kind != "" {
			eps := cfg.RMSEps
			if d.OutNormEps > 0 && (o.dst == &bl.MixerOut || o.dst == &bl.FFNOut) {
				eps = float32(d.OutNormEps) // post_norm_eps (Muse Glimmer's)
			}
			if *o.dst, err = loadNorm(b, st, prefix, o.n, eps); err != nil {
				return nil, err
			}
		}
	}
	if l.Side.Kind != "" {
		if bl.Side, err = LoadSideExperts(b, st, prefix+l.Router.Path, prefix+l.Side.Path, cfg, d.ExpertsPerToken, d.NormTopk, float32(d.SwiGLULimit)); err == nil {
			err = bl.Side.setAct(b, d.Act)
		}
		if err != nil {
			return nil, err
		}
	}
	if l.Shared.Kind != "" {
		if experts == nil {
			return nil, fmt.Errorf("%s: a gated shared expert beside no routed experts", prefix+l.Shared.Path)
		}
		if err = experts.loadSharedGated(b, st, prefix+l.Shared.Path, cfg); err != nil {
			return nil, err
		}
	}
	if l.MixerHC.Kind == blocks.SinkhornHyperConnection {
		if bl.mixSK, err = loadSinkhornHC(b, st, prefix+l.MixerHC.Path, d, cfg); err != nil {
			return nil, err
		}
		if bl.ffnSK, err = loadSinkhornHC(b, st, prefix+l.FFNHC.Path, d, cfg); err != nil {
			return nil, err
		}
	} else if l.MixerHC.Kind != "" {
		if bl.mixHC, err = loadGatedResidual(b, st, prefix+l.MixerHC.Path, d, cfg, true); err != nil {
			return nil, err
		}
		if bl.ffnHC, err = loadGatedResidual(b, st, prefix+l.FFNHC.Path, d, cfg, true); err != nil {
			return nil, err
		}
	}
	if l.HeadDim > 0 { // the layer's own heads (Gemma 4's global layers)
		cfg.HeadDim, cfg.NKVHeads = l.HeadDim, l.KVHeads
	}
	switch l.Mixer.Kind {
	case blocks.GatedDeltaNet:
		bl.Linear, err = LoadGatedDeltaNet(b, st, prefix+l.Mixer.Path, cfg)
	case blocks.GatedAttention:
		bl.Attn, err = LoadAttention(b, st, prefix+l.Mixer.Path, cfg)
	case blocks.Attention:
		bl.Attn, err = loadAttention(b, st, prefix+l.Mixer.Path, cfg, false, false, false)
	case blocks.SharedAttention:
		bl.Attn, err = loadAttention(b, st, prefix+l.Mixer.Path, cfg, false, false, true)
	case blocks.FusedAttention:
		bl.Attn, err = loadAttention(b, st, prefix+l.Mixer.Path, cfg, false, true, false)
	case blocks.MLAttention:
		bl.Attn, err = loadMLA(b, st, prefix+l.Mixer.Path, cfg, *d.MLA)
	case blocks.RankAttention:
		bl.Attn, err = loadRank(b, st, prefix+l.Mixer.Path, cfg, *d.Rank, l)
	case blocks.ShortConv:
		bl.Conv, err = LoadShortConv(b, st, prefix+l.Mixer.Path, cfg)
	case blocks.Mamba2:
		bl.Mamba, err = LoadMamba2(b, st, prefix+l.Mixer.Path, cfg, d.Dims.MambaGroups)
	default:
		err = fmt.Errorf("qwen35: %s is a %s, not a mixer of this family", l.Mixer.Path, l.Mixer.Kind)
	}
	if err != nil {
		return nil, err
	}
	if bl.Linear != nil && d.DeltaGate == "sigmoid" {
		bl.Linear.SigmoidGate = true
	}
	if l.Indexer.Kind != "" && d.Rows == nil { // the rows' indexer is theirs (rows.go)
		if bl.Attn == nil {
			return nil, fmt.Errorf("%s: an indexer beside no attention", prefix+l.Indexer.Path)
		}
		idx, err := loadIndexer(b, st, prefix+l.Indexer.Path, d.Indexer, cfg)
		if err != nil {
			return nil, err
		}
		bl.indexed = &IndexedAttention{Base: bl.Attn, Idx: idx}
		bl.Attn.Keep = idx.Budget + idx.Ratio - 1
	}
	if a := bl.Attn; a != nil {
		if d.AttnScale > 0 {
			a.Scale = float32(d.AttnScale)
		}
		if l.RopeBase > 0 { // a windowed layer's own base, unscaled
			a.RopeBase, a.RopeFreqs = float32(l.RopeBase), nil
		} else if f := l.RopeProportional; f > 0 {
			// The whole head's halves; the first f of it at base^(2i/head),
			// the rest at no frequency: the longest period a float32 holds,
			// an angle of 1e-31 at any position (an infinite one read NaN on
			// ggml-cuda).
			a.RopeDims, a.RopeFreqs = a.HeadDim, proportionalFreqs(b, a.RopeBase, a.HeadDim, f)
		} else if len(d.RopeFactors) > 0 {
			// longrope: each pair's frequency divided by its factor, the
			// rotated q and k multiplied by RopeMScale (q·k by its square).
			fs := make([]float32, len(d.RopeFactors))
			for i, f := range d.RopeFactors {
				fs[i] = float32(f * math.Pow(float64(a.RopeBase), float64(2*i)/float64(a.RopeDims)))
			}
			a.RopeFreqs = b.FromFloats(fs, len(fs))
			if a.RopeDims < a.HeadDim && d.RopeMScale != 1 {
				// Only the rotated dimensions (Phi-4-mini's three quarters).
				v := make([]float32, a.HeadDim)
				for i := range v {
					v[i] = 1
					if i < a.RopeDims {
						v[i] = float32(d.RopeMScale)
					}
				}
				a.RotScale = b.FromFloats(v, a.HeadDim)
			} else {
				a.Scale *= float32(d.RopeMScale * d.RopeMScale)
			}
		}
		if f := l.RopePartial; f > 0 { // the layer type's own share (SetZeroTail)
			a.RopeDims, a.RopeFreqs = int(math.Round(f*float64(a.HeadDim))), nil
		}
		a.Window, a.NoRope = l.Window, l.NoRope
	}
	return bl, nil
}

// proportionalFreqs is the head's halves' RoPE periods when the first f of
// it rotates at base^(2i/head) and the rest at no frequency: the longest
// period a float32 holds, an angle of 1e-31 at any position (an infinite
// one read NaN on ggml-cuda).
func proportionalFreqs(b engine.Backend, base float32, headDim int, f float64) engine.Tensor {
	fs := make([]float32, headDim/2)
	for i := range fs {
		fs[i] = math.MaxFloat32
		if i < int(f*float64(headDim))/2 {
			fs[i] = float32(math.Pow(float64(base), float64(2*i)/float64(headDim)))
		}
	}
	return b.FromFloats(fs, len(fs))
}

// scalarOf is a one-number tensor's value (BF16 or F32).
func scalarOf(st *safetensors.File, name string) (float32, error) {
	dt, _, raw, err := st.Get(name)
	if err != nil {
		return 0, err
	}
	switch {
	case dt == "F32" && len(raw) == 4:
		return math.Float32frombits(binary.LittleEndian.Uint32(raw)), nil
	case dt == "BF16" && len(raw) == 2:
		return math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw)) << 16), nil
	}
	return 0, fmt.Errorf("%s: %s of %d bytes, not one number", name, dt, len(raw))
}

// loadNorm loads a described norm: an RMS norm, or a LayerNorm.
func loadNorm(b engine.Backend, st *safetensors.File, prefix string, n blocks.Block, eps float32) (*qwen.RMSNorm, error) {
	if n.Kind == blocks.LayerNorm {
		return qwen.LoadLayerNorm(b, st, prefix+n.Path, eps)
	}
	return qwen.LoadRMSNorm(b, st, prefix+n.Path, eps)
}

// ForwardCached runs the block with its layer cache and position offset.
func (bl *Block) ForwardCached(b engine.Backend, x engine.Tensor, cache qwen.LayerCache, offset int) engine.Tensor {
	var r engine.Tensor
	h := bl.InputNorm.Forward(b, x)
	if bl.Linear != nil {
		var lc *LinearCache
		if cache != nil {
			lc = cache.(*LinearCache)
		}
		r = bl.Linear.Forward(b, h, lc)
	} else if bl.Conv != nil {
		var lc *LinearCache
		if cache != nil {
			lc = cache.(*LinearCache)
		}
		r = bl.Conv.Forward(b, h, lc)
	} else if bl.Mamba != nil {
		var lc *LinearCache
		if cache != nil {
			lc = cache.(*LinearCache)
		}
		r = bl.Mamba.Forward(b, h, lc)
	} else {
		var kv *qwen.KVCache
		if cache != nil {
			kv = cache.(*qwen.KVCache)
		}
		r = bl.Attn.Forward(b, h, kv, offset)
	}
	return bl.residuals(b, x, h, r)
}

// BlockSeen, when set (by a test), gets each layer's input x, its input
// norm's output h and its mixer's output r, in the order the layers run.
var BlockSeen func(x, h, r engine.Tensor)

// residuals adds the mixer's output r to the stream x, then the MLP's,
// each normed first when the layer has the norm, and scaled by
// ResidualScale when it is set. A parallel block's MLP reads h, the
// input norm's output the mixer read, and both are added to x at once.
func (bl *Block) residuals(b engine.Backend, x, h, r engine.Tensor) engine.Tensor {
	if BlockSeen != nil {
		BlockSeen(x, h, r)
	}
	out := bl.added(b, x, h, r)
	if bl.plIn != nil {
		out = bl.perLayer.addOne(b, out, bl.plIn)
	}
	if bl.Scalar != 0 {
		out = b.ScalarMul(out, bl.Scalar)
	}
	return out
}

func (bl *Block) added(b engine.Backend, x, h, r engine.Tensor) engine.Tensor {
	if bl.Parallel {
		var f engine.Tensor
		if bl.Experts != nil {
			f = bl.Experts.Forward(b, h)
		} else {
			f = bl.FFN.Forward(b, h)
		}
		if bl.ResidualScale != 0 {
			r, f = b.ScalarMul(r, bl.ResidualScale), b.ScalarMul(f, bl.ResidualScale)
		}
		return b.Add(b.Add(x, r), f)
	}
	if bl.MixerOut != nil {
		r = bl.MixerOut.Forward(b, r)
	}
	if bl.ResidualScale != 0 {
		r = b.ScalarMul(r, bl.ResidualScale)
	}
	hn := h
	h = b.Add(x, r)
	if bl.laurel != nil { // the low-rank branch of the normed input, and the sum times 1/√2
		h = b.ScalarMul(b.Add(h, bl.laurel.forward(b, hn)), float32(1/math.Sqrt2))
	}
	if bl.FFN == nil && bl.Experts == nil { // a mixer alone
		return h
	}
	var f engine.Tensor
	if bl.Experts != nil {
		f = bl.Experts.Forward(b, bl.PostNorm.Forward(b, h))
	} else {
		f = bl.FFN.Forward(b, bl.PostNorm.Forward(b, h))
	}
	if bl.Side != nil {
		if bl.FFNMid != nil {
			f = bl.FFNMid.Forward(b, f)
		}
		s := bl.Side.ForwardFrom(b, bl.SideNorm.Forward(b, h), h)
		if bl.SideOut != nil {
			s = bl.SideOut.Forward(b, s)
		}
		f = b.Add(f, s)
	}
	if bl.FFNOut != nil {
		f = bl.FFNOut.Forward(b, f)
	}
	if bl.ResidualScale != 0 {
		f = b.ScalarMul(f, bl.ResidualScale)
	}
	return b.Add(h, f)
}

// ForwardBatch runs B conversations' next tokens, x [1, B, hidden], one row
// each, with each conversation's cache for this layer and its offset: the
// norms, projections and MLP once over the B rows, attention and the
// recurrence per conversation.
func (bl *Block) ForwardBatch(b engine.Backend, x engine.Tensor, caches []qwen.LayerCache, offsets []int, held *rowsOn) engine.Tensor {
	var r engine.Tensor
	h := bl.InputNorm.Forward(b, x)
	if bl.Linear != nil {
		lc := make([]*LinearCache, len(caches))
		for j, c := range caches {
			lc[j] = c.(*LinearCache)
		}
		r = bl.Linear.ForwardBatch(b, h, lc, held)
	} else if bl.Conv != nil {
		lc := make([]*LinearCache, len(caches))
		for j, c := range caches {
			lc[j] = c.(*LinearCache)
		}
		r = bl.Conv.ForwardBatch(b, h, lc, held)
	} else if bl.Mamba != nil {
		lc := make([]*LinearCache, len(caches))
		for j, c := range caches {
			lc[j] = c.(*LinearCache)
		}
		r = bl.Mamba.ForwardBatch(b, h, lc, held)
	} else {
		kv := make([]*qwen.KVCache, len(caches))
		for j, c := range caches {
			kv[j] = c.(*qwen.KVCache)
		}
		r = bl.Attn.ForwardBatch(b, h, kv, offsets)
	}
	return bl.residuals(b, x, h, r)
}

// Model is the Qwen3.5 text stack: embedding, hybrid decoder blocks, final
// norm, and an untied quantized lm_head.
type Model struct {
	cells *cells // SetCells
	// place is the device of each layer on a backend that holds several
	// (layerDevices), nil on one.
	place  []int
	Embed  *qwen.QuantEmbedding
	Blocks []*Block
	Norm   *qwen.RMSNorm
	LMHead *qwen.QuantLinear
	Cfg    qwen.Config
	// Desc is what the model is made of: a layer's cache follows its mixer.
	Desc blocks.Model
	// EmbedScale multiplies the embedding's rows (Gemma's sqrt(hidden)), 0
	// or 1 for none: what the checkpoint does not say, set by the engine's
	// self-check (SetEmbedScale).
	EmbedScale float32
	// normRaw and normPlus are each norm's weight as loaded and plus one
	// (SetNormOffset), in norms() order.
	normRaw, normPlus []engine.Tensor
	// streams are the parallel streams and per-layer inputs around the
	// layers (streams.go), nil for one stream.
	streams *streamsOf
	// hc is the hyper-connections' streams and the caches past the layers
	// (hyperstack.go), nil for one stream.
	hc *hyperStack
	// mtp is the multi-token prediction layer a session speculates with
	// (LoadDraft, Speculate), nil for none.
	mtp *mtp
}

// readAs has st give the tensors the description reads, by its names, and
// cfg their quantization.
func readAs(st *safetensors.File, cfg qwen.Config, d blocks.Model) (qwen.Config, error) {
	if err := st.Join(d.Joins); err != nil { // tensors the checkpoint holds in parts
		return cfg, err
	}
	if err := st.AddOne(d.PlusOne); err != nil { // norms it holds less one
		return cfg, err
	}
	st.Rename(d.Renames) // the names the description reads
	st.Stack(d.Stacks)   // numbered experts read stacked
	if d.FP8Block > 0 {  // fp8 weights with block scales (blocks.Infer)
		st.SetFP8Block(d.FP8Block)
	}
	return cfg.RenameQuant(nil, firstParts(d.Joins)).RenameQuant(d.Renames, d.Stacks), nil
}

// firstParts is each joined tensor's first part, whose quantization is the
// whole's (qwen.Config.RenameQuant).
func firstParts(joins map[string][]safetensors.Rows) map[string][]string {
	out := make(map[string][]string, len(joins))
	for name, rows := range joins {
		out[name] = []string{rows[0].Name}
	}
	return out
}

// LoadDescribed loads the stack the description a checkpoint gives
// (blocks.InferDir), under the description's root.
func LoadDescribed(b engine.Backend, st *safetensors.File, cfg qwen.Config, d blocks.Model) (*Model, error) {
	prefix := d.Prefix
	cfg, err := readAs(st, cfg, d)
	if err != nil {
		return nil, err
	}
	// The stack's layers as the description pairs them (Nemotron-H's mixer
	// and MLP, two layers in the checkpoint, are one).
	cfg.Layers = len(d.Layers)
	// What the description read from the config for the stack's blocks.
	if d.RotaryFraction > 0 {
		cfg.PartialRotary = float32(d.RotaryFraction)
	}
	if d.NormEps > 0 {
		cfg.RMSEps = float32(d.NormEps)
	}
	// The attention's scores capped (Gemma 2's): a backend that caps them,
	// set for every attention after this.
	if sc, ok := b.(interface{ SetAttnSoftcap(float32) }); ok {
		sc.SetAttnSoftcap(float32(d.AttnSoftcap))
	} else if d.AttnSoftcap > 0 {
		return nil, fmt.Errorf("qwen35: attention scores capped at %v: this backend has no softcap", d.AttnSoftcap)
	}
	if d.RopeTheta > 0 { // NTK-alpha's base
		cfg.RopeBase = float32(d.RopeTheta)
	}
	place := layerDevices(b, len(d.Layers))
	placeOn(b, place, 0)
	embGS, embBits := cfg.QuantFor(prefix + d.Embed.Path)
	emb, err := qwen.LoadQuantEmbedding(b, st, prefix+d.Embed.Path, embGS, embBits)
	if err != nil {
		return nil, err
	}
	layers := make([]*Block, len(d.Layers))
	for i, l := range d.Layers {
		placeOn(b, place, i)
		if layers[i], err = loadLayer(b, st, prefix, d, l, cfg); err != nil {
			return nil, err
		}
	}
	placeOn(b, place, len(layers))
	var norm *qwen.RMSNorm
	if d.Norm.Kind != "" { // none where the streams' mixer is last
		if norm, err = loadNorm(b, st, prefix, d.Norm, cfg.RMSEps); err != nil {
			return nil, err
		}
	}
	// Layers reading an earlier layer's keys and values (blocks.Layer.KVShared).
	for i, l := range d.Layers {
		if l.KVShared {
			if err := layers[i].Attn.shareKV(layers[l.KVFrom].Attn); err != nil {
				return nil, fmt.Errorf("qwen35: layer %d's keys and values from layer %d: %w", i, l.KVFrom, err)
			}
		}
	}
	m := &Model{Embed: emb, Blocks: layers, Norm: norm, Cfg: cfg, Desc: d, EmbedScale: float32(d.EmbedScale), place: place}
	if m.streams, err = loadStreams(b, st, prefix, cfg, d); err != nil {
		return nil, err
	}
	if m.hc, err = loadHyperStack(b, st, prefix, cfg, d, layers, place); err != nil {
		return nil, err
	}
	if d.Head != nil {
		// With the last layer: on the first device (where the streams'
		// weights left the backend) a step sent its last state back for
		// the head, 0.4 ms of DeepSeek V4.1 Flash's 15 on two RTX PRO
		// 6000 (nsys, 2027-01-01).
		placeOn(b, place, len(layers))
		gs, bits := cfg.QuantFor(prefix + d.Head.Path)
		if m.LMHead, err = qwen.LoadQuantLinear(b, st, prefix+d.Head.Path, gs, bits, false); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func (m *Model) head(b engine.Backend, h engine.Tensor) engine.Tensor {
	var out engine.Tensor
	if m.LMHead != nil {
		placeOn(b, m.place, len(m.Blocks))
		out = m.LMHead.Forward(b, h)
	} else {
		out = m.Embed.AsLinear(b, h)
	}
	if s := m.Desc.LogitScale; s != 0 && s != 1 {
		out = b.ScalarMul(out, float32(s))
	}
	if c := float32(m.Desc.FinalSoftcap); c > 0 {
		out = b.ScalarMul(b.Tanh(b.ScalarMul(out, 1/c)), c)
	}
	return out
}

// forwardCachedT is the ForwardFunc for the shared session loop: logits
// [1, 1, vocab] for the last position of a device index tensor.
func (m *Model) forwardCachedT(b engine.Backend, idsT engine.Tensor, seqLen, offset int, caches []qwen.LayerCache) engine.Tensor {
	if m.hc != nil {
		return m.hyperForward(b, idsT, seqLen, offset, caches, false)
	}
	h := m.runCached(b, idsT, seqLen, offset, caches)
	h = m.Norm.Forward(b, h)
	h = b.Slice(h, 1, seqLen-1, seqLen)
	return m.head(b, h)
}

// forwardAllT is forwardCachedT for every position: [1, seqLen, vocab].
func (m *Model) forwardAllT(b engine.Backend, idsT engine.Tensor, seqLen, offset int, caches []qwen.LayerCache) engine.Tensor {
	if m.hc != nil {
		return m.hyperForward(b, idsT, seqLen, offset, caches, true)
	}
	return m.head(b, m.Norm.Forward(b, m.runCached(b, idsT, seqLen, offset, caches)))
}

// runCached runs the stack over seqLen tokens at offset on one
// conversation's caches -> the stream the final norm reads.
func (m *Model) runCached(b engine.Backend, idsT engine.Tensor, seqLen, offset int, caches []qwen.LayerCache) engine.Tensor {
	h := b.Reshape(m.embed(b, idsT), 1, seqLen, m.Cfg.Hidden)
	return m.run(b, idsT, h, seqLen, func(i int, blk *Block, x engine.Tensor) engine.Tensor {
		var c qwen.LayerCache
		if caches != nil {
			c = caches[i]
		}
		return blk.ForwardCached(b, x, c, offset)
	}, nil)
}

// ForwardBatch is one decode step for B conversations: ids[j] is the next
// token of conversation j, at offsets[j], on its caches[j] -> logits
// [1, B, vocab]. The weights are read once for the B tokens.
func (m *Model) ForwardBatch(b engine.Backend, ids []int32, offsets []int, caches [][]qwen.LayerCache) engine.Tensor {
	return m.forwardBatchT(b, b.FromInt32(ids, len(ids)), offsets, caches, nil)
}

func (m *Model) forwardBatchT(b engine.Backend, idsT engine.Tensor, offsets []int, caches [][]qwen.LayerCache, held *rowsOn) engine.Tensor {
	if m.hc != nil {
		return m.hyperBatch(b, idsT, offsets, caches, held)
	}
	B := len(offsets)
	h := b.Reshape(m.embed(b, idsT), 1, B, m.Cfg.Hidden)
	layer := make([]qwen.LayerCache, B)
	h = m.run(b, idsT, h, B, func(i int, blk *Block, x engine.Tensor) engine.Tensor {
		for j := range caches {
			layer[j] = caches[j][i]
		}
		return blk.ForwardBatch(b, x, layer, offsets, held)
	}, nil)
	return m.head(b, m.Norm.Forward(b, h))
}

// Logits runs a full stateless forward pass, returning last-position logits
// [1, 1, vocab] (test/oracle entry point).
func (m *Model) Logits(b engine.Backend, ids []int32) engine.Tensor {
	caches := m.newCaches()
	return m.forwardCachedT(b, b.FromInt32(ids, len(ids)), len(ids), 0, caches)
}

// LogitsAll runs a full stateless forward pass -> the logits of every
// position, [1, len(ids), vocab].
func (m *Model) LogitsAll(b engine.Backend, ids []int32) engine.Tensor {
	return m.forwardAllT(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches())
}

// Hidden runs a full stateless forward pass and returns the residual stream
// after each of layers' blocks, [1, len(ids), hidden] each, in layers' order.
func (m *Model) Hidden(b engine.Backend, ids []int32, layers []int) []engine.Tensor {
	at := map[int][]int{}
	for i, l := range layers {
		at[l] = append(at[l], i)
	}
	out := make([]engine.Tensor, len(layers))
	caches := m.newCaches()
	idsT := b.FromInt32(ids, len(ids))
	seen := func(i int, h engine.Tensor) {
		for _, j := range at[i] {
			out[j] = h
		}
	}
	if m.hc != nil { // the streams after each layer, [1, T, streams·hidden]
		m.hyperStreams(b, idsT, len(ids), 0, caches, seen)
		return out
	}
	h := b.Reshape(m.embed(b, idsT), 1, len(ids), m.Cfg.Hidden)
	m.run(b, idsT, h, len(ids), func(i int, blk *Block, x engine.Tensor) engine.Tensor {
		return blk.ForwardCached(b, x, caches[i], 0)
	}, seen)
	return out
}

// NewCaches is a conversation's empty caches, one a layer (ForwardBatch's).
func (m *Model) NewCaches() []qwen.LayerCache { return m.newCaches() }

func (m *Model) newCaches() []qwen.LayerCache {
	caches := make([]qwen.LayerCache, m.nCaches())
	for i := range caches {
		caches[i] = m.newCache(i)
	}
	return caches
}

// nCaches is a conversation's caches: a layer's each, and on streams those
// past the layers (hyperStack).
func (m *Model) nCaches() int {
	if m.hc != nil {
		return len(m.hc.kinds)
	}
	return m.Cfg.Layers
}

func (m *Model) newCache(layer int) qwen.LayerCache {
	if m.hc != nil {
		return m.hyperCache(layer)
	}
	if k := m.Desc.Layers[layer].Mixer.Kind; k == blocks.GatedDeltaNet || k == blocks.ShortConv || k == blocks.Mamba2 {
		return &LinearCache{}
	}
	return &qwen.KVCache{}
}

// NewSession returns a prefix-reusing session on the shared generate loop.
// The hybrid cache mix means a diverged prefix resets rather than truncates
// (see LinearCache); prefix extension — the multi-turn case — reuses fully.
func (m *Model) NewSession() *qwen.Session {
	n, k := qwen.LookupFromEnv()
	newCache := m.newCache
	if m.cells != nil {
		newCache = m.cells.newCaches(m)
	}
	s := &qwen.Session{
		NLayers:  m.nCaches(),
		Vocab:    m.Cfg.Vocab,
		Forward:  m.forwardCachedT,
		NewCache: newCache,
	}
	if m.hc != nil && m.hc.budget > 0 {
		// Past the indexers' budget a step's keys are picked on the host.
		budget := m.hc.budget
		s.ReplaysAt = func(offset int) bool { return offset < budget }
	}
	if m.Desc.Rows != nil {
		// A conversation alone on compressed rows builds another graph a
		// step: a token that ends a row writes it, a query reads the rows
		// there are. A step recorded at one token and replayed at the next
		// gave other tokens from the third on (rows/, 2027-01-01, on CUDA
		// and with MEMDOORLLM_GGML_REPLAY=cpu). The step that is recorded is
		// the batched one (forwardRowsBatch), whose rows are step inputs.
		s.ReplaysAt = func(int) bool { return false }
		// And its caches are not cut back to a prefix: after a reply of two
		// tokens or more, the same request read from the shared prefix gave
		// other tokens (rows/ on the CPU backend, and the real build: a
		// repeated request answered "Paris,帕..."), read from its start the
		// same ones. What the cut leaves behind is not found yet (#560).
		s.NoCut = true
	}
	if n > 0 {
		s.ForwardAll, s.LookupN, s.LookupK = m.forwardAllT, n, k
	}
	return s
}

// Rotates reports whether some attention applies RoPE.
func (m *Model) Rotates() bool {
	for _, blk := range m.Blocks {
		if blk.Attn != nil && !blk.Attn.NoRope {
			return true
		}
	}
	return false
}

// NormsHeads reports whether some attention norms each head's q and k
// (whose place, before or after RoPE, the checkpoint does not say).
func (m *Model) NormsHeads() bool {
	for _, blk := range m.Blocks {
		if a := blk.Attn; a != nil && a.QNorm != nil && !a.QKWhole && !a.NoRope {
			return true
		}
	}
	return false
}

// SetNormedValues norms every attention's value heads (no weight) and reads
// q·k at scale 1, or as loaded: a head's width's inverse root, or the
// config's (blocks.Model.AttnScale).
func (m *Model) SetNormedValues(b engine.Backend, values, unscaled bool) {
	for _, blk := range m.Blocks {
		a := blk.Attn
		if a == nil || a.MLA != nil {
			continue
		}
		a.SetValueNorm(b, values, m.Cfg.RMSEps)
		if a.loadedScale == 0 {
			a.loadedScale = a.Scale
		}
		a.Scale = a.loadedScale
		if unscaled {
			a.Scale = 1
		}
	}
}

// SetQKNormAfterRope runs every attention's per-head q and k norms on the
// rotated q and k (on), or before RoPE.
func (m *Model) SetQKNormAfterRope(on bool) {
	for _, blk := range m.Blocks {
		if blk.Attn != nil {
			blk.Attn.QKNormAfterRope = on
		}
	}
}

// MixesWindows reports whether some attention reads a sliding window and
// some every key: whether the latter rotate (Gemma's) or not (Cohere 2's)
// the checkpoint does not say.
func (m *Model) MixesWindows() bool {
	windowed, global := false, false
	for i, blk := range m.Blocks {
		if a := blk.Attn; a != nil && !m.Desc.Layers[i].NoRope {
			windowed = windowed || a.Window > 0
			global = global || a.Window == 0
		}
	}
	return windowed && global
}

// SetGlobalNoRope makes the attentions that read every key rotate nothing
// (on), or as described.
func (m *Model) SetGlobalNoRope(on bool) { m.SetNoRope(on, false) }

// SetNoRope makes the attentions that read every key rotate nothing
// (global), or every attention (all), or as described.
func (m *Model) SetNoRope(global, all bool) {
	for i, blk := range m.Blocks {
		if a := blk.Attn; a != nil {
			a.NoRope = m.Desc.Layers[i].NoRope || all || global && a.Window == 0
		}
	}
}

// TypePartial reports whether some layer's type rotates its own share of
// the head (blocks.Layer.RopePartial), whose layout SetZeroTail switches.
func (m *Model) TypePartial() bool {
	for i, blk := range m.Blocks {
		if blk.Attn != nil && m.Desc.Layers[i].RopePartial > 0 {
			return true
		}
	}
	return false
}

// SetZeroTail rotates those layers' shares as the whole head's halves, the
// first share at base^(-2i/head) and the rest at none (LFM3's port: no key
// says it), or (off) as transformers' default RoPE: the first share's
// halves at base^(-2i/share).
func (m *Model) SetZeroTail(b engine.Backend, on bool) {
	for i, blk := range m.Blocks {
		a, f := blk.Attn, m.Desc.Layers[i].RopePartial
		if a == nil || f <= 0 {
			continue
		}
		if on {
			a.RopeDims, a.RopeFreqs = a.HeadDim, proportionalFreqs(b, a.RopeBase, a.HeadDim, f)
		} else {
			a.RopeDims, a.RopeFreqs = int(math.Round(f*float64(a.HeadDim))), nil
		}
	}
}

// StateBesideRope reports whether some attention rotates beside Mamba-2
// mixers: a hybrid whose attention may read no positions, the Mamba-2
// layers giving them (Nemotron-H's), which neither its config nor its
// tensors say (SetNoRope).
func (m *Model) StateBesideRope() bool {
	mamba := false
	for _, blk := range m.Blocks {
		mamba = mamba || blk.Mamba != nil
	}
	return mamba && m.Rotates()
}

// MambaGroups reports whether some Mamba-2 mixer has groups: its gated
// norm over each group's channels or over all of them, which the
// checkpoint does not say (SetMambaNormWhole).
func (m *Model) MambaGroups() bool {
	for _, blk := range m.Blocks {
		if blk.Mamba != nil && blk.Mamba.G > 1 {
			return true
		}
	}
	return false
}

// SetMambaNormWhole norms every Mamba-2 mixer's gated output over all its
// channels (on), or over each group's.
func (m *Model) SetMambaNormWhole(b engine.Backend, on bool) {
	for _, blk := range m.Blocks {
		if mb := blk.Mamba; mb != nil {
			mb.setNormGroups(b, map[bool]int{true: 1, false: mb.G}[on])
		}
	}
}

// SetRopeTraditional sets every attention's RoPE layout: adjacent pairs
// when pairs, the two halves of a head otherwise.
func (m *Model) SetRopeTraditional(pairs bool) {
	for _, blk := range m.Blocks {
		if blk.Attn != nil {
			blk.Attn.RopeTraditional = pairs
		}
	}
}

// nllChunk is how many tokens NLL reads in one forward, the same on every
// card. In one forward the self-check's 1,796-token text needed more than
// the 7.2 GB that Qwen4-35B-A3B oQ4e leaves of an RTX 5090's 32, and the
// server never started (2026-12-26).
const nllChunk = 512

// NLL is the mean negative log-likelihood of each of ids after the ones
// before it: the log of the perplexity. The ids are read nllChunk at a time
// on one set of caches, as a prompt is.
func (m *Model) NLL(b engine.Backend, ids []int32, from int) float64 {
	return m.nllIn(b, ids, from, nllChunk)
}

func (m *Model) nllIn(b engine.Backend, ids []int32, from, chunk int) float64 {
	caches := m.newCaches()
	first, sum, n := max(from, 1)-1, 0.0, 0
	for at := 0; at < len(ids); at += chunk {
		end := min(at+chunk, len(ids))
		logits := b.Floats(m.forwardAllT(b, b.FromInt32(ids[at:end], end-at), end-at, at, caches))
		if start, last := max(first, at), min(end, len(ids)-1); start < last {
			v := len(logits) / (end - at)
			sum += qwen.SumNLL(logits[(start-at)*v:(last-at)*v], ids[start+1:last+1])
			n += last - start
		}
	}
	if n == 0 {
		return math.NaN()
	}
	return sum / float64(n)
}

// embed is the embedding's rows of ids, scaled by EmbedScale.
func (m *Model) embed(b engine.Backend, ids engine.Tensor) engine.Tensor {
	e := m.Embed.Forward(b, ids)
	if m.EmbedScale != 0 && m.EmbedScale != 1 {
		e = b.ScalarMul(e, m.EmbedScale)
	}
	return e
}

// SetEmbedScale sets the embedding's scale (EmbedScale).
func (m *Model) SetEmbedScale(s float32) { m.EmbedScale = s }

// EmbedRowRMS is the mean RMS of 64 rows spread through the embedding
// table, and their spread: the largest distance from the mean, over it.
func (m *Model) EmbedRowRMS(b engine.Backend) (mean, spread float64) {
	const n = 64
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32((i*m.Cfg.Vocab/n + 7) % m.Cfg.Vocab)
	}
	rows := b.Floats(m.Embed.Forward(b, b.FromInt32(ids, n)))
	h := len(rows) / n
	rms := make([]float64, n)
	for i := range rms {
		var s float64
		for _, v := range rows[i*h : (i+1)*h] {
			s += float64(v) * float64(v)
		}
		rms[i] = math.Sqrt(s / float64(h))
		mean += rms[i] / n
	}
	for _, r := range rms {
		spread = max(spread, math.Abs(r-mean)/mean)
	}
	return mean, spread
}

// norms is every RMS norm of the model: the layers', their attention's q
// and k norms, the final one.
func (m *Model) norms() []*qwen.RMSNorm {
	var out []*qwen.RMSNorm
	for _, bl := range m.Blocks {
		for _, n := range []*qwen.RMSNorm{bl.InputNorm, bl.PostNorm, bl.MixerOut, bl.FFNOut, bl.SideNorm, bl.FFNMid, bl.SideOut} {
			if n != nil {
				out = append(out, n)
			}
		}
		if bl.Attn != nil && bl.Attn.QNorm != nil {
			out = append(out, bl.Attn.QNorm)
			if bl.Attn.kvFrom == nil { // a shared layer's is its source's
				out = append(out, bl.Attn.KNorm)
			}
		}
		if bl.laurel != nil {
			out = append(out, bl.laurel.norm)
		}
		if bl.altUp != nil {
			out = append(out, bl.altUp.routerNorm)
		}
		if bl.perLayer != nil {
			out = append(out, bl.perLayer.norm)
		}
	}
	if s := m.streams; s != nil && s.perNorm != nil {
		out = append(out, s.perNorm)
	}
	if m.Norm != nil { // none on streams, whose mixer is last
		out = append(out, m.Norm)
	}
	return out
}

// SetNormOffset makes every norm scale by its weight plus one (on), as
// Gemma's checkpoints store it, or by its weight as loaded: what the
// checkpoint does not say, set by the engine's self-check. The delta
// net's own gated norm is not one of them.
func (m *Model) SetNormOffset(b engine.Backend, on bool) {
	ns := m.norms()
	if m.normRaw == nil {
		for _, n := range ns {
			m.normRaw = append(m.normRaw, n.Weight)
		}
	}
	if on && m.normPlus == nil {
		for _, w := range m.normRaw {
			m.normPlus = append(m.normPlus, b.ScalarAdd(w, 1))
		}
	}
	for i, n := range ns {
		if on {
			n.Weight = m.normPlus[i]
		} else {
			n.Weight = m.normRaw[i]
		}
	}
}

// SetFinalNormPlain makes the last norm, the one before the head, scale by
// its weight as loaded where the layers' scale by theirs plus one (Muse
// Glimmer 1.5's), or as they do. Called after SetNormOffset.
func (m *Model) SetFinalNormPlain(on bool) {
	if m.Norm == nil || m.normPlus == nil {
		return
	}
	last := len(m.normRaw) - 1 // norms() ends with it
	if on {
		m.Norm.Weight = m.normRaw[last]
	} else {
		m.Norm.Weight = m.normPlus[last]
	}
}

// KeepNormOffset drops the weights SetNormOffset does not use now.
func (m *Model) KeepNormOffset() { m.normRaw, m.normPlus = nil, nil }

// layerDevices is the device of each of n layers on a backend that holds
// several (engine.DevicePlacer): whole layers in order, as many on each
// device, or the first MEMDOORLLM_GGML_SPLIT on the first of two. The
// embedding is with the first layer; the final norm, the streams' mixer
// and the head with the last. Nil on one device.
func layerDevices(b engine.Backend, n int) []int {
	p, ok := b.(engine.DevicePlacer)
	if !ok || p.Devices() < 2 || n == 0 {
		return nil
	}
	k, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_SPLIT"))
	if k == 0 {
		k = SplitFirst
	}
	return LayerSplit(n, p.Devices(), k)
}

// SplitFirst is the layers on the first of two devices when
// MEMDOORLLM_GGML_SPLIT does not say, 0 for as many on each: the split
// that leaves the two devices holding the same, which the plan counts from
// the checkpoint before it is read (llm bestSplit). As many layers on each
// left DeepSeek V4.1 Flash's second RTX PRO 6000 2 GB free of 96 and its
// first 20: a 2,048-token chunk of a long prompt found no room and was
// read 256 tokens at a time (2027-01-01).
var SplitFirst int

// LayerSplit is the device of each of n layers over devs devices: as many
// whole layers on each, in order, or the first `first` of them on the
// first of two when first is in 1..n-1 (MEMDOORLLM_GGML_SPLIT). The rule a
// model loads by (layerDevices) and a plan made before it reads
// (llm.Explain).
func LayerSplit(n, devs, first int) []int {
	place := make([]int, n)
	for i := range place {
		place[i] = i * devs / n
	}
	if first > 0 && first < n {
		for i := range place {
			place[i] = 0
			if i >= first {
				place[i] = 1
			}
		}
	}
	return place
}

// placeOn makes layer i's device the backend's current one; i past the
// layers is the last one's.
func placeOn(b engine.Backend, place []int, i int) {
	if place == nil {
		return
	}
	b.(engine.DevicePlacer).PlaceOn(place[min(max(i, 0), len(place)-1)])
}
