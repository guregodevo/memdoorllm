package qwen35

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// The blocks beside a layer's mixer and MLP in Gemma 3n's stack
// (blocks.Laurel, blocks.AltUp, blocks.PerLayerGate) and the model's parallel
// streams and per-layer inputs around the layers (blocks.Model.AltUpStreams,
// blocks.Model.PerLayer), as transformers' and MLX's Gemma3n run them.
//
// The streams are one tensor [T, n, hidden] for T rows (a prompt's tokens,
// or a batch's conversations): the layers read the first, [1, T, hidden], as
// they read the stream of a model with one.

// laurel is a low-rank branch: h + norm(right(left(h))) (blocks.Laurel).
type laurel struct {
	left, right *qwen.QuantLinear
	norm        *qwen.RMSNorm
}

func (l *laurel) forward(b engine.Backend, h engine.Tensor) engine.Tensor {
	return b.Add(h, l.norm.Forward(b, l.right.Forward(b, l.left.Forward(b, h))))
}

// altUp is a layer's mixing of the n streams (blocks.AltUp).
type altUp struct {
	n          int
	routerNorm *qwen.RMSNorm
	router     *qwen.QuantLinear
	// pred [1, n·n, n] and corr [1, n, n]: the coefficients' weights, f32,
	// clipped (blocks.Model.AltUpClip). Their products with the router's n
	// outputs are taken one by one and summed, as f32 as MLX's: a matmul of
	// many rows runs in TF32 on ggml-cuda (cuBLAS).
	pred, corr engine.Tensor
	// outScale multiplies the first stream before the per-layer gate reads
	// it, nil for none (blocks.Model.AltUpScale).
	outScale engine.Tensor
	hidden   int
}

// perLayerGate is a layer's per-layer input (blocks.PerLayerGate).
type perLayerGate struct {
	gate, proj *qwen.QuantLinear
	norm       *qwen.RMSNorm
}

// streamsOf are a model's streams and per-layer inputs, nil for one
// stream without them. n is 1 for per-layer inputs on one stream (Gemma 4's
// E2B and E4B): each layer's gate reads its output and adds to it.
type streamsOf struct {
	n               int
	proj, unembed   []*qwen.QuantLinear
	perEmbed        *qwen.QuantEmbedding // [vocab, layers·width], padded to the vocabulary
	perProj         *qwen.QuantLinear
	perNorm         *qwen.RMSNorm
	width, layers   int
	hidden          int
	others          engine.Tensor // [1, n, 1]: 0 for the first stream, 1 for the others
	perScale, plMix float32
}

// floatsOf is a tensor's values as f32 (F32, BF16 or F16) and its shape.
func floatsOf(st *safetensors.File, name string) ([]float32, []int, error) {
	dt, shape, raw, err := st.Get(name)
	if err != nil {
		return nil, nil, err
	}
	var out []float32
	switch dt {
	case "F32":
		for i := 0; i+4 <= len(raw); i += 4 {
			out = append(out, math.Float32frombits(binary.LittleEndian.Uint32(raw[i:])))
		}
	case "BF16":
		for i := 0; i+2 <= len(raw); i += 2 {
			out = append(out, math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[i:]))<<16))
		}
	case "F16":
		for i := 0; i+2 <= len(raw); i += 2 {
			out = append(out, halfToFloat(binary.LittleEndian.Uint16(raw[i:])))
		}
	default:
		return nil, nil, fmt.Errorf("%s: %s, not floats", name, dt)
	}
	return out, shape, nil
}

func halfToFloat(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp, frac := int32(h>>10)&0x1f, uint32(h&0x3ff)
	switch {
	case exp == 0 && frac == 0:
		return math.Float32frombits(sign)
	case exp == 0: // subnormal: frac·2^-24
		v := float32(frac) / (1 << 24)
		if sign != 0 {
			v = -v
		}
		return v
	case exp == 31:
		return math.Float32frombits(sign | 0x7f800000 | frac<<13)
	}
	return math.Float32frombits(sign | uint32(exp-15+127)<<23 | frac<<13)
}

func loadLinear(b engine.Backend, st *safetensors.File, cfg qwen.Config, path string) (*qwen.QuantLinear, error) {
	gs, bits := cfg.QuantFor(path)
	return qwen.LoadQuantLinear(b, st, path, gs, bits, false)
}

func loadLaurel(b engine.Backend, st *safetensors.File, path string, cfg qwen.Config) (*laurel, error) {
	var l laurel
	var err error
	if l.left, err = loadLinear(b, st, cfg, path+".linear_left"); err != nil {
		return nil, err
	}
	if l.right, err = loadLinear(b, st, cfg, path+".linear_right"); err != nil {
		return nil, err
	}
	if l.norm, err = qwen.LoadRMSNorm(b, st, path+".post_laurel_norm", cfg.RMSEps); err != nil {
		return nil, err
	}
	return &l, nil
}

func loadAltUp(b engine.Backend, st *safetensors.File, path string, cfg qwen.Config, d blocks.Model) (*altUp, error) {
	n := d.AltUpStreams
	a := &altUp{n: n, hidden: cfg.Hidden}
	var err error
	if a.routerNorm, err = qwen.LoadRMSNorm(b, st, path+".router_norm", cfg.RMSEps); err != nil {
		return nil, err
	}
	if a.router, err = loadLinear(b, st, cfg, path+".modality_router"); err != nil {
		return nil, err
	}
	coefs := func(name string, rows int) (engine.Tensor, error) {
		w, sh, err := floatsOf(st, path+"."+name+".weight")
		if err != nil {
			return nil, err
		}
		if len(sh) != 2 || sh[0] != rows || sh[1] != n {
			return nil, fmt.Errorf("%s.%s.weight: shape %v, [%d, %d]", path, name, sh, rows, n)
		}
		if c := float32(d.AltUpClip); c > 0 {
			for i, v := range w {
				w[i] = max(-c, min(c, v))
			}
		}
		return b.FromFloats(w, 1, rows, n), nil
	}
	if a.pred, err = coefs("prediction_coefs", n*n); err != nil {
		return nil, err
	}
	if a.corr, err = coefs("correction_coefs", n); err != nil {
		return nil, err
	}
	if d.AltUpScale {
		s, sh, err := floatsOf(st, path+".correct_output_scale")
		if err != nil {
			return nil, err
		}
		if len(sh) != 1 || sh[0] != cfg.Hidden {
			return nil, fmt.Errorf("%s.correct_output_scale: shape %v, [%d]", path, sh, cfg.Hidden)
		}
		a.outScale = b.FromFloats(s, cfg.Hidden)
	}
	return a, nil
}

func loadPerLayerGate(b engine.Backend, st *safetensors.File, path string, cfg qwen.Config) (*perLayerGate, error) {
	var g perLayerGate
	var err error
	if g.gate, err = loadLinear(b, st, cfg, path+".per_layer_input_gate"); err != nil {
		return nil, err
	}
	if g.proj, err = loadLinear(b, st, cfg, path+".per_layer_projection"); err != nil {
		return nil, err
	}
	if g.norm, err = qwen.LoadRMSNorm(b, st, path+".post_per_layer_input_norm", cfg.RMSEps); err != nil {
		return nil, err
	}
	return &g, nil
}

// loadStreams loads the model's streams and per-layer inputs, nil for one
// stream.
func loadStreams(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, d blocks.Model) (*streamsOf, error) {
	if d.AltUpStreams < 2 && d.PerLayer == nil {
		return nil, nil
	}
	s := &streamsOf{n: max(d.AltUpStreams, 1), layers: len(d.Layers), hidden: cfg.Hidden}
	for i := range d.AltUpProj {
		p, err := loadLinear(b, st, cfg, prefix+d.AltUpProj[i].Path)
		if err != nil {
			return nil, err
		}
		u, err := loadLinear(b, st, cfg, prefix+d.AltUpUnembed[i].Path)
		if err != nil {
			return nil, err
		}
		s.proj, s.unembed = append(s.proj, p), append(s.unembed, u)
	}
	mask := make([]float32, s.n)
	for i := 1; i < s.n; i++ {
		mask[i] = 1
	}
	s.others = b.FromFloats(mask, 1, s.n, 1)
	if p := d.PerLayer; p != nil {
		gs, bits := cfg.QuantFor(prefix + p.Embed.Path)
		var err error
		if s.perEmbed, err = qwen.LoadQuantEmbeddingRows(b, st, prefix+p.Embed.Path, gs, bits, max(cfg.Vocab, p.Vocab)); err != nil {
			return nil, err
		}
		if s.perProj, err = loadLinear(b, st, cfg, prefix+p.Proj.Path); err != nil {
			return nil, err
		}
		if s.perNorm, err = qwen.LoadRMSNorm(b, st, prefix+p.Norm.Path, cfg.RMSEps); err != nil {
			return nil, err
		}
		s.width = p.Width
		s.perScale = float32(math.Sqrt(float64(p.Width)))
		s.plMix = float32(1 / math.Sqrt2)
	}
	return s, nil
}

// rms is each row's root mean square, [1, T, 1] of x [1, T, hidden].
func rms(b engine.Backend, x engine.Tensor) engine.Tensor {
	lo := b.(engine.LoopOps)
	return lo.Sqrt(b.ExpandDims(b.Mean(b.Mul(x, x), -1), -1))
}

// first is the first stream of s [T, n, hidden], [1, T, hidden].
func first(b engine.Backend, s engine.Tensor, T, hidden int) engine.Tensor {
	return b.Reshape(b.Slice(s, 1, 0, 1), 1, T, hidden)
}

// perLayerInputs is every layer's input for the rows of ids, [T, layers,
// width], from the embedded rows h [1, T, hidden]: the table's row times
// √width, plus h's projection times hidden^-½ normed a layer at a time, the
// sum times 1/√2.
func (s *streamsOf) perLayerInputs(b engine.Backend, ids, h engine.Tensor, T int) engine.Tensor {
	if s.perEmbed == nil {
		return nil
	}
	e := b.Reshape(b.ScalarMul(s.perEmbed.Forward(b, ids), s.perScale), T, s.layers, s.width)
	p := b.ScalarMul(s.perProj.Forward(b, h), float32(1/math.Sqrt(float64(s.hidden))))
	p = s.perNorm.Forward(b, b.Reshape(p, T, s.layers, s.width))
	return b.ScalarMul(b.Add(p, e), s.plMix)
}

// open is the streams of the embedded rows h [1, T, hidden]: h, and each
// projection of it rescaled to its RMS, [T, n, hidden].
func (s *streamsOf) open(b engine.Backend, h engine.Tensor, T int) engine.Tensor {
	lo := b.(engine.LoopOps)
	target := rms(b, h)
	out := b.Reshape(h, T, 1, s.hidden)
	for _, p := range s.proj {
		u := p.Forward(b, h)
		u = b.Mul(u, lo.Div(target, rms(b, u)))
		out = b.Concat(out, b.Reshape(u, T, 1, s.hidden), 1)
	}
	return out
}

// close is the stream the final norm reads, [1, T, hidden]: the first, and
// each other through its projection rescaled to the first's RMS, their mean.
func (s *streamsOf) close(b engine.Backend, st engine.Tensor, T int) engine.Tensor {
	lo := b.(engine.LoopOps)
	x0 := first(b, st, T, s.hidden)
	target := rms(b, x0)
	sum := x0
	for i, p := range s.unembed {
		u := p.Forward(b, b.Reshape(b.Slice(st, 1, i+1, i+2), 1, T, s.hidden))
		sum = b.Add(sum, b.Mul(u, lo.Div(target, rms(b, u))))
	}
	return b.ScalarMul(sum, 1/float32(s.n))
}

// modalities is the router's tanh of x [1, T, hidden]: [T, n].
func (a *altUp) modalities(b engine.Backend, x engine.Tensor, T int) engine.Tensor {
	r := a.router.Forward(b, b.ScalarMul(a.routerNorm.Forward(b, x), 1/float32(a.hidden)))
	return b.Reshape(b.Tanh(r), T, a.n)
}

// coefs is w [1, rows, n] applied to m [T, n]: [T, rows], each output the
// sum of its n products.
func (a *altUp) coefs(b engine.Backend, m, w engine.Tensor, T, rows int) engine.Tensor {
	prod := b.Mul(b.Reshape(m, T, 1, a.n), w) // [T, rows, n]
	return b.ScalarMul(b.Mean(prod, -1), float32(a.n))
}

// predict is each stream's prediction before the layer, [T, n, hidden]: the
// stream plus the router's mixing of every stream into it.
func (a *altUp) predict(b engine.Backend, s engine.Tensor, T int) engine.Tensor {
	m := a.modalities(b, first(b, s, T, a.hidden), T)
	c := b.Reshape(a.coefs(b, m, a.pred, T, a.n*a.n), T, a.n, a.n) // [t, into, from]
	var mixed engine.Tensor
	for k := 0; k < a.n; k++ { // each stream's share of every prediction, summed in order
		term := b.Mul(b.Slice(c, 2, k, k+1), b.Slice(s, 1, k, k+1)) // [T, n, 1]·[T, 1, hidden]
		if mixed == nil {
			mixed = term
		} else {
			mixed = b.Add(mixed, term)
		}
	}
	return b.Add(mixed, s)
}

// correct is the streams after the layer, out [1, T, hidden] its output on
// the first prediction: each prediction plus out's change from the first
// times the router's weight plus one.
func (a *altUp) correct(b engine.Backend, pred, out engine.Tensor, T int) engine.Tensor {
	m := a.modalities(b, out, T)
	w := b.Reshape(b.ScalarAdd(a.coefs(b, m, a.corr, T, a.n), 1), T, a.n, 1)
	change := b.Add(out, b.ScalarMul(first(b, pred, T, a.hidden), -1))
	return b.Add(b.Mul(b.Reshape(change, T, 1, a.hidden), w), pred)
}

// add is the per-layer input in [1, T, width] added to every stream but the
// first of s [T, n, hidden].
func (g *perLayerGate) add(b engine.Backend, a *altUp, s *streamsOf, st, in engine.Tensor, T int) engine.Tensor {
	x := first(b, st, T, a.hidden)
	if a.outScale != nil {
		x = b.Mul(x, a.outScale)
	}
	p := g.norm.Forward(b, g.proj.Forward(b, b.Mul(b.Gelu(g.gate.Forward(b, x)), in)))
	return b.Add(st, b.Mul(b.Reshape(p, T, 1, a.hidden), s.others))
}

// addOne is the layer's output out [1, T, hidden] with the gate's of it
// and the layer's input in [1, T, width] added, on one stream.
func (g *perLayerGate) addOne(b engine.Backend, out, in engine.Tensor) engine.Tensor {
	return b.Add(out, g.norm.Forward(b, g.proj.Forward(b, b.Mul(b.Gelu(g.gate.Forward(b, out)), in))))
}

// run runs the stack over the embedded rows h [1, T, hidden] of ids, each
// layer by layer(i, blk, x) on its stream x; seen, when set, gets the
// stream after each layer (the first, with streams). It returns the stream
// the final norm reads.
func (m *Model) run(b engine.Backend, ids, h engine.Tensor, T int, layer func(i int, blk *Block, x engine.Tensor) engine.Tensor, seen func(i int, h engine.Tensor)) engine.Tensor {
	s := m.streams
	if s == nil {
		for i, blk := range m.Blocks {
			h = layer(i, blk, h)
			if seen != nil {
				seen(i, h)
			}
		}
		return h
	}
	pl := s.perLayerInputs(b, ids, h, T)
	if s.n == 1 {
		// One stream: the layer adds its gate's output before its scalar
		// (residuals).
		for i, blk := range m.Blocks {
			blk.plIn = b.Reshape(b.Slice(pl, 1, i, i+1), 1, T, s.width)
			h = layer(i, blk, h)
			blk.plIn = nil
			if seen != nil {
				seen(i, h)
			}
		}
		return h
	}
	st := s.open(b, h, T)
	for i, blk := range m.Blocks {
		a := blk.altUp
		pred := a.predict(b, st, T)
		out := layer(i, blk, first(b, pred, T, s.hidden))
		st = a.correct(b, pred, out, T)
		if g := blk.perLayer; g != nil {
			st = g.add(b, a, s, st, b.Reshape(b.Slice(pl, 1, i, i+1), 1, T, s.width), T)
		}
		if seen != nil {
			seen(i, first(b, st, T, s.hidden))
		}
	}
	return s.close(b, st, T)
}
