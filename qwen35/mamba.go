package qwen35

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Mamba2 is Mamba-2's mixer (blocks.Mamba2): in_proj gives the gate z,
// the convolution's input xBC and each head's step dt; the convolution
// (depthwise, causal, with its bias, then SiLU) gives x, B and C; the
// selective scan (engine.SSMScanner) runs each head's state of P×N over
// the rows; D·x is added; the result times SiLU(z) is RMS-normed, then
// out_proj. A conversation's LinearCache keeps the convolution's tail and
// the states [H, P, N] in f32.
type Mamba2 struct {
	InProj, OutProj *qwen.QuantLinear
	ConvW, ConvB    engine.Tensor // [convDim, K, 1], [convDim] or nil
	DtBias, NegA, D engine.Tensor // [H] each; NegA = -exp(A_log), f32
	NormW           engine.Tensor // [H*P]
	Eps             float32
	H, P, G, N, K   int
	// NormGroups is how many groups the gated norm runs over, each of
	// H*P/NormGroups channels: 1 (Granite 4.0 H's), or G (Nemotron-H's,
	// mamba_ssm's group_size); ones is a group's unit weight.
	NormGroups int
	ones       engine.Tensor
}

// setNormGroups norms the gated output over n groups.
func (m *Mamba2) setNormGroups(b engine.Backend, n int) {
	m.NormGroups = n
	if n > 1 {
		w := make([]float32, m.H*m.P/n)
		for i := range w {
			w[i] = 1
		}
		m.ones = b.FromFloats(w, len(w))
	}
}

// convDim is the convolution's channels: x, then B and C.
func (m *Mamba2) convDim() int { return m.H*m.P + 2*m.G*m.N }

// LoadMamba2 loads the layer under prefix (".../mamba"), of groups groups.
func LoadMamba2(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, groups int) (*Mamba2, error) {
	load := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, false)
	}
	m := &Mamba2{Eps: cfg.RMSEps, G: groups}
	var err error
	if m.InProj, err = load("in_proj"); err != nil {
		return nil, err
	}
	if m.OutProj, err = load("out_proj"); err != nil {
		return nil, err
	}
	plain := func(name string) (engine.Tensor, error) { return qwen.LoadTensor(b, st, prefix+"."+name) }
	w, err := plain("conv1d.weight")
	if err != nil {
		return nil, err
	}
	sh := w.Shape()
	if len(sh) != 3 || sh[1] != 1 && sh[2] != 1 {
		return nil, fmt.Errorf("%s.conv1d.weight: shape %v", prefix, sh)
	}
	conv := sh[0]
	m.K = sh[1] * sh[2]
	m.ConvW = b.Reshape(w, conv, m.K, 1) // [C, 1, K] and [C, K, 1] lie the same
	if _, _, err := st.Info(prefix + ".conv1d.bias"); err == nil {
		if m.ConvB, err = plain("conv1d.bias"); err != nil {
			return nil, err
		}
	}
	aLog, err := plain("A_log")
	if err != nil {
		return nil, err
	}
	m.NegA = b.ScalarMul(b.Exp(b.Cast(aLog, engine.F32)), -1)
	if m.DtBias, err = plain("dt_bias"); err != nil {
		return nil, err
	}
	if m.D, err = plain("D"); err != nil {
		return nil, err
	}
	if m.NormW, err = plain("norm.weight"); err != nil {
		return nil, err
	}
	m.H = aLog.Shape()[0]
	inner := m.NormW.Shape()[0]
	if inner%m.H != 0 || (conv-inner)%(2*m.G) != 0 {
		return nil, fmt.Errorf("%s: %d inner channels, %d heads, %d convolution channels, %d groups do not divide", prefix, inner, m.H, conv, m.G)
	}
	m.P, m.N = inner/m.H, (conv-inner)/(2*m.G)
	m.setNormGroups(b, m.G) // mamba_ssm's: the self-check reads the other
	return m, nil
}

// JoinLayer is the layer whose sizes stack a Mamba-2 layer's caches: a
// tail of convDim channels, states [H, P, N].
func (m *Mamba2) joinLayer() *GatedDeltaNet {
	return &GatedDeltaNet{KHeads: m.G, KDim: m.N, VHeads: m.H, VDim: m.P, ConvK: m.K}
}

// Forward runs one conversation's S rows, x [1, S, hidden], on its cache
// (nil for a stateless pass).
func (m *Mamba2) Forward(b engine.Backend, x engine.Tensor, cache *LinearCache) engine.Tensor {
	if cache == nil {
		cache = &LinearCache{}
	}
	return m.forward(b, x, []*LinearCache{cache}, 1, x.Shape()[1], nil)
}

// ForwardBatch runs B conversations' next tokens, x [1, B, hidden], one
// row each, their tails and states stacked as the delta net's are.
func (m *Mamba2) ForwardBatch(b engine.Backend, x engine.Tensor, caches []*LinearCache, held *rowsOn) engine.Tensor {
	return m.forward(b, x, caches, len(caches), 1, held)
}

func (m *Mamba2) forward(b engine.Backend, x engine.Tensor, caches []*LinearCache, B, T int, held *rowsOn) engine.Tensor {
	if c := caches[0]; B == 1 && c.within > 0 {
		// A mark inside the rows (qwen.PassMarker): the rows before it, the
		// mark, then the rest.
		at := c.within - c.steps
		c.within = 0
		if at > 0 && at < T {
			y0 := m.forward(b, b.Slice(x, 1, 0, at), caches, 1, at, nil)
			c.Mark()
			y1 := m.forward(b, b.Slice(x, 1, at, T), caches, 1, T-at, nil)
			return b.Concat(y0, y1, 1)
		}
	}
	S, inner, conv := B*T, m.H*m.P, m.convDim()
	proj := m.InProj.Forward(b, x) // [1, S, inner + conv + H]
	z := b.Slice(proj, 2, 0, inner)
	xBC := b.Reshape(b.Slice(proj, 2, inner, inner+conv), B, T, conv)
	dt := b.Reshape(b.Cast(b.Add(b.Slice(proj, 2, inner+conv, inner+conv+m.H), m.DtBias), engine.F32), B, T, m.H)
	_, y := recurWindow(b, caches, xBC, m.K-1, held, 0, func() engine.Tensor {
		return engine.Zeros(b, 1, m.H, m.P, m.N)
	}, func(full, state engine.Tensor) (engine.Tensor, engine.Tensor) {
		c := b.Conv1dDepthwise(full, m.ConvW) // [B, T, conv]
		if m.ConvB != nil {
			c = b.Add(c, m.ConvB)
		}
		c = b.SiLU(c)
		xs := b.Reshape(b.Slice(c, 2, 0, inner), B, T, m.H, m.P)
		bs := b.Reshape(b.Slice(c, 2, inner, inner+m.G*m.N), B, T, m.G, m.N)
		cs := b.Reshape(b.Slice(c, 2, inner+m.G*m.N, conv), B, T, m.G, m.N)
		y, ns := m.scan(b, xs, dt, bs, cs, state)
		return b.Add(y, b.Mul(xs, b.Reshape(m.D, m.H, 1))), ns
	})
	g := b.Mul(b.Reshape(y, 1, S, inner), b.SiLU(z))
	if n := m.NormGroups; n > 1 {
		g = b.Reshape(b.RMSNorm(b.Reshape(g, 1, S, n, inner/n), m.ones, m.Eps), 1, S, inner)
		return m.OutProj.Forward(b, b.Mul(g, m.NormW))
	}
	return m.OutProj.Forward(b, b.RMSNorm(g, m.NormW, m.Eps))
}

// scan is the selective scan, engine.SSMScanner's contract: the backend's
// op, or the same one token at a time.
func (m *Mamba2) scan(b engine.Backend, x, dt, bs, cs, state engine.Tensor) (engine.Tensor, engine.Tensor) {
	if s, ok := b.(engine.SSMScanner); ok {
		if y, ns, ok := s.SSMScan(x, dt, m.NegA, bs, cs, state); ok {
			return y, ns
		}
	}
	return SSMSteps(b, x, dt, m.NegA, bs, cs, state)
}

// SSMSteps is engine.SSMScanner's scan one token at a time in the
// backend's own ops: what a backend without the op runs, and what the op
// is tested against.
func SSMSteps(b engine.Backend, x, dt, negA, bs, cs, state engine.Tensor) (engine.Tensor, engine.Tensor) {
	sh := x.Shape()
	B, T, H, P := sh[0], sh[1], sh[2], sh[3]
	G, N := bs.Shape()[2], bs.Shape()[3]
	R := H / G                     // heads a group
	d := b.Softplus(dt)            // [B, T, H]
	decay := b.Exp(b.Mul(d, negA)) // [B, T, H]
	s := b.Reshape(state, B*G, R, P, N)
	var ys engine.Tensor
	for t := 0; t < T; t++ {
		at := func(v engine.Tensor) engine.Tensor { return b.Slice(v, 1, t, t+1) }
		a := b.Reshape(at(decay), B*G, R, 1, 1)
		xd := b.Mul(b.Reshape(at(x), B*G, R, P, 1), b.Reshape(at(d), B*G, R, 1, 1))
		s = b.Add(b.Mul(s, a), b.Mul(xd, b.Reshape(at(bs), B*G, 1, 1, N)))
		y := b.ScalarMul(b.Mean(b.Mul(s, b.Reshape(at(cs), B*G, 1, 1, N)), 3), float32(N)) // [B*G, R, P]
		y = b.Reshape(y, B, 1, H, P)
		if ys == nil {
			ys = y
		} else {
			ys = b.Concat(ys, y, 1)
		}
	}
	return ys, b.Reshape(s, B, H, P, N)
}
