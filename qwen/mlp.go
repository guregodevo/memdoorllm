package qwen

import (
	"fmt"
	"math"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// MLP is the Qwen2 SwiGLU feed-forward: down(silu(gate(x)) * up(x)). All three
// projections are quantized and biasless.
type MLP struct {
	Gate, Up, Down *QuantLinear
	// GateUp is Gate and Up as one layer (FuseProjections), Gate and Up nil.
	GateUp *QuantLinear
	ff     int
	// Gelu: GELU (its tanh approximation) on the gate, not SiLU.
	Gelu bool
	// Relu2: relu(x)² (engine.ReluSquarer), not SiLU.
	Relu2 bool
	// XIELU: xIELU's raw parameters (alpha_n, alpha_p, beta, eps), nil for
	// another activation (engine.XIELUer).
	XIELU *[4]float32
	// SparseStd: the gate keeps, of each row, its part above the row's mean
	// plus SparseStd of its deviations, before the activation (Gemma 3n's
	// gaussian top-k: SparseStd the normal's quantile of the share
	// dropped); 0 for all of it.
	SparseStd float32
}

// Sparse is max(0, g − mean − SparseStd·std) of each row of the gate g, the
// deviation the population's, from the backend's own operations
// (engine.LoopOps' Sqrt and Minimum).
func (m *MLP) Sparse(b engine.Backend, g engine.Tensor) engine.Tensor {
	if m.SparseStd == 0 {
		return g
	}
	lo, ok := b.(engine.LoopOps)
	if !ok {
		panic("qwen: a sparse MLP gate on a backend without engine.LoopOps")
	}
	d := b.Add(g, b.ScalarMul(b.ExpandDims(b.Mean(g, -1), -1), -1))
	std := lo.Sqrt(b.ExpandDims(b.Mean(b.Mul(d, d), -1), -1))
	c := b.Add(d, b.ScalarMul(std, -m.SparseStd))
	return b.Add(c, b.ScalarMul(lo.Minimum(c, b.FromFloats([]float32{0}, 1)), -1))
}

// LoadPlainMLP loads an MLP with no gate, up and down projections under
// prefix: down(act(up(x))) (Nemotron-H's). Gate and GateUp stay nil.
func LoadPlainMLP(b engine.Backend, st *safetensors.File, prefix string, cfg Config) (*MLP, error) {
	gs, bits := cfg.QuantFor(prefix + ".up_proj")
	u, err := LoadQuantLinear(b, st, prefix+".up_proj", gs, bits, false)
	if err != nil {
		return nil, err
	}
	gs, bits = cfg.QuantFor(prefix + ".down_proj")
	d, err := LoadQuantLinear(b, st, prefix+".down_proj", gs, bits, false)
	if err != nil {
		return nil, err
	}
	return &MLP{Up: u, Down: d}, nil
}

// Act is the MLP's activation on the gate, or on up with no gate.
func (m *MLP) Act(b engine.Backend) func(engine.Tensor) engine.Tensor {
	switch {
	case m.XIELU != nil:
		p := *m.XIELU
		if xb, ok := b.(engine.XIELUer); ok {
			return func(x engine.Tensor) engine.Tensor { return xb.XIELU(x, p[0], p[1], p[2], p[3]) }
		}
		return func(x engine.Tensor) engine.Tensor { return xielu(b, x, p) }
	case m.Relu2:
		if r, ok := b.(engine.ReluSquarer); ok {
			return r.ReluSquared
		}
		panic("qwen: relu² on a backend without engine.ReluSquarer")
	case m.Gelu:
		return b.Gelu
	}
	return b.SiLU
}

// LoadMLP loads the gate/up/down projections under prefix (e.g. "model.layers.0.mlp").
func LoadMLP(b engine.Backend, st *safetensors.File, prefix string, groupSize, bits int) (*MLP, error) {
	if FuseProjections {
		gu, rows, err := LoadQuantLinearRows(b, st, []string{prefix + ".gate_proj", prefix + ".up_proj"}, groupSize, bits)
		if err == nil && rows[0] == rows[1] {
			d, err := LoadQuantLinear(b, st, prefix+".down_proj", groupSize, bits, false)
			if err != nil {
				return nil, err
			}
			return &MLP{GateUp: gu, Down: d, ff: rows[0]}, nil
		}
	}
	g, err := LoadQuantLinear(b, st, prefix+".gate_proj", groupSize, bits, false)
	if err != nil {
		return nil, err
	}
	u, err := LoadQuantLinear(b, st, prefix+".up_proj", groupSize, bits, false)
	if err != nil {
		return nil, err
	}
	d, err := LoadQuantLinear(b, st, prefix+".down_proj", groupSize, bits, false)
	if err != nil {
		return nil, err
	}
	return &MLP{Gate: g, Up: u, Down: d}, nil
}

// LoadMLPFor is LoadMLP with each projection at its own quantization
// (cfg.QuantFor): a checkpoint may quantize them apart (LFM3's OptiQ keeps
// some layers' at 8 bits). Gate and up are one layer (FuseProjections)
// only at one quantization.
func LoadMLPFor(b engine.Backend, st *safetensors.File, prefix string, cfg Config) (*MLP, error) {
	ggs, gbits := cfg.QuantFor(prefix + ".gate_proj")
	ugs, ubits := cfg.QuantFor(prefix + ".up_proj")
	dgs, dbits := cfg.QuantFor(prefix + ".down_proj")
	if ggs == ugs && gbits == ubits && ggs == dgs && gbits == dbits {
		return LoadMLP(b, st, prefix, ggs, gbits)
	}
	d, err := LoadQuantLinear(b, st, prefix+".down_proj", dgs, dbits, false)
	if err != nil {
		return nil, err
	}
	if FuseProjections && ggs == ugs && gbits == ubits {
		if gu, rows, err := LoadQuantLinearRows(b, st, []string{prefix + ".gate_proj", prefix + ".up_proj"}, ggs, gbits); err == nil && rows[0] == rows[1] {
			return &MLP{GateUp: gu, Down: d, ff: rows[0]}, nil
		}
	}
	g, err := LoadQuantLinear(b, st, prefix+".gate_proj", ggs, gbits, false)
	if err != nil {
		return nil, err
	}
	u, err := LoadQuantLinear(b, st, prefix+".up_proj", ugs, ubits, false)
	if err != nil {
		return nil, err
	}
	return &MLP{Gate: g, Up: u, Down: d}, nil
}

// LoadFusedMLPFor is LoadFusedMLP with each projection at its own
// quantization (cfg.QuantFor).
func LoadFusedMLPFor(b engine.Backend, st *safetensors.File, prefix string, cfg Config) (*MLP, error) {
	gs, bits := cfg.QuantFor(prefix + ".gate_up_proj")
	if dgs, dbits := cfg.QuantFor(prefix + ".down_proj"); dgs != gs || dbits != bits {
		gu, err := LoadQuantLinear(b, st, prefix+".gate_up_proj", gs, bits, false)
		if err != nil {
			return nil, err
		}
		d, err := LoadQuantLinear(b, st, prefix+".down_proj", dgs, dbits, false)
		if err != nil {
			return nil, err
		}
		rows := gu.Weight.Shape()[0]
		if rows%2 != 0 {
			return nil, fmt.Errorf("%s.gate_up_proj: %d rows, not a gate and an up of one width", prefix, rows)
		}
		return &MLP{GateUp: gu, Down: d, ff: rows / 2}, nil
	}
	return LoadFusedMLP(b, st, prefix, gs, bits)
}

// LoadFusedMLP loads a feed-forward block whose gate and up are one
// projection in the checkpoint, gate_up_proj (Phi-3's), the gate's rows
// first: GateUp, as FuseProjections makes it.
func LoadFusedMLP(b engine.Backend, st *safetensors.File, prefix string, groupSize, bits int) (*MLP, error) {
	gu, err := LoadQuantLinear(b, st, prefix+".gate_up_proj", groupSize, bits, false)
	if err != nil {
		return nil, err
	}
	d, err := LoadQuantLinear(b, st, prefix+".down_proj", groupSize, bits, false)
	if err != nil {
		return nil, err
	}
	rows := gu.Weight.Shape()[0]
	if rows%2 != 0 {
		return nil, fmt.Errorf("%s.gate_up_proj: %d rows, not a gate and an up of one width", prefix, rows)
	}
	return &MLP{GateUp: gu, Down: d, ff: rows / 2}, nil
}

// Forward computes the gated feed-forward: SwiGLU, or GeGLU when Gelu.
func (m *MLP) Forward(b engine.Backend, x engine.Tensor) engine.Tensor {
	act := m.Act(b)
	if m.Gate == nil && m.GateUp == nil { // no gate
		return m.Down.Forward(b, act(m.Up.Forward(b, x)))
	}
	if m.GateUp != nil {
		if sg, ok := b.(engine.GatedSwiGLU); ok && !m.Gelu && !m.Relu2 && m.SparseStd == 0 {
			return m.Down.Forward(b, sg.SwiGLU(m.GateUp.Forward(b, x)))
		}
		gu := SplitLast(b, m.GateUp.Forward(b, x), []int{m.ff, m.ff})
		return m.Down.Forward(b, b.Mul(act(m.Sparse(b, gu[0])), gu[1]))
	}
	gate := act(m.Sparse(b, m.Gate.Forward(b, x)))
	up := m.Up.Forward(b, x)
	return m.Down.Forward(b, b.Mul(gate, up))
}

// xielu is xIELU from a backend's own operations: x > 0 reads the negative
// branch at min(x, 0) = 0, which adds an·expm1(eps) (eps −1e-6: −8e-7 at
// an 0.8) to the positive branch's exact value.
func xielu(b engine.Backend, x engine.Tensor, p [4]float32) engine.Tensor {
	softplus := func(v float32) float32 { return float32(math.Log1p(math.Exp(float64(v)))) }
	ap, an, beta, eps := softplus(p[1]), p[2]+softplus(p[0]), p[2], p[3]
	lo, ok := b.(engine.LoopOps)
	if !ok {
		panic("qwen: xIELU on a backend with neither engine.XIELUer nor engine.LoopOps")
	}
	zero, e := b.FromFloats([]float32{0}, 1), b.FromFloats([]float32{eps}, 1)
	neg := lo.Minimum(x, zero)
	pos := b.Add(x, b.ScalarMul(neg, -1))
	out := b.Add(b.ScalarMul(x, beta), b.ScalarMul(b.Mul(pos, pos), ap))
	tail := b.Add(b.ScalarAdd(b.Exp(lo.Minimum(neg, e)), -1), b.ScalarMul(neg, -1))
	return b.Add(out, b.ScalarMul(tail, an))
}
