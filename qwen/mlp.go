package qwen

import (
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

// Forward computes the SwiGLU feed-forward.
func (m *MLP) Forward(b engine.Backend, x engine.Tensor) engine.Tensor {
	if m.GateUp != nil {
		if sg, ok := b.(engine.GatedSwiGLU); ok {
			return m.Down.Forward(b, sg.SwiGLU(m.GateUp.Forward(b, x)))
		}
		gu := SplitLast(b, m.GateUp.Forward(b, x), []int{m.ff, m.ff})
		return m.Down.Forward(b, b.Mul(b.SiLU(gu[0]), gu[1]))
	}
	gate := b.SiLU(m.Gate.Forward(b, x))
	up := m.Up.Forward(b, x)
	return m.Down.Forward(b, b.Mul(gate, up))
}
