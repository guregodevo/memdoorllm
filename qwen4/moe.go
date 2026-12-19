package qwen4

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// MoE is a layer's feed-forward: the routed experts (the softmax of the
// top-k router logits, as Qwen3's with its renormalized top-k) plus a
// shared expert every token takes, by a sigmoid gate.
type MoE struct {
	Routed     *qwen.MoEBlock
	Shared     *qwen.MLP
	SharedGate *qwen.QuantLinear
}

func loadMoE(b engine.Backend, st *safetensors.File, layer int, cfg Config, store *qwen.ExpertStore) (*MoE, error) {
	prefix := fmt.Sprintf("model.layers.%d.mlp", layer)
	// The conversions leave the router out of the quantization.
	router, err := qwen.LoadTensor(b, st, prefix+".gate.weight")
	if err != nil {
		return nil, fmt.Errorf("the router of layer %d: %w", layer, err)
	}
	m := &MoE{Routed: &qwen.MoEBlock{
		RouterW: router, Store: store, Layer: layer,
		TopK: cfg.Base.TopK, NumExperts: cfg.Base.NumExperts, NormTopk: true,
	}}
	gs, bits := cfg.Base.QuantFor(prefix + ".shared_expert.gate_proj")
	if m.Shared, err = qwen.LoadMLP(b, st, prefix+".shared_expert", gs, bits); err != nil {
		return nil, err
	}
	gs, bits = cfg.Base.QuantFor(prefix + ".shared_expert_gate")
	// The gate is one row, loaded twice over. ggml-cuda's quantized matmul
	// of 2 to 8 columns computes its rows two a block and reads the second
	// whether the weight has it (mmvq.cu, rows_per_cuda_block: only the
	// write is guarded): the row past a one-row weight is past its buffer,
	// an illegal access where the buffer ends a mapping. On Qwen4-35B-A3B
	// a prompt chunk of 2 to 8 tokens, or a step of as many replies,
	// stopped the server at layer 17's gate. With the row there twice the
	// kernels are the ones every other weight takes, and the first row's
	// value the one row's.
	if m.SharedGate, _, err = qwen.LoadQuantLinearRows(b, st, []string{prefix + ".shared_expert_gate", prefix + ".shared_expert_gate"}, gs, bits); err != nil {
		return nil, err
	}
	return m, nil
}

// sharedGate is the shared expert's gate logit [.., 1]: the first of the
// gate's two rows.
func (m *MoE) sharedGate(b engine.Backend, x engine.Tensor) engine.Tensor {
	return b.Slice(m.SharedGate.Forward(b, x), len(x.Shape())-1, 0, 1)
}

func (m *MoE) Forward(b engine.Backend, x engine.Tensor) engine.Tensor {
	// The router's choice on the device when the experts are there: the
	// layer reads nothing back (qwen.MoEBlock.ForwardOnDevice).
	out := m.Routed.ForwardOnDevice(b, x)
	if out == nil {
		out = m.Routed.Forward(b, x)
	}
	if rr, ok := b.(engine.RawReader); ok {
		out = b.Cast(out, rr.DTypeOf(x))
	}
	return b.Add(out, b.Mul(b.Sigmoid(m.sharedGate(b, x)), m.Shared.Forward(b, x)))
}
