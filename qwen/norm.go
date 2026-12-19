package qwen

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// RMSNorm is a Qwen2 RMS normalization layer (a learned per-channel weight
// applied after normalizing by RMS, with epsilon for stability).
type RMSNorm struct {
	Weight engine.Tensor
	Eps    float32
	// Layer: a LayerNorm (the mean taken out, then Weight and Bias), not
	// an RMS norm (LoadLayerNorm).
	Layer bool
	Bias  engine.Tensor
}

// LoadLayerNorm loads a LayerNorm's weight and its bias at name, zeros
// when the checkpoint has no bias.
func LoadLayerNorm(b engine.Backend, st *safetensors.File, name string, eps float32) (*RMSNorm, error) {
	w, err := loadTensor(b, st, name+".weight")
	if err != nil {
		return nil, err
	}
	n := &RMSNorm{Weight: w, Eps: eps, Layer: true}
	if _, _, err := st.Info(name + ".bias"); err == nil {
		if n.Bias, err = loadTensor(b, st, name+".bias"); err != nil {
			return nil, err
		}
	} else {
		n.Bias = b.FromFloats(make([]float32, w.Shape()[0]), w.Shape()[0])
	}
	return n, nil
}

// LoadRMSNorm loads the norm weight at name (e.g. "model.layers.0.input_layernorm").
func LoadRMSNorm(b engine.Backend, st *safetensors.File, name string, eps float32) (*RMSNorm, error) {
	w, err := loadTensor(b, st, name+".weight")
	if err != nil {
		return nil, err
	}
	return &RMSNorm{Weight: w, Eps: eps}, nil
}

// Forward normalizes x and scales by the learned weight.
func (n *RMSNorm) Forward(b engine.Backend, x engine.Tensor) engine.Tensor {
	if n == nil { // a layer without this norm (a post-norm layer's input)
		return x
	}
	if n.Layer {
		return b.LayerNorm(x, n.Weight, n.Bias, n.Eps)
	}
	return b.RMSNorm(x, n.Weight, n.Eps)
}
