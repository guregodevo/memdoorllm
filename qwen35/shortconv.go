package qwen35

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// ShortConv is a gated short convolution (blocks.ShortConv, LFM2's
// mixer): in_proj gives B, C and x, each of C channels; the layer's output
// is out_proj(C * conv(B * x)), the convolution depthwise and causal over K
// rows. A conversation's LinearCache keeps the last K-1 rows of B * x as
// its tail (TailWindow), its state a placeholder.
type ShortConv struct {
	InProj, OutProj *qwen.QuantLinear
	ConvW           engine.Tensor // [C, K, 1]
	ConvB           engine.Tensor // [C], nil for none
	C, K            int
}

// LoadShortConv loads the layer under prefix (".../conv").
func LoadShortConv(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config) (*ShortConv, error) {
	load := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, false)
	}
	s := &ShortConv{}
	var err error
	if s.InProj, err = load("in_proj"); err != nil {
		return nil, err
	}
	if s.OutProj, err = load("out_proj"); err != nil {
		return nil, err
	}
	w, err := qwen.LoadTensor(b, st, prefix+".conv.weight")
	if err != nil {
		return nil, err
	}
	sh := w.Shape()
	if len(sh) != 3 || sh[1] != 1 && sh[2] != 1 {
		return nil, fmt.Errorf("%s.conv.weight: shape %v", prefix, sh)
	}
	// [C, 1, K] and [C, K, 1] lie the same in memory.
	s.C, s.K = sh[0], sh[1]*sh[2]
	s.ConvW = b.Reshape(w, s.C, s.K, 1)
	if _, _, err := st.Info(prefix + ".conv.bias"); err == nil {
		if s.ConvB, err = qwen.LoadTensor(b, st, prefix+".conv.bias"); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// Forward runs one conversation's S rows, x [1, S, hidden], on its cache
// (nil for a stateless pass).
func (s *ShortConv) Forward(b engine.Backend, x engine.Tensor, cache *LinearCache) engine.Tensor {
	if cache == nil {
		cache = &LinearCache{}
	}
	return s.forward(b, x, []*LinearCache{cache}, 1, x.Shape()[1], nil)
}

// ForwardBatch runs B conversations' next tokens, x [1, B, hidden], one
// row each, their tails stacked as the delta net's are.
func (s *ShortConv) ForwardBatch(b engine.Backend, x engine.Tensor, caches []*LinearCache, held *rowsOn) engine.Tensor {
	return s.forward(b, x, caches, len(caches), 1, held)
}

// forward is B conversations of T rows each, x [1, B*T, hidden].
func (s *ShortConv) forward(b engine.Backend, x engine.Tensor, caches []*LinearCache, B, T int, held *rowsOn) engine.Tensor {
	S := B * T
	bcx := s.InProj.Forward(b, x) // [1, S, 3C]
	gateB := b.Slice(bcx, 2, 0, s.C)
	gateC := b.Slice(bcx, 2, s.C, 2*s.C)
	xs := b.Slice(bcx, 2, 2*s.C, 3*s.C)
	bx := b.Reshape(b.Mul(gateB, xs), B, T, s.C)
	full := TailWindow(b, caches, bx, s.K-1, held) // [B, K-1+T, C]
	conv := b.Conv1dDepthwise(full, s.ConvW)       // [B, T, C]
	if s.ConvB != nil {
		conv = b.Add(conv, s.ConvB)
	}
	return s.OutProj.Forward(b, b.Mul(gateC, b.Reshape(conv, 1, S, s.C)))
}
