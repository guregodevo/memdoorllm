package qwen

import (
	"math"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// QuantLinear is an affine-quantized linear layer (QuantizedLinear): a packed
// 4-bit weight with per-group scales/biases, plus an optional additive bias.
// Note the two distinct "bias" tensors: `Biases` are the quantization zero
// points; `Bias` is the layer's additive bias.
//
// A weight the checkpoint keeps unquantized (no scales: GLM-4.7-Flash's
// routers) is dense: Weight [out, in] as the checkpoint keeps it, Scales
// nil (engine.DenseLinear).
type QuantLinear struct {
	Weight, Scales, Biases engine.Tensor
	Bias                   engine.Tensor // nil when the layer has no bias
	GroupSize, Bits        int
	// of is the product this layer is output columns [at, at+width) of
	// (JoinInputs): Weight is then nil.
	of        *joinedLinear
	at, width int
}

// LoadQuantLinear loads the quantized weight triplet under prefix, and the
// additive bias when withBias is set.
func LoadQuantLinear(b engine.Backend, st *safetensors.File, prefix string, groupSize, bits int, withBias bool) (*QuantLinear, error) {
	w, err := loadTensor(b, st, prefix+".weight")
	if err != nil {
		return nil, err
	}
	if _, _, err := st.Info(prefix + ".scales"); err != nil {
		if _, _, e := st.Info(prefix + ".weight"); e == nil && len(w.Shape()) == 2 {
			l := &QuantLinear{Weight: w}
			if withBias {
				if l.Bias, err = loadTensor(b, st, prefix+".bias"); err != nil {
					return nil, err
				}
			}
			return l, nil
		}
	}
	s, err := loadTensor(b, st, prefix+".scales")
	if err != nil {
		return nil, err
	}
	qb, err := loadTensor(b, st, prefix+".biases")
	if err != nil {
		return nil, err
	}
	l := &QuantLinear{Weight: w, Scales: s, Biases: qb, GroupSize: groupSize, Bits: bits}
	if withBias {
		if l.Bias, err = loadTensor(b, st, prefix+".bias"); err != nil {
			return nil, err
		}
	}
	return l, nil
}

// Forward computes x @ Wᵀ (+ bias) via quantized matmul.
func (l *QuantLinear) Forward(b engine.Backend, x engine.Tensor) engine.Tensor {
	if l.of != nil {
		return l.of.part(b, x, l.at, l.width)
	}
	var y engine.Tensor
	if l.Scales == nil {
		if d, ok := b.(engine.DenseLinear); ok {
			y = d.LinearW(x, l.Weight)
		} else {
			y = b.MatMul(x, b.Transpose(l.Weight, 1, 0))
		}
		if rr, ok := b.(engine.RawReader); ok {
			y = b.Cast(y, rr.DTypeOf(x))
		}
	} else {
		y = b.QuantMatmul(x, l.Weight, l.Scales, l.Biases, true, l.GroupSize, l.Bits)
	}
	if l.Bias != nil {
		y = b.Add(y, l.Bias)
	}
	return y
}

// F16 is v as IEEE half floats, little-endian, rounded to nearest: a
// dense weight made at load (a latent attention's embed_q) at half the
// bytes of f32.
func F16(v []float32) []byte {
	out := make([]byte, 2*len(v))
	for i, f := range v {
		bits := math.Float32bits(f)
		sign := uint16(bits>>16) & 0x8000
		exp := int(bits>>23&0xFF) - 127 + 15
		mant := bits & 0x7FFFFF
		var h uint16
		switch {
		case exp <= 0:
			if exp >= -10 {
				mant |= 0x800000
				shift := uint(14 - exp)
				h = uint16(mant >> shift)
				if mant>>(shift-1)&1 == 1 {
					h++
				}
			}
			h |= sign
		case exp >= 31:
			h = sign | 0x7C00
		default:
			h = sign | uint16(exp<<10) | uint16(mant>>13)
			if mant&0x1000 != 0 {
				h++
			}
		}
		out[2*i], out[2*i+1] = byte(h), byte(h>>8)
	}
	return out
}
