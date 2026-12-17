package qwen35

import (
	"fmt"
	"math"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// MLA is a latent attention's projections (blocks.MLAttention): q, k and v
// for the heads as attention reads them, each head Nope+Rope wide, its
// rotated part first (RoPE turns a head's first RopeDims); the value padded
// with zeros to that width, the output cut back.
type MLA struct {
	QA, QB, Q *qwen.QuantLinear // QA, its norm and QB, or Q
	QANorm    *qwen.RMSNorm
	KVA       *qwen.QuantLinear // the latent and the shared rotated key
	KVANorm   *qwen.RMSNorm
	KNope, V  *qwen.QuantLinear // from the latent: [H·Nope], [H·V]
	Dims      blocks.MLADims
	ones      engine.Tensor // [1, 1, H, 1]: the shared key a head
}

// loadMLA loads a latent attention under prefix into an Attention whose
// heads are Nope+Rope wide, every head its own key head.
func loadMLA(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, d blocks.MLADims) (*Attention, error) {
	H := cfg.NHeads
	w := d.Nope + d.Rope
	a := &Attention{
		NHeads: H, NKVHeads: H, HeadDim: w,
		RopeDims: d.Rope, RopeBase: cfg.RopeBase,
		Scale:           float32(1 / math.Sqrt(float64(w))),
		RopeTraditional: cfg.RopeTraditional,
	}
	if freqs := qwen.ScaledRopeFreqs(cfg, a.RopeDims); freqs != nil {
		a.RopeFreqs = b.FromFloats(freqs, len(freqs))
	}
	has := func(n string) bool { _, _, err := st.Info(n); return err == nil }
	lin := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, false)
	}
	m := &MLA{Dims: d}
	var err error
	if d.QRank > 0 {
		if m.QA, err = lin("q_a_proj"); err != nil {
			return nil, err
		}
		if m.QANorm, err = qwen.LoadRMSNorm(b, st, prefix+".q_a_layernorm", cfg.RMSEps); err != nil {
			return nil, err
		}
		if m.QB, err = lin("q_b_proj"); err != nil {
			return nil, err
		}
	} else if m.Q, err = lin("q_proj"); err != nil {
		return nil, err
	}
	if m.KVA, err = lin("kv_a_proj_with_mqa"); err != nil {
		return nil, err
	}
	if m.KVANorm, err = qwen.LoadRMSNorm(b, st, prefix+".kv_a_layernorm", cfg.RMSEps); err != nil {
		return nil, err
	}
	if has(prefix + ".kv_b_proj.weight") {
		// Head h's rows: Nope of its key, then V of its value.
		var kr, vr []int
		for h := 0; h < H; h++ {
			for i := 0; i < d.Nope; i++ {
				kr = append(kr, h*(d.Nope+d.V)+i)
			}
			for i := 0; i < d.V; i++ {
				vr = append(vr, h*(d.Nope+d.V)+d.Nope+i)
			}
		}
		if m.KNope, err = linearRows(b, st, prefix+".kv_b_proj", cfg, kr); err != nil {
			return nil, err
		}
		if m.V, err = linearRows(b, st, prefix+".kv_b_proj", cfg, vr); err != nil {
			return nil, err
		}
	} else {
		if m.KNope, err = embedQ(b, st, prefix+".embed_q", cfg, H, d); err != nil {
			return nil, err
		}
		if m.V, err = linearAs(b, st, prefix+".unembed_out", cfg, H*d.V); err != nil {
			return nil, err
		}
	}
	if a.OProj, err = lin("o_proj"); err != nil {
		return nil, err
	}
	ones := make([]float32, H)
	for i := range ones {
		ones[i] = 1
	}
	m.ones = b.FromFloats(ones, 1, 1, H, 1)
	a.MLA = m
	return a, nil
}

// project is the latent attention's q, k and v for L rows, each
// [1, L, H, Nope+Rope].
func (m *MLA) project(b engine.Backend, x engine.Tensor, L, H int) (q, k, v engine.Tensor) {
	d := m.Dims
	var qo engine.Tensor
	if m.Q != nil {
		qo = m.Q.Forward(b, x)
	} else {
		qo = m.QB.Forward(b, m.QANorm.Forward(b, m.QA.Forward(b, x)))
	}
	q4 := b.Reshape(qo, 1, L, H, d.Nope+d.Rope)
	q = b.Concat(b.Slice(q4, 3, d.Nope, d.Nope+d.Rope), b.Slice(q4, 3, 0, d.Nope), 3)
	kv := m.KVA.Forward(b, x) // [1, L, KVRank+Rope]
	latent := m.KVANorm.Forward(b, b.Slice(kv, 2, 0, d.KVRank))
	pe := b.Mul(b.Reshape(b.Slice(kv, 2, d.KVRank, d.KVRank+d.Rope), 1, L, 1, d.Rope), m.ones) // [1, L, H, Rope]
	k = b.Concat(pe, b.Reshape(m.KNope.Forward(b, latent), 1, L, H, d.Nope), 3)
	v = b.Reshape(m.V.Forward(b, latent), 1, L, H, d.V)
	if pad := d.Nope + d.Rope - d.V; pad > 0 {
		v = b.Concat(v, b.ScalarMul(b.Slice(k, 3, 0, pad), 0), 3)
	}
	return q, k, v
}

// out cuts the attention's rows [1, L, H·(Nope+Rope)] to the values'
// width, [1, L, H·V].
func (m *MLA) out(b engine.Backend, o engine.Tensor, L, H int) engine.Tensor {
	d := m.Dims
	if d.V == d.Nope+d.Rope {
		return o
	}
	return b.Reshape(b.Slice(b.Reshape(o, 1, L, H, d.Nope+d.Rope), 3, 0, d.V), 1, L, H*d.V)
}

// linearRows is the rows of the projection under prefix as one projection.
func linearRows(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, rows []int) (*qwen.QuantLinear, error) {
	w, err := qwen.LoadTensorRows(b, st, prefix+".weight", rows)
	if err != nil {
		return nil, err
	}
	if _, _, err := st.Info(prefix + ".scales"); err != nil {
		return &qwen.QuantLinear{Weight: w}, nil
	}
	gs, bits := cfg.QuantFor(prefix)
	l := &qwen.QuantLinear{Weight: w, GroupSize: gs, Bits: bits}
	if l.Scales, err = qwen.LoadTensorRows(b, st, prefix+".scales", rows); err != nil {
		return nil, err
	}
	if l.Biases, err = qwen.LoadTensorRows(b, st, prefix+".biases", rows); err != nil {
		return nil, err
	}
	return l, nil
}

// linearAs is a stack of heads' projections [H, out, in] (MLX's
// MultiLinear, x @ W[h]ᵀ) as one projection of out rows, all the heads'.
func linearAs(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, out int) (*qwen.QuantLinear, error) {
	flat := func(name string) (engine.Tensor, error) {
		_, sh, err := st.Info(name)
		if err != nil {
			return nil, err
		}
		return qwen.LoadTensorAs(b, st, name, out, sh[len(sh)-1])
	}
	w, err := flat(prefix + ".weight")
	if err != nil {
		return nil, err
	}
	if _, _, err := st.Info(prefix + ".scales"); err != nil {
		return &qwen.QuantLinear{Weight: w}, nil
	}
	gs, bits := cfg.QuantFor(prefix)
	l := &qwen.QuantLinear{Weight: w, GroupSize: gs, Bits: bits}
	if l.Scales, err = flat(prefix + ".scales"); err != nil {
		return nil, err
	}
	if l.Biases, err = flat(prefix + ".biases"); err != nil {
		return nil, err
	}
	return l, nil
}

// embedQ is MLX's embed_q, [H, KVRank, Nope] (a head's key from the latent
// is latent @ W[h], the product across the quantized axis), as one dense
// projection of the latent to the H heads' Nope: [H·Nope, KVRank] in f16.
func embedQ(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, H int, d blocks.MLADims) (*qwen.QuantLinear, error) {
	w, err := qwen.LoadTensor(b, st, prefix+".weight")
	if err != nil {
		return nil, err
	}
	if _, _, err := st.Info(prefix + ".scales"); err == nil {
		s, err := qwen.LoadTensor(b, st, prefix+".scales")
		if err != nil {
			return nil, err
		}
		bi, err := qwen.LoadTensor(b, st, prefix+".biases")
		if err != nil {
			return nil, err
		}
		gs, bits := cfg.QuantFor(prefix)
		w = b.Dequantize(w, s, bi, gs, bits)
	}
	v := b.Floats(w)
	if len(v) != H*d.KVRank*d.Nope {
		return nil, fmt.Errorf("%s: %d numbers, [%d, %d, %d] wanted", prefix, len(v), H, d.KVRank, d.Nope)
	}
	// Row h·Nope+n is head h's key part n over the latent.
	t := make([]float32, len(v))
	for h := 0; h < H; h++ {
		for r := 0; r < d.KVRank; r++ {
			for n := 0; n < d.Nope; n++ {
				t[(h*d.Nope+n)*d.KVRank+r] = v[(h*d.KVRank+r)*d.Nope+n]
			}
		}
	}
	return &qwen.QuantLinear{Weight: b.FromRaw(engine.F16, qwen.F16(t), H*d.Nope, d.KVRank)}, nil
}
