package qwen35

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// groupNorm is an RMS norm over each of the HC streams of x [1, S, HC*d],
// then the scale w [HC*d] (the checkpoint's 1+w, folded by the converter).
type groupNorm struct {
	W    engine.Tensor // [HC*d]
	ones engine.Tensor // [d]
	hc   int
	d    int
	eps  float32
}

func loadGroupNorm(b engine.Backend, st *safetensors.File, name string, hc, d int, eps float32) (*groupNorm, error) {
	w, err := qwen.LoadTensor(b, st, name)
	if err != nil {
		return nil, err
	}
	ones := make([]float32, d)
	for i := range ones {
		ones[i] = 1
	}
	return &groupNorm{W: w, ones: b.FromFloats(ones, d), hc: hc, d: d, eps: eps}, nil
}

func (n *groupNorm) Forward(b engine.Backend, x engine.Tensor) engine.Tensor {
	S := x.Shape()[1]
	if sm, ok := b.(engine.StreamMixer); ok && sm.NormWeightBroadcasts() {
		// The scale as the norm's weight, a stream's own: the norm and
		// one product (one kernel on ggml-cuda), not a product by ones
		// and a second by the scale. The same values: a product by 1.
		y := b.RMSNorm(b.Reshape(x, 1, S, n.hc, n.d), b.Reshape(n.W, n.hc, n.d), n.eps)
		return b.Reshape(y, 1, S, n.hc*n.d)
	}
	y := unitNorm(b, b.Reshape(x, 1, S, n.hc, n.d), n.ones, n.eps)
	return b.Mul(b.Reshape(y, 1, S, n.hc*n.d), n.W)
}

// plainNormOn (MEMDOORLLM_PLAIN_NORM=0 turns it off): a norm the model
// gives no weight is the backend's norm alone where it has one
// (engine.PlainNorm), not its norm by a weight of ones. The same values, a
// product by 1 fewer a row: DeepSeek V4.1 Flash's mixers norm the streams,
// 20,480 wide, twice a layer, 11.9 us each with the ones against
// llama.cpp's 6.6 without (finding 494).
var plainNormOn = envvar.Getenv("MEMDOORLLM_PLAIN_NORM") != "0"

// SetPlainNorm turns plainNormOn on or off, for tests, and returns what it
// was.
func SetPlainNorm(on bool) bool { old := plainNormOn; plainNormOn = on; return old }

// unitNorm is x normed by its RMS with no weight: ones is the weight of
// ones, in x's type, for a backend with no such norm.
func unitNorm(b engine.Backend, x, ones engine.Tensor, eps float32) engine.Tensor {
	if pn, ok := b.(engine.PlainNorm); ok && plainNormOn {
		return pn.RMSNormPlain(x, eps)
	}
	if rr, ok := b.(engine.RawReader); ok {
		ones = b.Cast(ones, rr.DTypeOf(x))
	}
	return b.RMSNorm(x, ones, eps)
}

// tile is x [1, S, d] repeated n times along its last axis: [1, S, n*d].
func tile(b engine.Backend, x engine.Tensor, n int) engine.Tensor {
	out := x
	for i := 1; i < n; i++ {
		out = b.Concat(out, x, 2)
	}
	return out
}

// GatedResidual is a hyper-connection: it reads the streams h [1, S, HC*d]
// as one mix x [1, S, d] for a sublayer, with the weight each stream takes
// the sublayer's output back by (inject [1, S, HC]). The model's last one
// only mixes.
type GatedResidual struct {
	Norm *groupNorm
	// Down is input_mix_weight_down, with the checkpoint's block inject as
	// its last HC rows (the converter merged them): one matmul for both.
	Down, Up *qwen.QuantLinear
	HC, D    int
	LowRank  int
	Combine  bool
}

// loadGatedResidual loads a hyper-connection (blocks.HyperConnection) of
// d's streams; combine: a layer's, its inject weights in the down
// projection.
func loadGatedResidual(b engine.Backend, st *safetensors.File, prefix string, d blocks.Model, cfg qwen.Config, combine bool) (*GatedResidual, error) {
	g := &GatedResidual{HC: d.HC, D: cfg.Hidden, LowRank: d.HCLowRank, Combine: combine}
	var err error
	if g.Norm, err = loadGroupNorm(b, st, prefix+".hc_norm.weight", g.HC, g.D, cfg.RMSEps); err != nil {
		return nil, err
	}
	load := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, false)
	}
	if g.Down, err = load("input_mix_weight_down"); err != nil {
		return nil, err
	}
	if g.Up, err = load("input_mix_weight_up"); err != nil {
		return nil, err
	}
	return g, nil
}

// Forward is the mix [1, S, d] and, with Combine, the down projection
// scaled [1, S, LowRank+HC], whose last HC values a row are the weights
// injectInto takes a sublayer's output back by, before their sigmoid.
func (g *GatedResidual) Forward(b engine.Backend, h engine.Tensor) (mixed, scaled engine.Tensor) {
	S := h.Shape()[1]
	normed := g.Norm.Forward(b, h)
	// One scale for the low-rank rows and the weights, before they part.
	scaled = b.ScalarMul(g.Down.Forward(b, normed), 1/float32(g.HC))
	low := scaled
	if g.Combine {
		low = b.Slice(scaled, 2, 0, g.LowRank)
	}
	u := g.Up.Forward(b, b.SiLU(low))
	if sm, ok := b.(engine.StreamMixer); ok {
		mixed = sm.StreamMix(normed, u, g.HC)
	}
	if mixed == nil {
		prod := b.Reshape(b.Mul(b.Sigmoid(u), normed), 1, S, g.HC, g.D)
		mixed = b.Mean(prod, 2)
	}
	if !g.Combine {
		return mixed, nil
	}
	return mixed, scaled
}

// injectInto adds a sublayer's output x [1, S, d] to every stream of
// h [1, S, HC*d], each by its weight: twice the sigmoid of its value in
// scaled (Forward's).
func (g *GatedResidual) injectInto(b engine.Backend, h, x, scaled engine.Tensor) engine.Tensor {
	S := h.Shape()[1]
	if sm, ok := b.(engine.StreamMixer); ok {
		if out := sm.StreamCombine(h, x, scaled, g.LowRank, g.HC); out != nil {
			return out
		}
	}
	gate := b.Sigmoid(b.Slice(scaled, 2, g.LowRank, g.LowRank+g.HC))
	inject := b.Reshape(b.ScalarMul(gate, 2), 1, S, g.HC, 1)
	// x repeats over the streams and inject over the width by the
	// product's own broadcast: no copies of x laid side by side first (a
	// decode step's 3 concats a sublayer were 6% of its kernel time).
	xs := b.Mul(b.Reshape(x, 1, S, 1, g.D), inject)
	return b.Add(h, b.Reshape(xs, 1, S, g.HC*g.D))
}

func sqrt32(v float64) float32 { return float32(math.Sqrt(v)) }
