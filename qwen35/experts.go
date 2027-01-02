package qwen35

import (
	"fmt"
	"math"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// Experts is routed experts (blocks.RoutedExperts): the router scores
// every expert for a token, the top K SwiGLU experts run on it, their
// outputs weighted by the router's softmax and added. NormTopk: the K
// weights are the softmax over the K chosen logits (they sum to 1), else
// the softmax over all experts read at the K. Every expert is on the
// device, stacked [experts, …] a projection, and the choice is made there:
// a step reads nothing back.
//
// Sigmoid: the scores are the router's sigmoids, the K highest of scores
// plus SelBias chosen (aux-loss-free routing: the bias picks, the scores
// weigh), renormalized when NormTopk; Scale multiplies the weights. Shared
// is an MLP every token runs, added.
type Experts struct {
	Router          *qwen.QuantLinear // [experts, hidden]
	Gate, Up, Down  qwen.StackedProj
	K               int
	NormTopk        bool
	GroupSize, Bits int
	Sigmoid         bool
	SelBias         engine.Tensor // [experts] f32, nil for none
	Scale           float32       // 0 for 1
	Shared          *qwen.MLP
	// SharedGate weighs Shared's output by the sigmoid of its first row's
	// value (blocks.GatedSharedExpert), nil for none.
	SharedGate *qwen.QuantLinear
	// Mode is the experts' quantization mode when it has no zero points
	// ("mxfp4": engine.LoopOps.GatherModeMatmul), "" for affine.
	Mode string
	// Dense: the experts' projections are kept dense (f16 or bf16, or a
	// checkpoint's fp8 weights decoded at load with their block scales) on
	// a backend that is not engine.NativeWeights, and multiplied by
	// engine.DenseGatherer.GatherDenseMatmul.
	Dense bool
	// GateBias, UpBias, DownBias are each expert's projections' biases,
	// f32 [experts, out], nil for none (gpt-oss).
	GateBias, UpBias, DownBias engine.Tensor
	// Limit clamps the SwiGLU (blocks.Model.SwiGLULimit), 0 for none.
	Limit float32
	// Ungated: no gate projection, each expert down(act(up(x))) with Act,
	// "relu2" (Nemotron-H's) or "silu"; Gate is empty. Gated experts run
	// SwiGLU, or GeGLU when Act is "gelu_tanh".
	Ungated bool
	Act     string
	// RouterNorm norms what the router reads when it reads the stream,
	// not the experts' input (blocks.Router: Gemma 4's), nil for none;
	// PerExpert, f32 [experts], multiplies the chosen experts' weights,
	// nil for none.
	RouterNorm *qwen.RMSNorm
	PerExpert  engine.Tensor
	// Groups, TopGroups: the K are chosen within the TopGroups best of
	// Groups groups of experts, each scored by its two highest selection
	// scores (blocks.Model.ExpertGroups). 0 for none.
	Groups, TopGroups int
	// SqrtSoftplus: the scores are √softplus of the router's logits
	// (blocks.Model.ExpertSqrtSoftplus), picked and weighed as sigmoids
	// are. Clamp and SharedClamp are the experts' and the shared expert's
	// SwiGLU clamped as DeepSeek V4's is (blocks.Model.SwiGLUClamp): the
	// gate at most the limit, up within ±limit, silu(gate)·up; 0 for none.
	SqrtSoftplus       bool
	Clamp, SharedClamp float32
	// Native: the stacks are on the device as the checkpoint stores them
	// (a GGUF's types, or dense), multiplied by engine.NativeWeights.
	Native bool
}

// groupPick is pick [1, L, experts] with the experts outside each row's
// TopGroups best groups pushed far below every score: a group scores the
// sum of its two highest, a kept one is at or above the TopGroups-th best
// (ties kept), and another's distance below it times 1e12 is added.
func (e *Experts) groupPick(b engine.Backend, lo engine.LoopOps, pick engine.Tensor, L int) engine.Tensor {
	E := pick.Shape()[2]
	G, n := e.Groups, E/e.Groups
	g := b.Reshape(pick, 1, L*G, n)
	two := lo.TakeAlong(g, lo.TopK(g, 2), 2)                 // [1, L*G, 2]
	gs := b.Reshape(b.ScalarMul(b.Mean(two, 2), 2), 1, L, G) // [1, L, G]
	top := lo.TakeAlong(gs, lo.TopK(gs, e.TopGroups), 2)     // [1, L, TopGroups]
	least := b.Slice(top, 2, 0, 1)
	for i := 1; i < e.TopGroups; i++ {
		least = lo.Minimum(least, b.Slice(top, 2, i, i+1))
	}
	below := lo.Minimum(b.Add(gs, b.ScalarMul(least, -1)), b.FromFloats([]float32{0}, 1))
	pen := b.Reshape(b.ScalarMul(below, 1e12), 1, L, G, 1)
	return b.Reshape(b.Add(b.Reshape(pick, 1, L, G, n), pen), 1, L, E)
}

// setAct sets the experts' activation, the model's (blocks.Model.Act):
// gated experts run SwiGLU only, ungated ones relu² or SiLU.
func (e *Experts) setAct(b engine.Backend, act string) error {
	switch {
	case !e.Ungated && act == "gelu_tanh":
	case !e.Ungated && act != "silu":
		return fmt.Errorf("gated experts of activation %s", act)
	case act == "relu2":
		if _, ok := b.(engine.ReluSquarer); !ok {
			return fmt.Errorf("experts of relu² on a backend without it")
		}
	case act != "silu":
		return fmt.Errorf("ungated experts of activation %s", act)
	}
	e.Act = act
	if e.Shared != nil {
		e.Shared.Gelu, e.Shared.Relu2 = act == "gelu_tanh", act == "relu2"
	}
	return nil
}

// constF32 is a small weight as f32 constants: read once, not cast in
// every step.
func constF32(b engine.Backend, t engine.Tensor) engine.Tensor {
	return b.FromFloats(b.Floats(t), t.Shape()...)
}

// LoadExperts loads the block under prefix (".../mlp"): the router and the
// three stacked projections, which must be quantized.
func LoadExperts(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config, k int, normTopk, sigmoid bool, scale, limit float32) (*Experts, error) {
	e := &Experts{K: k, NormTopk: normTopk, Sigmoid: sigmoid, Scale: scale, Limit: limit}
	has := func(n string) bool { _, _, err := st.Info(n); return err == nil }
	var err error
	if n := prefix + ".gate.e_score_correction_bias"; has(n) {
		if e.SelBias, err = qwen.LoadTensor(b, st, n); err != nil {
			return nil, err
		}
		e.SelBias = constF32(b, e.SelBias)
	}
	if n := prefix + ".shared_experts"; has(n + ".gate_proj.weight") {
		if e.Shared, err = qwen.LoadMLPFor(b, st, n, cfg); err != nil {
			return nil, fmt.Errorf("the shared experts: %w", err)
		}
	} else if has(n + ".gate_up_proj.weight") { // gate and up one projection (Granite's input_linear)
		if e.Shared, err = qwen.LoadFusedMLPFor(b, st, n, cfg); err != nil {
			return nil, fmt.Errorf("the shared experts: %w", err)
		}
	} else if has(n + ".up_proj.weight") { // no gate (Nemotron-H's)
		if e.Shared, err = qwen.LoadPlainMLP(b, st, n, cfg); err != nil {
			return nil, fmt.Errorf("the shared experts: %w", err)
		}
	}
	if err := e.loadStacked(b, st, cfg, prefix+".gate", prefix+".switch_mlp"); err != nil {
		return nil, err
	}
	return e, nil
}

// LoadSideExperts loads experts stacked under stack (blocks.StackedExperts)
// and the router beside them (blocks.Router) at router, which reads the
// layer's stream: an RMS norm by its scale times hidden^-0.5, per_expert_scale
// on the chosen weights.
func LoadSideExperts(b engine.Backend, st *safetensors.File, router, stack string, cfg qwen.Config, k int, normTopk bool, limit float32) (*Experts, error) {
	e := &Experts{K: k, NormTopk: normTopk, Limit: limit}
	has := func(n string) bool { _, _, err := st.Info(n); return err == nil }
	if err := e.loadStacked(b, st, cfg, router+".proj", stack+".switch_glu"); err != nil {
		return nil, err
	}
	w := make([]float32, cfg.Hidden)
	for i := range w {
		w[i] = 1
	}
	if has(router + ".scale") {
		t, err := qwen.LoadTensor(b, st, router+".scale")
		if err != nil {
			return nil, err
		}
		r := float32(1 / math.Sqrt(float64(cfg.Hidden)))
		for i, x := range b.Floats(t) {
			w[i] = x * r
		}
	}
	e.RouterNorm = &qwen.RMSNorm{Weight: b.FromFloats(w, len(w)), Eps: cfg.RMSEps}
	if has(router + ".per_expert_scale") {
		t, err := qwen.LoadTensor(b, st, router+".per_expert_scale")
		if err != nil {
			return nil, err
		}
		e.PerExpert = constF32(b, t)
	}
	return e, nil
}

// loadStacked loads the router's projection and the experts' stacked
// projections under stack.
func (e *Experts) loadStacked(b engine.Backend, st *safetensors.File, cfg qwen.Config, router, stack string) error {
	has := func(n string) bool { _, _, err := st.Info(n); return err == nil }
	var err error
	gs, bits := cfg.QuantFor(router)
	if e.Router, err = qwen.LoadQuantLinear(b, st, router, gs, bits, has(router+".bias")); err != nil {
		return fmt.Errorf("the router: %w", err)
	}
	first := stack + ".gate_proj"
	if e.Ungated = !has(first + ".weight"); e.Ungated {
		first = stack + ".up_proj"
	}
	e.GroupSize, e.Bits = cfg.QuantFor(first)
	e.Mode = cfg.QuantModeFor(first)
	if !has(first + ".scales") {
		// No scales beside the weight: a stack as its file stores it (a
		// GGUF's type), or dense (bf16, f16, or fp8 with block scales the
		// description names, blocks.Model.FP8Block, decoded at load). The
		// tensor's own form decides, not the model. A backend that holds
		// weights as they are stored multiplies a dense stack there too
		// (engine.NativeWeights); another takes engine.DenseGatherer.
		_, native := b.(engine.NativeWeights)
		_, dense := b.(engine.DenseGatherer)
		switch {
		case native:
			e.Native = true
		case dense:
			e.Dense = true
		default:
			return fmt.Errorf("the experts: stacks with no scales on a backend with no matmul over a dense stack (quantized ones only there)")
		}
		e.Mode = ""
	}
	if _, ok := b.(engine.LoopOps); e.Mode != "" && !ok {
		return fmt.Errorf("experts in %s on a backend with no such matmul", e.Mode)
	}
	for _, p := range []struct {
		name string
		dst  *qwen.StackedProj
		bias *engine.Tensor
	}{{"gate_proj", &e.Gate, &e.GateBias}, {"up_proj", &e.Up, &e.UpBias}, {"down_proj", &e.Down, &e.DownBias}} {
		base := stack + "." + p.name
		if e.Ungated && p.name == "gate_proj" {
			continue
		}
		parts := []struct {
			suffix string
			dst    *engine.Tensor
		}{{".weight", &p.dst.W}, {".scales", &p.dst.S}, {".biases", &p.dst.B}}
		if e.Mode != "" {
			parts = parts[:2] // no zero points
		}
		if e.Native || e.Dense {
			parts = parts[:1] // the weight alone
		}
		for _, t := range parts {
			if *t.dst, err = qwen.LoadTensor(b, st, base+t.suffix); err != nil {
				return fmt.Errorf("the experts (quantized ones only so far): %w", err)
			}
		}
		if has(base + ".bias") {
			t, err := qwen.LoadTensor(b, st, base+".bias")
			if err != nil {
				return err
			}
			*p.bias = constF32(b, t)
		}
	}
	return nil
}

// project is the experts' projection p for the rows x [1, L, K or 1, 1, in]
// routed by idx [1, L, K] -> [1, L, K, 1, out], each expert's bias added.
func (e *Experts) project(b engine.Backend, x, idx engine.Tensor, p qwen.StackedProj, bias engine.Tensor) engine.Tensor {
	var y engine.Tensor
	switch {
	case e.Native:
		y = b.(engine.NativeWeights).GatherWeightMatmul(x, p.W, idx)
	case e.Dense:
		y = b.(engine.DenseGatherer).GatherDenseMatmul(x, p.W, idx)
	case e.Mode != "":
		y = b.(engine.LoopOps).GatherModeMatmul(x, p.W, p.S, idx, e.GroupSize, e.Bits, e.Mode)
	default:
		y = b.GatherQuantMatmul(x, p.W, p.S, p.B, idx, true, e.GroupSize, e.Bits)
	}
	if bias != nil {
		s := idx.Shape()
		y = b.Add(y, b.Reshape(b.TakeAxis(bias, idx, 0), s[0], s[1], s[2], 1, bias.Shape()[1]))
	}
	return y
}

// Forward is the block over x [1, L, hidden]: one token a row, so a
// batched step's rows are tokens as a prompt's are.
func (e *Experts) Forward(b engine.Backend, x engine.Tensor) engine.Tensor {
	return e.ForwardFrom(b, x, x)
}

// ForwardFrom is the block over x, its router reading stream through
// RouterNorm when it has one (the layer's stream, not x), else x.
func (e *Experts) ForwardFrom(b engine.Backend, x, stream engine.Tensor) engine.Tensor {
	lo, ok := b.(engine.LoopOps)
	if !ok {
		panic("qwen35: routed experts on a backend without TopK and TakeAlong")
	}
	shp := x.Shape()
	L, hidden, K := shp[1], shp[2], e.K
	in := x
	if e.RouterNorm != nil {
		in = e.RouterNorm.Forward(b, stream)
	}
	logits := e.routerLogits(b, in) // [1, L, experts]
	var idx, weights engine.Tensor
	topK := func(pick engine.Tensor) engine.Tensor {
		idx := lo.TopK(pick, K) // [1, L, K]
		if RoutePicked != nil {
			idx = RoutePicked(pick, idx)
		}
		return idx
	}
	// The choice and its weights in the backend's router kernels where it
	// has them (engine.ScoredRouter): as ten ops a layer they were most of
	// what a step of DeepSeek V4.1 Flash ran beyond llama.cpp's, whose
	// router is one kernel (nsys, 2027-01-01). The sum is divided as it
	// is: the 1e-20 added below is under a float's last bit of it.
	scaled := false
	if sr, ok := b.(engine.ScoredRouter); ok && (e.Sigmoid || e.SqrtSoftplus) && e.SelBias != nil && e.Groups <= 1 && e.NormTopk && RoutePicked == nil {
		kind, scale := engine.RouteSigmoid, float32(1)
		if e.SqrtSoftplus {
			kind = engine.RouteSqrtSoftplus
		}
		if e.Scale != 0 {
			scale = e.Scale
		}
		if idx, weights = sr.RouteScored(logits, e.SelBias, K, scale, kind); idx != nil {
			scaled = true
		}
	}
	switch {
	case scaled:
	case e.Sigmoid || e.SqrtSoftplus || e.SelBias != nil:
		// The bias picks the experts, the scores weigh them: sigmoids
		// (DeepSeek V3's, GLM's), or a softmax (ERNIE 4.5's).
		var scores engine.Tensor
		if e.SqrtSoftplus {
			scores = lo.Sqrt(b.Softplus(logits))
		} else if e.Sigmoid {
			scores = b.Sigmoid(logits)
		} else {
			scores = b.Softmax(logits, -1)
		}
		pick := scores
		if e.SelBias != nil {
			pick = b.Add(scores, e.SelBias)
		}
		if e.Groups > 1 {
			pick = e.groupPick(b, lo, pick, L)
		}
		idx = topK(pick)
		weights = lo.TakeAlong(scores, idx, 2)
		if e.NormTopk {
			sum := b.ScalarMul(b.Mean(weights, 2), float32(K)) // [1, L]
			weights = lo.Div(weights, b.Reshape(b.ScalarAdd(sum, 1e-20), 1, L, 1))
		}
	case e.NormTopk:
		idx = topK(logits)
		weights = b.Softmax(lo.TakeAlong(logits, idx, 2), -1)
	default:
		idx = topK(logits)
		weights = lo.TakeAlong(b.Softmax(logits, -1), idx, 2)
	}
	if RouteSeen != nil {
		RouteSeen(idx, weights, x)
	}
	if e.Scale != 0 && e.Scale != 1 && !scaled {
		weights = b.ScalarMul(weights, e.Scale)
	}
	if e.PerExpert != nil {
		weights = b.Mul(weights, b.Reshape(b.TakeAxis(e.PerExpert, idx, 0), 1, L, K))
	}
	xe := b.Reshape(x, 1, L, 1, 1, hidden)
	gs, bits := e.GroupSize, e.Bits
	plain := !e.Native && !e.Dense && e.Clamp == 0 && e.Mode == "" && e.GateBias == nil && e.UpBias == nil && e.Limit == 0 && !e.Ungated && e.Act != "gelu_tanh"
	var h engine.Tensor
	if gg, ok := b.(engine.GatedGatherer); ok && plain {
		h = gg.GatherQuantGated(xe, e.Gate.W, e.Gate.S, e.Gate.B, e.Up.W, e.Up.S, e.Up.B, idx, gs, bits)
	}
	if ng, ok := b.(engine.NativeGated); ok && h == nil && e.Native && !e.Ungated && e.GateBias == nil && e.UpBias == nil &&
		e.Act != "gelu_tanh" && (e.Clamp > 0 || e.Limit == 0) {
		// The gate, the up and their gated product as llama.cpp's graph has
		// them, which a card runs as one kernel.
		h = ng.GatherWeightGated(xe, e.Gate.W, e.Up.W, idx, e.Clamp)
	}
	if e.Ungated {
		u := e.project(b, xe, idx, e.Up, e.UpBias)
		if e.Act == "relu2" {
			h = b.(engine.ReluSquarer).ReluSquared(u)
		} else {
			h = b.SiLU(u)
		}
	}
	if h == nil {
		g := e.project(b, xe, idx, e.Gate, e.GateBias)
		u := e.project(b, xe, idx, e.Up, e.UpBias)
		if e.Act == "gelu_tanh" {
			h = b.Mul(b.Gelu(g), u)
		} else if e.Clamp > 0 {
			h = swigluClamp(b, g, u, e.Clamp)
		} else {
			h = swiglu(b, g, u, e.Limit)
		}
	}
	d := b.Reshape(e.project(b, h, idx, e.Down, e.DownBias), 1, L, K, hidden)
	var out engine.Tensor
	if es, ok := b.(engine.ExpertSummer); ok {
		out = es.ExpertSum(d, b.Reshape(weights, 1, L, K))
	}
	if out == nil {
		out = b.ScalarMul(b.Mean(b.Mul(d, b.Reshape(weights, 1, L, K, 1)), 2), float32(K))
	}
	if rr, ok := b.(engine.RawReader); ok {
		out = b.Cast(out, rr.DTypeOf(x))
	}
	if e.SharedGate != nil {
		g := b.Slice(e.SharedGate.Forward(b, x), len(x.Shape())-1, 0, 1)
		out = b.Add(out, b.Mul(b.Sigmoid(g), e.Shared.Forward(b, x)))
	} else if e.Shared != nil && e.SharedClamp > 0 {
		s := e.Shared
		out = b.Add(out, s.Down.Forward(b, swigluClamp(b, s.Gate.Forward(b, x), s.Up.Forward(b, x), e.SharedClamp)))
	} else if e.Shared != nil {
		out = b.Add(out, e.Shared.Forward(b, x))
	}
	return out
}

// swigluClamp is DeepSeek V4's clamped SwiGLU: silu(min(g, limit)) · u, u
// within ±limit.
func swigluClamp(b engine.Backend, g, u engine.Tensor, limit float32) engine.Tensor {
	if sc, ok := b.(engine.SwiGLUClamper); ok {
		if h := sc.SwiGLUClamp(g, u, limit); h != nil {
			return h
		}
	}
	lo := b.(engine.LoopOps)
	lim := b.FromFloats([]float32{limit}, 1)
	u = b.ScalarMul(lo.Minimum(b.ScalarMul(lo.Minimum(u, lim), -1), lim), -1) // max(min(u, l), -l)
	return b.Mul(b.SiLU(lo.Minimum(g, lim)), u)
}

// routerLogits is the router's logits over in, in f32. A router the
// checkpoint left out of its quantization multiplies in f32, in and its
// weight cast: in the weight's own type the logits round to it, and which
// experts a token takes changes at a near tie (Qwen4-35B-A3B's replies
// were not the ones its family's f32 router gave, on all six prompts).
func (e *Experts) routerLogits(b engine.Backend, in engine.Tensor) engine.Tensor {
	r := e.Router
	if r.Scales != nil {
		return b.Cast(r.Forward(b, in), engine.F32)
	}
	y := b.MatMul(b.Cast(in, engine.F32), b.Transpose(b.Cast(r.Weight, engine.F32), 1, 0))
	if r.Bias != nil {
		y = b.Add(y, b.Cast(r.Bias, engine.F32))
	}
	return y
}

// loadSharedGated loads a gated shared expert at prefix
// (blocks.GatedSharedExpert): shared_expert and shared_expert_gate.
func (e *Experts) loadSharedGated(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config) error {
	if e.Shared != nil {
		return fmt.Errorf("%s: a gated shared expert beside shared experts", prefix)
	}
	gs, bits := cfg.QuantFor(prefix + ".shared_expert.gate_proj")
	var err error
	if e.Shared, err = qwen.LoadMLP(b, st, prefix+".shared_expert", gs, bits); err != nil {
		return err
	}
	// The gate is one row, loaded twice over. ggml-cuda's quantized matmul
	// of 2 to 8 columns computes its rows two a block and reads the second
	// whether the weight has it (mmvq.cu, rows_per_cuda_block: only the
	// write is guarded): the row past a one-row weight is past its buffer,
	// an illegal access where the buffer ends a mapping. On Qwen4-35B-A3B
	// a prompt chunk of 2 to 8 tokens, or a step of as many replies,
	// stopped the server at layer 17's gate. With the row there twice the
	// kernels are the ones every other weight takes, and the first row's
	// value the one row's.
	gate := prefix + ".shared_expert_gate"
	gs, bits = cfg.QuantFor(gate)
	e.SharedGate, _, err = qwen.LoadQuantLinearRows(b, st, []string{gate, gate}, gs, bits)
	return err
}

// RoutePicked, when set (by a test), gets each routed block's selection
// scores [1, L, experts] and the experts picked of them [1, L, K], in the
// order the blocks run, and gives the picks the block takes: a pick between
// two scores a rounding apart is not the same on every device (AGENTS.md
// rules 15 and 16), and a test that compares devices sets those alike.
var RoutePicked func(pick, idx engine.Tensor) engine.Tensor

// RouteSeen, when set (by a test), gets each routed block's experts and
// their weights, [1, L, K] each, and its input, in the order the blocks run.
var RouteSeen func(idx, weights, x engine.Tensor)

// swigluAlpha is the clamped SwiGLU's sigmoid slope (gpt-oss's, fixed in
// its block: no config says it).
const swigluAlpha = 1.702

// swiglu is SiLU(g)·u, or with limit the clamped SwiGLU
// (blocks.Model.SwiGLULimit): min(g, limit), u within ±limit,
// (u + 1)·g·σ(1.702·g).
func swiglu(b engine.Backend, g, u engine.Tensor, limit float32) engine.Tensor {
	if limit == 0 {
		return b.Mul(b.SiLU(g), u)
	}
	if c, ok := b.(engine.ClampedSwiGLU); ok {
		return c.SwiGLUClamped(g, u, swigluAlpha, limit)
	}
	lo := b.(engine.LoopOps)
	lim := b.FromFloats([]float32{limit}, 1)
	g = lo.Minimum(g, lim)
	u = b.ScalarMul(lo.Minimum(b.ScalarMul(lo.Minimum(u, lim), -1), lim), -1) // max(min(u, l), -l)
	return b.Mul(b.Mul(g, b.Sigmoid(b.ScalarMul(g, swigluAlpha))), b.ScalarAdd(u, 1))
}
