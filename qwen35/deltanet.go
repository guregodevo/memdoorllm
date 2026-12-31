// Package qwen35 implements Qwen3.5's hybrid text stack (model_type
// "qwen3_5"): a multimodal checkpoint whose language tower interleaves Gated
// DeltaNet linear-attention layers with gated softmax attention every
// full_attention_interval-th layer. Only the text stack is loaded — the
// vision tower's weights are never touched. The forward pass mirrors
// mlx-lm's models/qwen3_5.py (the reference this port is verified against).
package qwen35

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// LinearCache is a Gated DeltaNet layer's cross-step state: the causal-conv
// tail (last K-1 input rows) and the recurrent delta-rule state. Unlike a KV
// cache it holds no per-token history, so it can be cut back only to a
// mark: a copy of the state kept at a length the session asked for (where
// two prompts parted: the end of a shared system prompt, the end of a
// turn). The session keeps the set small (Forget).
type LinearCache struct {
	Conv  engine.Tensor // [1, K-1, convDim], activation dtype
	State engine.Tensor // [1, Hv, Dv, Dk], float32
	steps int

	marks map[int]linearMark // by length

	// within is a length inside the next forward's rows to mark at
	// (qwen.PassMarker), 0 for none; tail is set while the scan runs the
	// rows after it.
	within int
	tail   bool

	// lent is set while the conversation decodes in a batch: its tail and
	// state are row row of the batch's stacked tensors, and Conv and State
	// are nil. The next batched step with the same conversations in the
	// same order reads the stack as it is; anything else takes the row back
	// first (own).
	lent *lentRow

	// parked holds the tail and the state in host memory while the
	// conversation is parked (qwen.Parker); Conv and State are then nil.
	parked *linearMark
}

// Fork is a cache at the mark at n, which it keeps too (qwen.Forker). The
// mark is one in host memory, moved there now if it was still on the
// device: two conversations then share its bytes, not its tensors, which a
// decode step writes in place.
func (c *LinearCache) Fork(b engine.Backend, n int) (qwen.LayerCache, bool) {
	m, ok := c.marks[n]
	hk, isKeeper := b.(engine.HostKeeper)
	if !ok || !isKeeper {
		return nil, false
	}
	if m.hstate == nil {
		if m.conv == nil || m.state == nil {
			return nil, false
		}
		hconv, hstate := hk.ToHost(m.conv), hk.ToHost(m.state)
		if hconv == nil || hstate == nil {
			return nil, false
		}
		m = linearMark{hconv: hconv, hstate: hstate}
		c.marks[n] = m
	}
	conv, state := m.at(b)
	return &LinearCache{Conv: conv, State: state, steps: n, marks: map[int]linearMark{n: m}}, true
}

// Park moves the tail and the state to host memory, and with them the marks
// still on the device; a mark that cannot move goes (qwen.Parker).
func (c *LinearCache) Park(keep func(engine.Tensor) engine.HostCopy) ([]engine.Tensor, bool) {
	if c.lent != nil {
		return nil, false
	}
	if c.parked != nil || c.Conv == nil || c.State == nil {
		return nil, true
	}
	kept := map[engine.Tensor]engine.HostCopy{}
	keepOnce := func(t engine.Tensor) engine.HostCopy {
		if h, ok := kept[t]; ok {
			return h
		}
		h := keep(t)
		kept[t] = h
		return h
	}
	hconv, hstate := keepOnce(c.Conv), keepOnce(c.State)
	if hconv == nil || hstate == nil {
		return nil, false
	}
	for at, m := range c.marks {
		if m.state == nil || m.conv == nil {
			continue // in host memory already
		}
		mc, ms := keepOnce(m.conv), keepOnce(m.state)
		if mc == nil || ms == nil {
			delete(c.marks, at)
			continue
		}
		c.marks[at] = linearMark{hconv: mc, hstate: ms}
	}
	freed := make([]engine.Tensor, 0, len(kept))
	for t := range kept {
		freed = append(freed, t)
	}
	c.parked = &linearMark{hconv: hconv, hstate: hstate}
	c.Conv, c.State = nil, nil
	return freed, true
}

// Unpark makes the tail and the state on the device again (qwen.Parker).
func (c *LinearCache) Unpark(b engine.Backend) {
	if c.parked == nil {
		return
	}
	c.Conv, c.State = c.parked.at(b)
	c.parked = nil
}

// ParkedBytes is the host memory the parked tail and state take
// (qwen.Parker).
func (c *LinearCache) ParkedBytes() int {
	if c.parked == nil {
		return 0
	}
	return c.parked.hconv.Size() + c.parked.hstate.Size()
}

type lentRow struct {
	b           engine.Backend
	conv, state engine.Tensor // [B, K-1, convDim], [B, Hv, Dv, Dk]
	row         int
}

// own takes the conversation's row back from the batch it decoded in.
func (c *LinearCache) own() {
	if l := c.lent; l != nil {
		c.Conv, c.State = l.b.Slice(l.conv, 0, l.row, l.row+1), l.b.Slice(l.state, 0, l.row, l.row+1)
		c.lent = nil
	}
}

// linearMark is the state at one earlier length. The forward pass makes new
// tensors each step and never writes into these, so they stay as they were.
// hconv, hstate are the same in host memory instead (hostMarks).
type linearMark struct {
	conv, state   engine.Tensor
	hconv, hstate engine.HostCopy
	// later: the mark is to move to host memory and has not yet
	// (hostMarksLater): it is conv and state until MarkToHostNow.
	later bool
}

// hostMarks (MEMDOORLLM_HOST_MARKS=1) keeps a recurrent layer's state at a mark
// in host memory: the second copy of the state each conversation holds on
// the device, 150 MiB for the 27B, read back only when a turn returns to
// the mark.
var hostMarks = envvar.Getenv("MEMDOORLLM_HOST_MARKS") == "1"

// SetHostMarks sets MEMDOORLLM_HOST_MARKS for the marks made from now on: the
// default memdoorllm resolves at start (memdoorllm.Open).
func SetHostMarks(on bool) { hostMarks = on }

// HostMarks is whether marks made from now on go to host memory.
func HostMarks() bool { return hostMarks }

// at is the mark's conv tail and state on the device, made again from host
// memory when it was kept there.
func (m linearMark) at(b engine.Backend) (engine.Tensor, engine.Tensor) {
	if m.hstate != nil {
		hk := b.(engine.HostKeeper)
		return hk.FromHost(m.hconv), hk.FromHost(m.hstate)
	}
	return m.conv, m.state
}

func (c *LinearCache) Len() int { return c.steps }

// Recurrent: its state is cut back only to a mark (qwen.Recurrent).
func (c *LinearCache) Recurrent() bool { return true }

func (c *LinearCache) CanTruncate(n int) bool {
	if n == 0 || n >= c.steps {
		return true
	}
	_, ok := c.marks[n]
	return ok
}

// Truncate returns to the mark at n, or resets when n is 0. The marks past
// n go: the prefix they were made on changes from n.
func (c *LinearCache) Truncate(b engine.Backend, n int) {
	if n >= c.steps {
		return
	}
	c.own()
	if m, ok := c.marks[n]; ok {
		c.Conv, c.State = m.at(b)
		c.steps = n
	} else {
		c.Conv, c.State, c.steps = nil, nil, 0
	}
	for at := range c.marks {
		if at > n {
			delete(c.marks, at)
		}
	}
}

func (c *LinearCache) Mark() {
	if c.steps == 0 {
		return
	}
	c.own()
	if c.marks == nil {
		c.marks = map[int]linearMark{}
	}
	c.marks[c.steps] = linearMark{conv: c.Conv, state: c.State}
}

func (c *LinearCache) Forget(n int) { delete(c.marks, n) }

// MarkWithin marks the state at length n while the next forward's rows run
// through it (qwen.PassMarker): the scan is cut in two there.
func (c *LinearCache) MarkWithin(n int) { c.within = n }

// MarkToHost moves the mark at the current length to host memory, with
// MEMDOORLLM_HOST_MARKS=1 (qwen.HostMarker). Its device tensors are the live
// state's, so they are only let go of, not freed.
func (c *LinearCache) MarkToHost(b engine.Backend) { c.MarkToHostAt(b, c.steps) }

// MarkToHostAt is MarkToHost for the mark at n (qwen.PassMarker).
func (c *LinearCache) MarkToHostAt(b engine.Backend, n int) {
	m, ok := c.marks[n]
	hk, isKeeper := b.(engine.HostKeeper)
	if !hostMarks || !ok || !isKeeper || m.state == nil || m.conv == nil {
		return
	}
	if hostMarksLater {
		m.later = true
		c.marks[n] = m
		return
	}
	hconv, hstate := hk.ToHost(m.conv), hk.ToHost(m.state)
	if hconv == nil || hstate == nil {
		return
	}
	c.marks[n] = linearMark{hconv: hconv, hstate: hstate}
}

// hostMarksLater (MEMDOORLLM_HOST_MARKS_LATER=1, with MEMDOORLLM_HOST_MARKS=1) leaves
// a prompt's marks on the device at the prompt's end and moves them to
// host memory between the decode steps that follow, a few layers a step
// (qwen.MarksToHost): the copy, ~20-45 ms of a 27B prompt at 20 streams on
// an RTX 5090 (r59), is then not before the reply's first token.
var hostMarksLater = envvar.Getenv("MEMDOORLLM_HOST_MARKS_LATER") == "1"

// SetHostMarksLater sets MEMDOORLLM_HOST_MARKS_LATER for the marks made from now
// on and returns the value it replaces.
func SetHostMarksLater(on bool) bool {
	old := hostMarksLater
	hostMarksLater = on
	return old
}

// MarksLater is how many of the cache's marks wait to move to host memory
// (qwen.LaterMarker).
func (c *LinearCache) MarksLater() int {
	n := 0
	for _, m := range c.marks {
		if m.later {
			n++
		}
	}
	return n
}

// MarkToHostNow moves one waiting mark to host memory (qwen.LaterMarker),
// false when none waits or it cannot move: it then stays on the device.
func (c *LinearCache) MarkToHostNow(b engine.Backend) bool {
	hk, ok := b.(engine.HostKeeper)
	for at, m := range c.marks {
		if !m.later {
			continue
		}
		m.later = false
		c.marks[at] = m
		if !ok {
			return false
		}
		hconv, hstate := hk.ToHost(m.conv), hk.ToHost(m.state)
		if hconv == nil || hstate == nil {
			return false
		}
		c.marks[at] = linearMark{hconv: hconv, hstate: hstate}
		return true
	}
	return false
}

// Carry is the conv tail and the state a decode step replaces.
func (c *LinearCache) Carry() []engine.Tensor {
	c.own()
	if c.Conv == nil || c.State == nil {
		return []engine.Tensor{}
	}
	return []engine.Tensor{c.Conv, c.State}
}

func (c *LinearCache) SetCarry(ts []engine.Tensor) {
	if len(ts) == 2 {
		c.Conv, c.State, c.lent = ts[0], ts[1], nil
	}
}

// Settle: a recorded step's runs advanced the state in place.
func (c *LinearCache) Settle(_ engine.StepReplayer, n int) { c.steps = n }

func (c *LinearCache) Tensors() []engine.Tensor {
	ts := make([]engine.Tensor, 0, 2+2*len(c.marks))
	if c.lent != nil {
		ts = append(ts, c.lent.conv, c.lent.state)
	}
	if c.Conv != nil {
		ts = append(ts, c.Conv)
	}
	if c.State != nil {
		ts = append(ts, c.State)
	}
	for _, m := range c.marks {
		if m.state != nil {
			ts = append(ts, m.conv, m.state)
		}
	}
	return ts
}

// GatedDeltaNet is one linear-attention layer: a depthwise causal conv over
// the packed q/k/v projection, the gated delta-rule recurrence over a
// [heads, Dv, Dk] state, and a z-gated RMSNorm before the output projection.
type GatedDeltaNet struct {
	InQKV, InZ, InA, InB *qwen.QuantLinear
	// InAll is the four input projections as one layer (qwen.FuseProjections),
	// the four nil; inRows their output widths in order.
	InAll   *qwen.QuantLinear
	inRows  []int
	OutProj *qwen.QuantLinear
	ConvW   engine.Tensor // [convDim, K, 1]
	DtBias  engine.Tensor // [Hv]
	NegA    engine.Tensor // -exp(A_log), [Hv], f32 (precomputed)
	NormW   engine.Tensor // gated-RMSNorm weight [Dv]
	// dtBias32, normW32: DtBias and NormW in f32, folded once, for the
	// fused decode ops (engine.GatedDeltaDecoder).
	dtBias32, normW32 engine.Tensor
	QKOnes            engine.Tensor // ones [Dk] — weightless q/k RMSNorm

	KHeads, VHeads, KDim, VDim, ConvK int
	Eps                               float32

	// SigmoidGate: the output gate is sigmoid(z), not SiLU(z) (Qwen4's
	// output_gate_type). The ops that fuse the SiLU gate are then not
	// taken.
	SigmoidGate bool
}

// LoadGatedDeltaNet loads the layer under prefix (".../linear_attn").
func LoadGatedDeltaNet(b engine.Backend, st *safetensors.File, prefix string, cfg qwen.Config) (*GatedDeltaNet, error) {
	load := func(name string) (*qwen.QuantLinear, error) {
		gs, bits := cfg.QuantFor(prefix + "." + name)
		return qwen.LoadQuantLinear(b, st, prefix+"."+name, gs, bits, false)
	}
	d := &GatedDeltaNet{
		KHeads: cfg.LinearKHeads, VHeads: cfg.LinearVHeads,
		KDim: cfg.LinearKDim, VDim: cfg.LinearVDim, ConvK: cfg.ConvKernel,
		Eps: cfg.RMSEps,
	}
	var err error
	if qwen.FuseProjections {
		names := []string{"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"}
		gs, bits := cfg.QuantFor(prefix + "." + names[0])
		same := true
		ps := make([]string, len(names))
		for i, n := range names {
			ps[i] = prefix + "." + n
			if g, bt := cfg.QuantFor(ps[i]); g != gs || bt != bits {
				same = false
			}
		}
		if same {
			if d.InAll, d.inRows, err = qwen.LoadQuantLinearRows(b, st, ps, gs, bits); err != nil {
				d.InAll = nil
			}
		}
	}
	if d.InAll == nil {
		if d.InQKV, err = load("in_proj_qkv"); err != nil {
			return nil, err
		}
		if d.InZ, err = load("in_proj_z"); err != nil {
			return nil, err
		}
		if d.InA, err = load("in_proj_a"); err != nil {
			return nil, err
		}
		if d.InB, err = load("in_proj_b"); err != nil {
			return nil, err
		}
	}
	if d.OutProj, err = load("out_proj"); err != nil {
		return nil, err
	}
	if d.ConvW, err = qwen.LoadTensor(b, st, prefix+".conv1d.weight"); err != nil {
		return nil, err
	}
	// A checkpoint as PyTorch stores it keeps the filters [C, 1, K], MLX's
	// conversions [C, K, 1]: the same values in the same order. Read as
	// [C, K, 1], the first took K for 1 and ended the server in ggml's reshape
	// (SimeronAI/Marlin-4B, 2026-12-31).
	if sh := d.ConvW.Shape(); len(sh) == 3 && sh[1] == 1 && sh[2] > 1 {
		d.ConvW = b.Reshape(d.ConvW, sh[0], sh[2], 1)
	}
	if d.DtBias, err = qwen.LoadTensor(b, st, prefix+".dt_bias"); err != nil {
		return nil, err
	}
	aLog, err := qwen.LoadTensor(b, st, prefix+".A_log")
	if err != nil {
		return nil, err
	}
	// The decay base -exp(A_log) is a constant of the weights; fold it once.
	d.NegA = b.ScalarMul(b.Exp(b.Cast(aLog, engine.F32)), -1)
	if d.NormW, err = qwen.LoadTensor(b, st, prefix+".norm.weight"); err != nil {
		return nil, err
	}
	d.refold(b)
	ones := make([]float32, d.KDim)
	for i := range ones {
		ones[i] = 1
	}
	d.QKOnes = b.FromFloats(ones, d.KDim)
	return d, nil
}

// Forward runs the layer on x [1, S, hidden] with the layer's cache (nil for
// a stateless single pass), returning [1, S, hidden].
func (d *GatedDeltaNet) Forward(b engine.Backend, x engine.Tensor, cache *LinearCache) engine.Tensor {
	S := x.Shape()[1]
	qkv, z, aProj, bProj, whole := d.project(b, x, S)
	ys := d.scan(b, qkv, aProj, bProj, []*LinearCache{cache}, S, nil, whole)
	return d.OutProj.Forward(b, d.promptGated(b, x, ys, z, S, whole))
}

// promptGated is a prompt's gated output before the output projection,
// [1, S, Hv*Dv]: Forward's, for S rows of one conversation.
func (d *GatedDeltaNet) promptGated(b engine.Backend, x, ys, z engine.Tensor, S int, whole engine.Tensor) engine.Tensor {
	if gd, ok := b.(engine.GatedDeltaDecoder); ok && whole != nil && S > 1 && d.KDim == d.VDim && !d.SigmoidGate && promptOutputFused(b) {
		// silu(z) * norm(y) in one op, z read where it lies, as vLLM's
		// fused gated RMS norm.
		if out := gd.GatedDeltaOutput(ys, whole, d.inRows[0], d.normW32, d.Eps, d.VHeads, d.VDim); out != nil {
			if rr, ok := b.(engine.RawReader); ok {
				out = b.Cast(out, rr.DTypeOf(x))
			}
			return b.Reshape(out, 1, S, d.VHeads*d.VDim)
		}
	}
	return d.gated(b, x, ys, z, S, whole)
}

// ForwardPrompts runs the new rows of several conversations, x
// [1, sum(lens), hidden] with conversation j's lens[j] rows after
// conversation j-1's: the input and output projections once over every
// row, and each conversation's convolution and recurrence on its own cache,
// as Forward runs them. No row is padded: the rows of prompts of any
// lengths lie end to end. Each conversation's output is the one Forward
// gives it where the projections' kernels are the same for its rows alone.
func (d *GatedDeltaNet) ForwardPrompts(b engine.Backend, x engine.Tensor, caches []*LinearCache, lens []int) engine.Tensor {
	T := x.Shape()[1]
	qkv, z, aProj, bProj, whole := d.project(b, x, T)
	rows := func(t engine.Tensor, at, n int) engine.Tensor {
		if t == nil {
			return nil
		}
		return b.Slice(t, 1, at, at+n)
	}
	var out engine.Tensor
	at := 0
	for j, n := range lens {
		w := rows(whole, at, n)
		ys := d.scan(b, rows(qkv, at, n), rows(aProj, at, n), rows(bProj, at, n), []*LinearCache{caches[j]}, n, nil, w)
		g := d.promptGated(b, x, ys, rows(z, at, n), n, w)
		if out == nil {
			out = g
		} else {
			out = b.Concat(out, g, 1)
		}
		at += n
	}
	return d.OutProj.Forward(b, out)
}

// promptOutputFused reports whether a prompt's layer output takes the fused
// op: with the prompt op (MEMDOORLLM_GGML_GDN_PROMPT), on a backend that says so.
func promptOutputFused(b engine.Backend) bool {
	p, ok := b.(interface{ GDNPromptOn() bool })
	return ok && p.GDNPromptOn()
}

// ForwardBatch runs B conversations' next tokens, x [1, B, hidden], one row
// each: the projections once over the B rows, and the conv and the
// recurrence as one op each over the B conversations' stacked states. A
// held row (held, nil for none) keeps its tail and state.
func (d *GatedDeltaNet) ForwardBatch(b engine.Backend, x engine.Tensor, caches []*LinearCache, held *rowsOn) engine.Tensor {
	B := x.Shape()[1]
	qkv, z, aProj, bProj, whole := d.project(b, x, B)
	if whole != nil {
		qkv, z = d.cut(b, whole, 0), b.Reshape(d.cut(b, whole, 1), 1, B, d.VHeads, d.VDim)
	}
	ys := d.scan(b, qkv, aProj, bProj, caches, 1, held, whole)
	if gd, ok := b.(engine.GatedDeltaDecoder); ok && whole != nil && (B > 1 || caches[0].lent != nil) && d.KDim == d.VDim && !d.SigmoidGate {
		// silu(z) * norm(y) in one op, z read where it lies.
		if out := gd.GatedDeltaOutput(ys, whole, d.inRows[0], d.normW32, d.Eps, d.VHeads, d.VDim); out != nil {
			if rr, ok := b.(engine.RawReader); ok {
				out = b.Cast(out, rr.DTypeOf(x))
			}
			return d.OutProj.Forward(b, b.Reshape(out, 1, B, d.VHeads*d.VDim))
		}
	}
	return d.output(b, x, ys, z, B, nil)
}

// project is the layer's input projections for S rows. With the fused
// projection (MEMDOORLLM_FUSE_PROJ=1), whole is it, a and b are cut from it, and
// qkv and z are nil: they are cut (d.cut) where a path reads them, so a path
// that reads them where they lie makes no copy of them.
func (d *GatedDeltaNet) project(b engine.Backend, x engine.Tensor, S int) (qkv, z, aProj, bProj, whole engine.Tensor) {
	if d.InAll != nil {
		whole = d.InAll.Forward(b, x)
		return nil, nil, d.cut(b, whole, 2), d.cut(b, whole, 3), whole
	}
	qkv = d.InQKV.Forward(b, x) // [1, S, convDim]
	z = b.Reshape(d.InZ.Forward(b, x), 1, S, d.VHeads, d.VDim)
	aProj = d.InA.Forward(b, x) // [1, S, Hv]
	bProj = d.InB.Forward(b, x) // [1, S, Hv]
	return qkv, z, aProj, bProj, nil
}

// cut is the fused projection's part i (qkv, z, a, b), as qwen.SplitLast cuts it.
func (d *GatedDeltaNet) cut(b engine.Backend, whole engine.Tensor, i int) engine.Tensor {
	at := 0
	for _, w := range d.inRows[:i] {
		at += w
	}
	axis := len(whole.Shape()) - 1
	return b.Slice(whole, axis, at, at+d.inRows[i])
}

// scan is the conv and the recurrence for len(caches) conversations of S new
// rows each, the rows [1, B*S, ·] in conversation order, each conversation
// on its cache's tail and state -> ys [1, B*S, Hv, Dv]. The B conversations'
// tails and states are stacked into one conv and one scan; one conversation
// builds exactly the graph it always did.
//
// whole, when not nil, is the fused projection qkv was cut from (its first
// convDim channels): one conversation's prompt of at least the conv's tail
// is then convolved from it where it lies (engine.CutConvolver), and the cut
// itself is never computed; so are stacked rows' decode tokens, their tails
// shifted in place (engine.ConvUpdater).
func (d *GatedDeltaNet) scan(b engine.Backend, qkv, aProj, bProj engine.Tensor, caches []*LinearCache, S int, held *rowsOn, whole engine.Tensor) engine.Tensor {
	B := len(caches)
	if B == 1 && caches[0] != nil && caches[0].within > 0 {
		// A mark inside these rows (qwen.PassMarker): the rows before it,
		// the mark, then the rest from it. The projections stay one pass.
		c := caches[0]
		m := c.within - c.steps
		c.within = 0
		if m > 0 && m < S {
			rows := func(t engine.Tensor, from, to int) engine.Tensor {
				if t == nil {
					return nil
				}
				return b.Slice(t, 1, from, to)
			}
			y0 := d.scan(b, rows(qkv, 0, m), rows(aProj, 0, m), rows(bProj, 0, m), caches, m, held, rows(whole, 0, m))
			c.Mark()
			c.tail = true
			y1 := d.scan(b, rows(qkv, m, S), rows(aProj, m, S), rows(bProj, m, S), caches, S-m, held, rows(whole, m, S))
			c.tail = false
			return b.Concat(y0, y1, 1)
		}
	}
	convDim := 2*d.KHeads*d.KDim + d.VHeads*d.VDim
	keyDim := d.KHeads * d.KDim
	// batched: the rows decode as a batch, their states in a stack (lent):
	// more than one row, or the one row a batched step stacked (joinAhead),
	// so that the step over it is recorded and replayed as any batch's. A
	// conversation decoding on its own (no stack) and a prompt are not.
	batched := B > 1 || (S == 1 && caches[0] != nil && caches[0].lent != nil)
	if batched {
		qkv = b.Reshape(qkv, B, S, convDim)
		aProj = b.Reshape(aProj, B, S, d.VHeads)
		bProj = b.Reshape(bProj, B, S, d.VHeads)
	}
	// The B conversations decoded the last step together, in this order:
	// their stacked tails and states are this step's input as they are.
	var lent *lentRow
	if batched {
		lent = caches[0].lentStack(caches)
	}
	for _, c := range caches {
		if lent == nil && c != nil {
			c.own()
		}
	}
	unstack := func(t engine.Tensor, set func(c *LinearCache, t engine.Tensor)) {
		for j, c := range caches {
			if c == nil {
				continue
			}
			if B == 1 {
				set(c, t)
			} else {
				set(c, b.Slice(t, 0, j, j+1))
			}
		}
	}

	// Causal depthwise conv over [conv tail ++ qkv]; keep the new tail. The
	// zero pad is f32 and Concat promotes — cheaper than guessing the
	// activation dtype, and the recurrence casts to f32 anyway.
	// first: the caches are the first B rows of a stack of more
	// (engine.RowPrefix); the step reads and writes those rows of it.
	first := lent != nil && lent.conv.Shape()[0] > B
	var tails engine.Tensor
	if lent != nil {
		tails = lent.conv
	} else {
		tails = d.stackTails(b, caches)
	}
	var newTails, convOut engine.Tensor
	// A prompt's conv, SiLU, q and k norm, gates and scan in one kernel and
	// the scan, as vLLM's gdn_prefill_conv runs them (engine.GatedDeltaPrompter).
	if gp, ok := b.(engine.GatedDeltaPrompter); ok && whole != nil && B == 1 && (S > 1 || caches[0].tail) && lent == nil && d.ConvK == 4 && d.KDim == d.VDim {
		nt := engine.Zeros(b, 1, d.ConvK-1, convDim)
		offA := d.inRows[0] + d.inRows[1]
		if y, st, ok := gp.GatedDeltaPrompt(whole, tails, nt, d.ConvW, offA, offA+d.inRows[2], d.dtBias32, d.NegA, d.stackStates(b, caches), d.KHeads, d.VHeads, d.KDim); ok {
			unstack(nt, func(c *LinearCache, t engine.Tensor) { c.Conv = t })
			unstack(st, func(c *LinearCache, t engine.Tensor) { c.State, c.steps = t, c.steps+S })
			return y
		}
	}
	if cc, ok := b.(engine.CutConvolver); ok && whole != nil && B == 1 && S >= d.ConvK-1 {
		if c := cc.Conv1dDepthwiseOver(tails, whole, 0, convDim, d.ConvW); c != nil {
			convOut = b.SiLU(c) // [1, S, convDim]
			// The last K-1 rows of [tail ++ qkv] are qkv's: S >= K-1.
			newTails = b.Cast(b.Slice(b.Slice(whole, 1, S-(d.ConvK-1), S), 2, 0, convDim), engine.F32)
		}
	}
	// A held row kept where it is (engine.HoldByGate): the conv update
	// skips it, the scan's gates leave its state.
	gateHeld := held != nil && batched && engine.HoldByGate
	tailsKept := false
	if cu, ok := b.(engine.ConvUpdater); ok && convOut == nil && lent != nil && S == 1 && ((held == nil && engine.MoveRows) || gateHeld) {
		// One decode token a row on stacked rows: the conv reads each row's
		// input where it lies (in the fused projection when there is one)
		// and shifts the stacked tails in place, which are then this
		// step's new tails as they are.
		src := qkv
		if whole != nil {
			src = whole
		}
		var rows engine.Tensor
		if gateHeld {
			rows = held.on
		}
		if c := cu.ConvUpdate(tails, src, 0, convDim, d.ConvW, rows); c != nil {
			convOut, newTails, tailsKept = b.SiLU(c), tails, gateHeld
		}
	}
	if convOut == nil {
		if qkv == nil {
			qkv = d.cut(b, whole, 0)
		}
		if first {
			tails = b.Slice(tails, 0, 0, B)
		}
		convIn := b.Concat(tails, qkv, 1)
		total := convIn.Shape()[1]
		newTails = b.Slice(convIn, 1, total-(d.ConvK-1), total)
		convOut = b.SiLU(d.Conv(b, convIn)) // [B, S, convDim]
	}

	var state, oldState, ys engine.Tensor
	// One decode token a row whose conv was the update: the gates, the q
	// and k norm and the scan's inputs in one op (engine.GatedDeltaDecoder),
	// a held row left by its gates there too.
	fused := false
	if gd, ok := b.(engine.GatedDeltaDecoder); ok && convOut != nil && whole != nil && lent != nil && newTails == tails && S == 1 && (held == nil || gateHeld) && d.KDim == d.VDim {
		offA := d.inRows[0] + d.inRows[1]
		var on engine.Tensor
		if gateHeld {
			on = held.on
		}
		if y, st, ok := gd.GatedDeltaDecode(convOut, whole, offA, offA+d.inRows[2], d.dtBias32, d.NegA, lent.state, on, d.KHeads, d.VHeads, d.KDim); ok {
			ys, state, fused = y, st, true
		}
	}
	if !fused {
		// Gates, computed in f32 like the reference: beta = sigmoid(b),
		// g = exp(-exp(A_log) * softplus(a + dt_bias)).
		beta := b.Sigmoid(b.Cast(bProj, engine.F32))                                  // [B, S, Hv]
		logG := b.Mul(b.Softplus(b.Cast(b.Add(aProj, d.DtBias), engine.F32)), d.NegA) // [B, S, Hv]

		// A held row kept by its gates: decay 1 (its log 0) and write 0 leave
		// its state as the scan read it.
		if gateHeld {
			on3 := b.Reshape(held.on, B, 1, 1)
			beta, logG = b.Mul(beta, on3), b.Mul(logG, on3)
		}

		if lent != nil {
			state = lent.state
		} else {
			state = d.stackStates(b, caches)
		}

		// The whole recurrence is one fused op (a metal kernel on MLX, a plain
		// loop on CPU); k-head → v-head mapping happens inside it.
		_, firstScan := b.(engine.PrefixWriter) // its scan takes the stack and reads its first rows
		firstScan = firstScan && first
		if first && !(firstScan && gateHeld && d.KDim == d.VDim) {
			state = b.Slice(state, 0, 0, B)
		}
		oldState = state
		if cs, ok := b.(engine.DeltaConvScanner); ok && d.KDim == d.VDim {
			// The backend takes q, k and v as they lie in the conv's output.
			ys, state = cs.GatedDeltaConvScan(convOut, logG, beta, state, d.KHeads, d.VHeads, d.KDim)
		} else {
			q := b.Reshape(b.Slice(convOut, 2, 0, keyDim), B, S, d.KHeads, d.KDim)
			k := b.Reshape(b.Slice(convOut, 2, keyDim, 2*keyDim), B, S, d.KHeads, d.KDim)
			v := b.Reshape(b.Slice(convOut, 2, 2*keyDim, convDim), B, S, d.VHeads, d.VDim)

			// Weightless per-head RMSNorm, then the reference's scale split: q
			// carries inv_scale^2, k carries inv_scale (inv_scale = Dk^-1/2).
			invScale := float32(1.0) / sqrtf(float32(d.KDim))
			q = b.ScalarMul(b.RMSNorm(q, d.QKOnes, 1e-6), invScale*invScale)
			k = b.ScalarMul(b.RMSNorm(k, d.QKOnes, 1e-6), invScale)
			ys, state = b.GatedDeltaScan(
				b.Cast(q, engine.F32), b.Cast(k, engine.F32), b.Cast(v, engine.F32),
				b.Exp(logG), beta, state) // ys [B, S, Hv, Dv]
		}
	}
	if held != nil && batched {
		// A held row's tail and state are the ones it came with.
		on3, off3 := b.Reshape(held.on, B, 1, 1), b.Reshape(held.off, B, 1, 1)
		if !tailsKept {
			newTails = b.Add(b.Mul(tails, off3), b.Mul(newTails, on3))
		}
		if !gateHeld {
			state = b.Add(b.Mul(oldState, held.off), b.Mul(state, held.on))
		}
	}
	if first {
		// The first rows' new tails and states into the stack, unless the
		// step wrote them there itself; the caches stay lent to it.
		pw, _ := b.(engine.PrefixWriter)
		for _, w := range [][2]engine.Tensor{{lent.conv, newTails}, {lent.state, state}} {
			if w[1] != w[0] && (pw == nil || !pw.WritePrefix(w[0], w[1])) {
				panic("qwen35: a step over a stack's first rows on a backend that cannot write them")
			}
		}
		for _, c := range caches {
			c.steps += S
		}
		return b.Reshape(ys, 1, B*S, d.VHeads, d.VDim)
	}
	if batched {
		if ow, ok := b.(engine.OverWriter); ok && lent != nil && engine.MoveRows {
			// The stacks are replaced in place (engine.MoveRows): the new
			// states are not held beside the ones they replace.
			if ow.WriteOver(lent.conv, newTails) {
				newTails = lent.conv
			}
			if ow.WriteOver(lent.state, state) {
				state = lent.state
			}
		}
		// Each conversation's row stays in the stack until something else
		// needs it.
		for j, c := range caches {
			c.Conv, c.State, c.steps = nil, nil, c.steps+S
			c.lent = &lentRow{b: b, conv: newTails, state: state, row: j}
		}
	} else {
		unstack(newTails, func(c *LinearCache, t engine.Tensor) { c.Conv = t })
		unstack(state, func(c *LinearCache, t engine.Tensor) { c.State, c.steps = t, c.steps+S })
	}
	if batched {
		ys = b.Reshape(ys, 1, B*S, d.VHeads, d.VDim)
	}
	return ys
}

// stackTails is the conversations' conv tails stacked in their order,
// [B, K-1, convDim]: zeros for a conversation with none.
func (d *GatedDeltaNet) stackTails(b engine.Backend, caches []*LinearCache) engine.Tensor {
	convDim := 2*d.KHeads*d.KDim + d.VHeads*d.VDim
	return stackRows(b, caches, func(c *LinearCache) engine.Tensor { return c.Conv }, func() engine.Tensor {
		return engine.Zeros(b, 1, d.ConvK-1, convDim)
	})
}

// stackStates is the conversations' states stacked in their order,
// [B, Hv, Dv, Dk]: zeros for a conversation with none.
func (d *GatedDeltaNet) stackStates(b engine.Backend, caches []*LinearCache) engine.Tensor {
	return stackRows(b, caches, func(c *LinearCache) engine.Tensor { return c.State }, func() engine.Tensor {
		return engine.Zeros(b, 1, d.VHeads, d.VDim, d.KDim)
	})
}

// stackRows concatenates part of each cache along the first axis, zeros
// for a cache that is nil or has no part.
func stackRows(b engine.Backend, caches []*LinearCache, part func(c *LinearCache) engine.Tensor, zeros func() engine.Tensor) engine.Tensor {
	var out engine.Tensor
	for _, c := range caches {
		var t engine.Tensor
		if c != nil {
			t = part(c)
		}
		if t == nil {
			t = zeros()
		}
		if out == nil {
			out = t
		} else {
			out = b.Concat(out, t, 0)
		}
	}
	return out
}

// rowsOn are a batched step's rows on and off, [B, 1, 1, 1] each
// (engine.RowHolder): a held row's recurrent state stays as it was.
type rowsOn struct{ on, off engine.Tensor }

// RowsOn is a batched step's rows on and off (BatchForward).
type RowsOn = rowsOn

// On is 1 for each row on and 0 for each held.
func (r *rowsOn) On(b engine.Backend) []float32 { return b.Floats(r.on) }

// TailLayer is the layer whose sizes stack the caches TailWindow keeps
// n rows of width c in (JoinLayer.Linear): a tail [1, n, c] and a
// placeholder state [1, 1, c, 1].
func TailLayer(n, c int) *GatedDeltaNet {
	return &GatedDeltaNet{KHeads: 0, KDim: 1, VHeads: 1, VDim: c, ConvK: n + 1}
}

// AppendKeys writes B conversations' new keys k [1, B, d] (one token
// each, a single head) into caches, row j at offsets[j], with no attention
// over them: into the pool the caches are lent to, or one made for them
// (engine.KVPooler), as a batched attention writes its own; cache by cache
// on a backend that pools nothing. The values kept beside them are the
// keys again. Qwen4's indexer keeps each token's key this way. It returns
// the pool written, nil when the backend pools nothing. after, when not
// nil, writes more into the pool once the keys are in (Indexer.Pooled).
func AppendKeys(b engine.Backend, caches []*qwen.KVCache, k engine.Tensor, offsets []int, d int, after func(engine.Pool)) engine.Pool {
	B := len(caches)
	kp, pools := b.(engine.KVPooler)
	if _, ok := b.(engine.RowAttention); !ok {
		pools = false
	}
	if pools {
		rows := b.Reshape(k, B, 1, 1, d)
		pool := poolOf(kp, caches, offsets, 0, 1, d, 0)
		pool.Append(rows, nil, offsets)
		if after != nil {
			after(pool)
		}
		for j, c := range caches {
			c.Grow(offsets[j] + 1)
		}
		return pool
	}
	if after != nil {
		panic("qwen35: pooled indexer keys on a backend that pools nothing")
	}
	ra, _ := b.(engine.BatchStepReplayer)
	for j, c := range caches {
		if ra != nil {
			ra.AppendRow(j)
		}
		row := b.Reshape(b.Slice(k, 1, j, j+1), 1, 1, 1, d)
		c.UpdateKeys(b, row)
	}
	return nil
}

// TailWindow is, for conversations whose last n rows of some input a
// LinearCache keeps as its tail (Conv; its State a placeholder), those
// rows followed by the new ones x [B, S, C]: [B, n+S, C], what a causal
// convolution reads. The caches' tails become its last n rows. It keeps
// them as the delta net's scan keeps its own: one conversation's in its
// cache, a batch's in a stack the caches are lent rows of, read as it is
// by the next step of the same conversations; a held row keeps its tail; a
// mark inside the rows (MarkWithin) is made at its length. Qwen4's n-gram
// embedding runs its convolution on it.
func TailWindow(b engine.Backend, caches []*LinearCache, x engine.Tensor, n int, held *RowsOn) engine.Tensor {
	split := 0
	if c := caches[0]; x.Shape()[0] == 1 && c.within > 0 {
		if m := c.within - c.steps; m > 0 && m < x.Shape()[1] {
			split = m
		}
		c.within = 0
	}
	C := x.Shape()[2]
	full, _ := recurWindow(b, caches, x, n, held, split, func() engine.Tensor {
		return engine.Zeros(b, 1, 1, C, 1) // TailLayer's state
	}, nil)
	return full
}

// recurWindow is TailWindow for a layer that also carries a state through
// the rows: scan, given the window [B, n+S, C] and the B states, gives the
// layer's output and the new states, kept as the tails are (a held row
// keeps its own). With scan nil the state is a placeholder kept as it is,
// out is the window, and split, when not 0, is a mark's length inside the
// rows of one conversation. zeroState is one conversation's first state.
func recurWindow(b engine.Backend, caches []*LinearCache, x engine.Tensor, n int, held *RowsOn, split int,
	zeroState func() engine.Tensor, scan func(full, state engine.Tensor) (out, newState engine.Tensor)) (full, out engine.Tensor) {
	sh := x.Shape()
	B, S, C := sh[0], sh[1], sh[2]
	batched := B > 1 || (S == 1 && caches[0].lent != nil)
	var lent *lentRow
	if batched {
		lent = caches[0].lentStack(caches)
	}
	if lent == nil {
		for _, c := range caches {
			c.own()
		}
	}
	first := lent != nil && lent.conv.Shape()[0] > B
	var tails, state engine.Tensor
	if lent != nil {
		tails, state = lent.conv, lent.state
	} else {
		tails = stackRows(b, caches, func(c *LinearCache) engine.Tensor { return c.Conv }, func() engine.Tensor {
			z := engine.Zeros(b, 1, n, C)
			if rr, ok := b.(engine.RawReader); ok {
				z = b.Cast(z, rr.DTypeOf(x))
			}
			return z
		})
		state = stackRows(b, caches, func(c *LinearCache) engine.Tensor { return c.State }, zeroState)
	}
	read, readState := tails, state
	if first {
		read = b.Slice(tails, 0, 0, B)
		if scan != nil {
			readState = b.Slice(state, 0, 0, B)
		}
	}
	full = b.Concat(read, x, 1)
	out = full
	newTails, newState := b.Slice(full, 1, S, S+n), state
	if scan != nil {
		out, newState = scan(full, readState)
	}
	if held != nil && batched {
		on3, off3 := b.Reshape(held.on, B, 1, 1), b.Reshape(held.off, B, 1, 1)
		newTails = b.Add(b.Mul(read, off3), b.Mul(newTails, on3))
		if scan != nil {
			newState = b.Add(b.Mul(readState, held.off), b.Mul(newState, held.on))
		}
	}
	if first {
		pw, _ := b.(engine.PrefixWriter)
		if pw == nil || !pw.WritePrefix(lent.conv, newTails) || scan != nil && !pw.WritePrefix(lent.state, newState) {
			panic("qwen35: a step over a stack's first rows on a backend that cannot write them")
		}
		for _, c := range caches {
			c.steps += S
		}
		return full, out
	}
	if batched {
		if ow, ok := b.(engine.OverWriter); ok && lent != nil && engine.MoveRows {
			if ow.WriteOver(lent.conv, newTails) {
				newTails = lent.conv
			}
			if scan != nil && ow.WriteOver(lent.state, newState) {
				newState = lent.state
			}
		}
		for j, c := range caches {
			c.Conv, c.State, c.steps = nil, nil, c.steps+S
			c.lent = &lentRow{b: b, conv: newTails, state: newState, row: j}
		}
		return full, out
	}
	c := caches[0]
	if split > 0 {
		c.Conv, c.State, c.steps = b.Slice(full, 1, split, split+n), state, c.steps+split
		c.Mark()
		S -= split
	}
	c.Conv, c.State, c.steps = newTails, newState, c.steps+S
	return full, out
}

// lentStack is the stack caches decoded in together last step, rows in
// caches' order; nil when they did not. With engine.RowPrefix the caches
// may be the stack's first rows.
func (c *LinearCache) lentStack(caches []*LinearCache) *lentRow {
	if c == nil || c.lent == nil {
		return nil
	}
	if rows := c.lent.conv.Shape()[0]; rows < len(caches) || (rows > len(caches) && engine.RowPrefix == 0 && !engine.RoomyRows) {
		return nil
	}
	for j, o := range caches {
		if o == nil || o.lent == nil || o.lent.row != j || o.lent.conv != c.lent.conv || o.lent.state != c.lent.state {
			return nil
		}
	}
	return c.lent
}

// output is the gated RMSNorm (norm over Dv, then silu(z) gate in f32) and
// out_proj, for S rows: ys [1, S, Hv, Dv] -> [1, S, hidden]. whole, when not
// nil, is the fused projection z was cut from: a prompt's gate is read from
// it where it lies (engine.CutSiLUMuler).
func (d *GatedDeltaNet) output(b engine.Backend, x, ys, z engine.Tensor, S int, whole engine.Tensor) engine.Tensor {
	return d.OutProj.Forward(b, d.gated(b, x, ys, z, S, whole))
}

// gated is output before the output projection: [1, S, Hv*Dv].
func (d *GatedDeltaNet) gated(b engine.Backend, x, ys, z engine.Tensor, S int, whole engine.Tensor) engine.Tensor {
	yn := b.RMSNorm(ys, d.NormW, d.Eps)
	var out engine.Tensor
	if cm, ok := b.(engine.CutSiLUMuler); ok && whole != nil && S > 1 && !d.SigmoidGate {
		out = cm.SiLUMulCut(whole, d.inRows[0], d.VHeads*d.VDim, yn) // [1, S, Hv, Dv]
	}
	if out == nil {
		if z == nil {
			z = b.Reshape(d.cut(b, whole, 1), 1, S, d.VHeads, d.VDim)
		}
		if d.SigmoidGate {
			out = b.Mul(b.Sigmoid(b.Cast(z, engine.F32)), yn)
		} else {
			out = b.Mul(b.SiLU(b.Cast(z, engine.F32)), yn) // [1, S, Hv, Dv]
		}
	}
	// Back to the activation dtype, as the reference does (precise_swiglu's
	// astype): left in f32 it made out_proj's output f32, and the residual
	// add promoted the whole stream to f32 from the first layer on.
	if rr, ok := b.(engine.RawReader); ok {
		out = b.Cast(out, rr.DTypeOf(x))
	}
	return b.Reshape(out, 1, S, d.VHeads*d.VDim)
}

// Conv applies the depthwise causal conv with the checkpoint's [C, K, 1]
// weight over convIn [1, L, C] -> [1, L-K+1, C].
func (d *GatedDeltaNet) Conv(b engine.Backend, convIn engine.Tensor) engine.Tensor {
	return b.Conv1dDepthwise(convIn, d.ConvW)
}

func sqrtf(v float32) float32 { return float32(math.Sqrt(float64(v))) }

// Lent reports whether the state is a row of a batch's stack.
func (c *LinearCache) Lent() bool { return c.lent != nil }

// MoveRow copies the tail and the state to row to of the stack they are
// lent to and lends them there (qwen.RowMover).
func (c *LinearCache) MoveRow(b engine.Backend, to int) bool {
	l := c.lent
	w, ok := b.(engine.RowWriter)
	if l == nil || !ok {
		return false
	}
	w.WriteRow(l.conv, to, b.Slice(l.conv, 0, l.row, l.row+1))
	w.WriteRow(l.state, to, b.Slice(l.state, 0, l.row, l.row+1))
	c.lent = &lentRow{b: l.b, conv: l.conv, state: l.state, row: to}
	return true
}

// CanJoin: sib is a row of a stack of rows rows, and the backend writes
// rows in place (qwen.RowJoiner).
func (c *LinearCache) CanJoin(b engine.Backend, sib qwen.LayerCache, _, rows int) bool {
	s, ok := sib.(*LinearCache)
	if !ok || s.lent == nil || c.lent != nil || c.Conv == nil || c.State == nil || s.lent.conv.Shape()[0] != rows {
		return false
	}
	_, ok = b.(engine.RowWriter)
	return ok
}

// Join writes the tail and the state into row j of sib's stack and lends
// them there (qwen.RowJoiner).
func (c *LinearCache) Join(b engine.Backend, sib qwen.LayerCache, j int) {
	l := sib.(*LinearCache).lent
	w := b.(engine.RowWriter)
	w.WriteRow(l.conv, j, c.Conv)
	w.WriteRow(l.state, j, c.State)
	c.Conv, c.State = nil, nil
	c.lent = &lentRow{b: l.b, conv: l.conv, state: l.state, row: j}
}

// refold makes the f32 copies of DtBias and NormW (dtBias32, normW32), which
// the decode and prompt kernels read, from the weights as they are now: at
// load, and after an edit or a revert replaced either. The copies it
// replaces stay pinned (a few hundred bytes a layer).
func (d *GatedDeltaNet) refold(b engine.Backend) {
	d.dtBias32, d.normW32 = b.Cast(d.DtBias, engine.F32), b.Cast(d.NormW, engine.F32)
	if sw, ok := b.(engine.Sweeper); ok {
		sw.Pin(d.dtBias32, d.normW32)
	}
}

// RowReplayed counts the token a recorded step read (qwen.RowCache).
func (c *LinearCache) RowReplayed(int) { c.steps++ }

// RowHeld keeps the state at the n tokens it read: the step kept it
// (rowsOn).
func (c *LinearCache) RowHeld(_ engine.Backend, n int) { c.steps = n }

// RowSettled: the state is the stack's row, nothing to view.
func (c *LinearCache) RowSettled(engine.BatchStepReplayer, int) {}

// RowStack is the convolution tail and state stacks the row is lent to,
// and its row there.
func (c *LinearCache) RowStack() ([]engine.Tensor, int) {
	if c.lent == nil {
		return nil, 0
	}
	return []engine.Tensor{c.lent.conv, c.lent.state}, c.lent.row
}
