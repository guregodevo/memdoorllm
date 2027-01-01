//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"
static struct ggml_tensor * memdoorllm_new4(struct ggml_context * c, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
	return ggml_new_tensor_4d(c, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
}
*/
import "C"

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"slices"
	"strconv"
	"strings"
	"unsafe"
)

// AppendValuesT appends to a value cache kept transposed, tokens innermost
// (engine.RelAttention): RelAttend multiplies by it in place, as SDPA does
// by AppendValues' cache where attention is not flash attention.
func (b *Backend) AppendValuesT(cache, x engine.Tensor) engine.Tensor {
	ta, tb := as(cache), as(x)
	if ta.dt != engine.F16 || tb.dt != engine.F16 || len(ta.shape) != 4 {
		return b.Concat(cache, x, 2)
	}
	return b.appendCache(ta, tb, 2, true)
}

// StartCache is the keys and values of a prompt's first chunk as caches in
// buffers with room, the values tokens innermost: what an append would
// make of them at the next chunk, made now, so that the chunk's own
// attention reads them in place (relAttendRows) and does not go through
// the model's operations, which write the scores, the bias and the weights
// of every query by every slot to the device once each.
func (b *Backend) StartCache(k, v engine.Tensor) (engine.Tensor, engine.Tensor) {
	tk, tv := as(k), as(v)
	if tk.dt != engine.F16 || tv.dt != engine.F16 || len(tk.shape) != 4 || len(tv.shape) != 4 {
		return k, v
	}
	b.mu.Lock()
	recording := b.rec0 != nil
	b.mu.Unlock()
	if recording {
		return k, v
	}
	return b.startCache(tk, false), b.startCache(tv, true)
}

func (b *Backend) startCache(tb *tensor, vt bool) engine.Tensor {
	shape := append([]int(nil), tb.shape...)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	grp := b.newCacheBuffer(shape, 2, vt, 0)
	if t := tb.t; tb.dt == engine.F16 && pendingInput(tb) && t != nil && t.op == C.GGML_OP_CPY && t.src[0] != nil && t.src[0]._type == C.GGML_TYPE_F32 {
		// A cast to f16 not yet computed: the copy into the cache casts
		// its f32 source itself, and the cast is not computed (finding 310).
		b.writeCacheFrom(grp, shape, t.src[0], &tensor{deps: tb.deps, via: tb.via}, 0)
	} else {
		b.writeCache(grp, tb, 0)
	}
	out := &tensor{shape: shape, dt: engine.F16, grp: grp, cacheLen: shape[2]}
	memMu.Lock()
	grp.refs++
	memMu.Unlock()
	out.t = b.cacheView(grp, shape)
	b.mu.Unlock()
	b.track(out)
	b.mu.Lock()
	return out
}

// TrimFront is the cache without its first drop tokens, copied out of its
// buffer (engine.RelAttention): the next append moves it into a buffer of
// its own, whose first token is then at the position counted here.
func (b *Backend) TrimFront(cache engine.Tensor, drop int) engine.Tensor {
	tx := as(cache)
	shape := append([]int(nil), tx.shape...)
	shape[2] -= drop
	out := b.kv8Op(tx, shape, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		t := tx.t
		if C.ggml_is_transposed(t) { // a value cache kept tokens innermost
			t = C.ggml_cont(ctx, t)
		}
		m := ne(shape)
		v := C.ggml_view_4d(ctx, t, m[0], m[1], m[2], m[3], t.nb[1], t.nb[2], t.nb[3], C.size_t(drop)*C.size_t(t.nb[1]))
		if tx.kv8() {
			return contQ8(ctx, v)
		}
		return C.ggml_cont(ctx, v)
	})
	out.off = tx.firstPos() + drop
	return out
}

// StepFloats is f(pos) as a tensor; in a recorded step, an input the step
// fills with f of each position it runs at (engine.RelAttention).
func (b *Backend) StepFloats(pos int, f func(pos int) []float32, shape ...int) engine.Tensor {
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	if rs == nil {
		return b.FromFloats(f(pos), shape...)
	}
	if rs.offs != nil {
		rs.spoil("a position input of one row in a batched step") // StepRowFloats is the batch's
		return b.FromFloats(f(pos), shape...)
	}
	if pos != rs.offset {
		rs.spoil("a position input away from the step's position")
		return b.FromFloats(f(pos), shape...)
	}
	t := b.replayInput(engine.F32, shape...)
	setFloat32(t, f(pos))
	b.mu.Lock()
	rs.floats = append(rs.floats, stepFloats{t: t, f: f})
	b.mu.Unlock()
	return t
}

// PrefillFit is the window by the device's free memory
// (engine.RelAttention), on CUDA; the CPU backend reads a prompt at the
// global window.
func (b *Backend) PrefillFit(perToken, perContext, perCached int64, tokens int) int {
	if !strings.HasPrefix(b.name, "CUDA") {
		return 0
	}
	return prefillFit(b.devFree()-perCached*int64(tokens), perToken, perContext, tokens)
}

func prefillFit(free, perToken, perContext int64, tokens int) int {
	each := perToken + perContext*int64(tokens)
	c := 64
	for c < 2048 && int64(2*c)*each <= free/2 {
		c *= 2
	}
	return c
}

// L2Clip is x*min(1, t/|x|) = t*x/max(|x|, t), and ggml's l2_norm(x, eps)
// is x/max(|x|, eps): two nodes (engine.RelAttention).
func (b *Backend) L2Clip(x engine.Tensor, threshold float32) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_scale(c, C.ggml_l2_norm(c, t, C.float(threshold)), C.float(threshold))
	})
}

// L2Unit is L2Clip without its last scale (engine.RelAttention): what
// reads it takes the threshold with a scale of its own.
func (b *Backend) L2Unit(x engine.Tensor, threshold float32) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_l2_norm(c, t, C.float(threshold))
	})
}

// routeOn is MEMDOORLLM_GGML_ROUTE=1: an MoE router's sigmoid, bias, top k
// and weights as two kernels (scripts/ggml-patches/route.py), where it took
// seven. Finding 236.
func routeOn() bool { return envvar.Getenv("MEMDOORLLM_GGML_ROUTE") == "1" }

// routeOne is MEMDOORLLM_GGML_ROUTE_ONE=1: Route's choice and weights in
// one kernel (route.py's mode 7), the weights written by the lanes that
// chose, where a second kernel read the logits and the indices again
// (finding 299).
func routeOne() bool { return envvar.Getenv("MEMDOORLLM_GGML_ROUTE_ONE") == "1" }

// Route is an MoE router's choice and weights in two kernels
// (engine.RelAttention): nil, nil on the CPU, with the flag off, on a ggml
// without the patch or with more than 1,024 experts.
func (b *Backend) Route(logits, bias engine.Tensor, k int, scale float32) (idx, weights engine.Tensor) {
	return b.route(logits, bias, k, scale, engine.RouteSigmoid)
}

// RouteScored is Route with the score of a logit named
// (engine.ScoredRouter): nil, nil on a ggml whose route.py has one score.
func (b *Backend) RouteScored(logits, bias engine.Tensor, k int, scale float32, kind int) (idx, weights engine.Tensor) {
	if !b.routeScoresPatched() {
		return nil, nil
	}
	return b.route(logits, bias, k, scale, kind)
}

var _ engine.ScoredRouter = (*Backend)(nil)

func (b *Backend) route(logits, bias engine.Tensor, k int, scale float32, kind int) (idx, weights engine.Tensor) {
	tl, tb := as(logits), as(bias)
	if len(tl.shape) != 3 || tl.shape[0] != 1 {
		return nil, nil
	}
	L, E := tl.shape[1], tl.shape[2]
	nb := 1
	for _, d := range tb.shape {
		nb *= d
	}
	if !routeOn() || !b.routePatched() || E > 1024 || k > E || nb < E {
		return nil, nil
	}
	cL, cK := C.int64_t(L), C.int64_t(k)
	if routeOne() && k <= 32 && b.routeOnePatched() {
		both := b.op(engine.I32, []int{2, L, k}, []*tensor{tl, tb}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			n := C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, cK, 2*cL)
			n.op = C.GGML_OP_TOP_K
			n.op_params[1] = 7
			n.op_params[3] = C.int32_t(kind)
			*(*C.float)(unsafe.Pointer(&n.op_params[2])) = C.float(scale)
			n.src[0] = contig(ctx, f32(ctx, tl))
			n.src[1] = contig(ctx, f32(ctx, tb))
			return n
		})
		half := func(dt engine.DType, at C.size_t) engine.Tensor {
			return b.op(dt, []int{1, L, k}, []*tensor{both}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
				v := C.ggml_view_3d(ctx, both.t, cK, cL, 1, both.t.nb[1], both.t.nb[1]*C.size_t(L), at)
				if dt == engine.F32 {
					v._type = C.GGML_TYPE_F32
				}
				return v
			})
		}
		return half(engine.I32, 0), half(engine.F32, both.t.nb[1]*C.size_t(L))
	}
	idx = b.op(engine.I32, []int{1, L, k}, []*tensor{tl, tb}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		n := C.ggml_top_k(ctx, contig(ctx, f32(ctx, tl)), C.int(k))
		n.op_params[1] = 3
		n.op_params[3] = C.int32_t(kind)
		n.src[1] = contig(ctx, f32(ctx, tb))
		return C.ggml_reshape_3d(ctx, n, cK, cL, 1)
	})
	ti := as(idx)
	weights = b.op(engine.F32, []int{1, L, k}, []*tensor{tl, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		n := C.ggml_top_k(ctx, contig(ctx, f32(ctx, tl)), C.int(k))
		n._type = C.GGML_TYPE_F32
		n.op_params[1] = 4
		n.op_params[3] = C.int32_t(kind)
		*(*C.float)(unsafe.Pointer(&n.op_params[2])) = C.float(scale)
		n.src[1] = contig(ctx, ti.t)
		return C.ggml_reshape_3d(ctx, n, cK, cL, 1)
	})
	return idx, weights
}

// convAddOn is MEMDOORLLM_GGML_CONV_ADD=1: a prompt's short convolution,
// the input added to it, the scale and the residual added after are one
// kernel (scripts/ggml-patches/conv-add.py), not a transpose, ssm_conv, an
// add, a scale and an add: five passes over the prompt's activations,
// three times a layer visit of Inkling 2 Mini (finding 240).
func convAddOn() bool { return envvar.Getenv("MEMDOORLLM_GGML_CONV_ADD") == "1" }

// ConvAdd is a prompt's short convolution with the adds and the scale
// after it as one node (engine.RelAttention); nil without the patch, with
// the flag off, or for a filter size the kernel does not have.
func (b *Backend) ConvAdd(x, w, tail, plus engine.Tensor, n int, scale float32) engine.Tensor {
	tx, tw := as(x), as(w)
	if !convAddOn() || !b.convAddPatched() || len(tx.shape) != 3 || len(tw.shape) < 2 {
		return nil
	}
	L, Cn, K := tx.shape[0]*tx.shape[1], tx.shape[2], tw.shape[1]
	if !slices.Contains([]int{2, 3, 4, 5, 7, 9, 15}, K) || n < 1 || L%n != 0 || tw.shape[0] != Cn || (tail != nil && n != L) {
		return nil
	}
	deps := []*tensor{tx, tw}
	var tt, tp *tensor
	if tail != nil {
		tt = as(tail)
		deps = append(deps, tt)
	}
	if plus != nil {
		tp = as(plus)
		deps = append(deps, tp)
	}
	return b.op(engine.F32, tx.shape, deps, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cC, cL := C.int64_t(Cn), C.int64_t(L)
		nd := C.ggml_top_k(ctx, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tx)), cC, cL), C.int(Cn))
		nd._type = C.GGML_TYPE_F32
		nd.op_params[1] = 6
		*(*C.float)(unsafe.Pointer(&nd.op_params[2])) = C.float(scale)
		nd.op_params[3] = C.int32_t(n)
		nd.src[1] = C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tw)), C.int64_t(K), cC)
		if tt != nil {
			nd.src[2] = C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tt)), cC, C.int64_t(K-1))
		}
		if tp != nil {
			nd.src[3] = C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tp)), cC, cL)
		}
		m := ne(tx.shape)
		return C.ggml_reshape_4d(ctx, nd, m[0], m[1], m[2], m[3])
	})
}

// ConvAddDyn is ConvAdd for a filter each token chooses per head
// (engine.RelAttention): static [H, D, K] and dyn [1, L, H*K], taps newest
// first, one row of L tokens. The static taps are put in the kernel's
// order, oldest first, once.
func (b *Backend) ConvAddDyn(x, static, dyn, tail engine.Tensor, scale float32) engine.Tensor {
	tx, ts, td := as(x), as(static), as(dyn)
	if !convAddOn() || !b.convAddDynPatched() || len(tx.shape) != 3 || len(ts.shape) != 3 {
		return nil
	}
	L, Cn := tx.shape[0]*tx.shape[1], tx.shape[2]
	H, D, K := ts.shape[0], ts.shape[1], ts.shape[2]
	if !slices.Contains([]int{2, 3, 4, 5, 7, 9, 15}, K) || H*D != Cn || numel(td.shape) != L*H*K {
		return nil
	}
	w := b.madeOf(ts, "taps oldest first", func(v []float32) ([]float32, []int) {
		out := make([]float32, len(v))
		for c := 0; c < Cn; c++ {
			for k := 0; k < K; k++ {
				out[c*K+k] = v[c*K+K-1-k]
			}
		}
		return out, []int{Cn, K}
	})
	if w == nil {
		return nil
	}
	deps := []*tensor{tx, w, td}
	var tt *tensor
	if tail != nil {
		tt = as(tail)
		deps = append(deps, tt)
	}
	return b.op(engine.F32, tx.shape, deps, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cC, cL := C.int64_t(Cn), C.int64_t(L)
		nd := C.ggml_top_k(ctx, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tx)), cC, cL), C.int(Cn))
		nd._type = C.GGML_TYPE_F32
		nd.op_params[1] = 6
		*(*C.float)(unsafe.Pointer(&nd.op_params[2])) = C.float(scale)
		nd.op_params[3] = C.int32_t(L)
		nd.src[1] = C.ggml_reshape_2d(ctx, w.t, C.int64_t(K), cC)
		if tt != nil {
			nd.src[2] = C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tt)), cC, C.int64_t(K-1))
		}
		nd.src[4] = C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, td)), C.int64_t(K), C.int64_t(H), cL)
		m := ne(tx.shape)
		return C.ggml_reshape_4d(ctx, nd, m[0], m[1], m[2], m[3])
	})
}

// RouteWeights is the chosen experts' scores over their sum, scaled
// (engine.RelAttention).
func (b *Backend) RouteWeights(scores, idx engine.Tensor, scale float32) engine.Tensor {
	ts, ti := as(scores), as(idx)
	L, E, K := ts.shape[1], ts.shape[2], ti.shape[2]
	return b.op(engine.F32, []int{1, L, K}, []*tensor{ts, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cL, cK := C.int64_t(L), C.int64_t(K)
		rows := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, ts)), 1, C.int64_t(E), cL)
		w := C.ggml_reshape_2d(ctx, C.ggml_get_rows(ctx, rows, C.ggml_reshape_2d(ctx, contig(ctx, ti.t), cK, cL)), cK, cL)
		w = C.ggml_scale(ctx, C.ggml_div(ctx, w, C.ggml_sum_rows(ctx, w)), C.float(scale))
		return C.ggml_reshape_3d(ctx, w, cK, cL, 1)
	})
}

// CappedSwiGLU is the experts' activation on both halves at once
// (engine.RelAttention): one multiply by the two caps' inverses, one tanh
// and one sigmoid over gate and up together, then the halves multiplied
// as views of those.
func (b *Backend) CappedSwiGLU(gu engine.Tensor, gateCap, upCap float32) engine.Tensor {
	situ := envvar.Getenv("MEMDOORLLM_GGML_SITU") != "0"
	tg := as(gu)
	L, K, I := tg.shape[1], tg.shape[2], tg.shape[4]/2
	key := [3]float32{float32(I), gateCap, upCap}
	b.mu.Lock()
	caps := b.caps[key]
	b.mu.Unlock()
	if caps == nil {
		v := make([]float32, 2*I)
		for i := 0; i < I; i++ {
			v[i], v[I+i] = 1/gateCap, 1/upCap
		}
		caps = b.kept(as(b.FromFloats(v, 2*I)))
		b.mu.Lock()
		if b.caps == nil {
			b.caps = map[[3]float32]*tensor{}
		}
		b.caps[key] = caps
		b.mu.Unlock()
	}
	return b.op(engine.F32, []int{1, L, K, 1, I}, []*tensor{tg, caps}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cI, cK := C.int64_t(I), C.int64_t(K*L)
		g := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tg)), 2*cI, cK)
		if situ {
			// llama.cpp's situ, node for node (src/llama-graph.cpp,
			// LLM_FFN_SITU), each cap's outer factor 1 as it stays in the
			// route weights: ggml-cuda fuses the ten nodes into one kernel
			// that reads each half once (ggml_cuda_try_fuse_situ). A prompt
			// of 4,039 tokens: 760.3 -> 689.9 ms on the GPU (finding 173).
			// MEMDOORLLM_GGML_SITU=0: the five ops of before.
			gate := C.ggml_view_2d(ctx, g, cI, cK, g.nb[1], 0)
			up := C.ggml_view_2d(ctx, g, cI, cK, g.nb[1], C.size_t(I)*C.size_t(g.nb[0]))
			act := C.ggml_scale(ctx, C.ggml_tanh(ctx, C.ggml_scale(ctx, gate, C.float(1/gateCap))), 1)
			act = C.ggml_mul(ctx, act, C.ggml_sigmoid(ctx, gate))
			act = C.ggml_mul(ctx, act, C.ggml_scale(ctx, C.ggml_tanh(ctx, C.ggml_scale(ctx, up, C.float(1/upCap))), 1))
			return C.ggml_reshape_4d(ctx, act, cI, 1, C.int64_t(K), C.int64_t(L))
		}
		t := C.ggml_tanh(ctx, C.ggml_mul(ctx, g, caps.t))
		s := C.ggml_sigmoid(ctx, g)
		half := C.size_t(I) * C.size_t(t.nb[0])
		act := C.ggml_mul(ctx, C.ggml_view_2d(ctx, t, cI, cK, t.nb[1], 0), C.ggml_view_2d(ctx, t, cI, cK, t.nb[1], half))
		act = C.ggml_mul(ctx, act, C.ggml_view_2d(ctx, s, cI, cK, s.nb[1], 0))
		return C.ggml_reshape_4d(ctx, act, cI, 1, C.int64_t(K), C.int64_t(L))
	})
}

// PairRows marks a stack of experts not yet repacked: its repack puts the
// even output rows first, then the odd ones (engine.RelAttention).
func (b *Backend) PairRows(w engine.Tensor) bool {
	tw := as(w)
	if tw.q4 != nil || len(tw.shape) != 3 || tw.shape[1]%2 != 0 {
		return false
	}
	tw.pairRows = true
	return true
}

// RMS is RMSNorm with no weight (engine.RelAttention).
func (b *Backend) RMS(x engine.Tensor, eps float32) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_rms_norm(c, t, C.float(eps))
	})
}

// zeroSinks is a sink logit of zero for each of H heads.
func (b *Backend) zeroSinks(H int) *tensor {
	b.mu.Lock()
	z := b.zeros[H]
	b.mu.Unlock()
	if z == nil {
		z = b.kept(as(b.FromFloats(make([]float32, H), H)))
		b.mu.Lock()
		if b.zeros == nil {
			b.zeros = map[int]*tensor{}
		}
		b.zeros[H] = z
		b.mu.Unlock()
	}
	return z
}

// minusOnesRow is a row of n -1s, kept.
func (b *Backend) minusOnesRow(n int) *tensor {
	b.mu.Lock()
	m := b.minusOnes[n]
	b.mu.Unlock()
	if m == nil {
		v := make([]float32, n)
		for i := range v {
			v[i] = -1
		}
		m = b.kept(as(b.FromFloats(v, 1, n)))
		b.mu.Lock()
		if b.minusOnes == nil {
			b.minusOnes = map[int]*tensor{}
		}
		b.minusOnes[n] = m
		b.mu.Unlock()
	}
	return m
}

// relSinkRow is MEMDOORLLM_GGML_REL_SINKROW, on unless 0: relFlashParts
// takes each query's sink logit out of its bias in the product that makes
// the bias, as one more row (the sink against -1), not in a pass of its own
// over the bias.
func relSinkRow() bool { return envvar.Getenv("MEMDOORLLM_GGML_REL_SINKROW") != "0" }

// zeroRows is B zeros, I32, kept: a gather by them takes its source's
// first row B times.
func (b *Backend) zeroRows(B int) *tensor {
	b.mu.Lock()
	z := b.zeroIdx[B]
	b.mu.Unlock()
	if z == nil {
		z = b.kept(as(b.FromInt32(make([]int32, B), B)))
		b.mu.Lock()
		if b.zeroIdx == nil {
			b.zeroIdx = map[int]*tensor{}
		}
		b.zeroIdx[B] = z
		b.mu.Unlock()
	}
	return z
}

// relInputsFor is the distances and the mask of a query at pos over the n
// cache slots from base: inputs of the step being recorded when the caches are its
// padded views, tensors made for this call otherwise.
func (b *Backend) relInputsFor(replay bool, pos, window, extent, base, n int) (idx, hidden *tensor) {
	if replay {
		key := [4]int{window, extent, base, n}
		b.mu.Lock()
		rs := b.rec0
		in := rs.rel[key]
		b.mu.Unlock()
		if in != nil {
			return in.idx, in.hidden
		}
		in = &relInputs{idx: b.replayInput(engine.I32, 1, n), hidden: b.replayInput(engine.F32, 1, n)}
		i, h := relMask(rs.offset, window, extent, base, n)
		setInt32(in.idx, i)
		setFloat32(in.hidden, h)
		b.mu.Lock()
		if rs.rel == nil {
			rs.rel = map[[4]int]*relInputs{}
		}
		rs.rel[key] = in
		rs.limit = min(rs.limit, base+n)
		b.mu.Unlock()
		return in.idx, in.hidden
	}
	i, h := relMask(pos, window, extent, base, n)
	return as(b.FromInt32(i, 1, n)), as(b.FromFloats(h, 1, n))
}

// RelAttend is Inkling 2's attention for one query (engine.RelAttention),
// on the nodes llama.cpp's graph of the model uses: the bias table is
// gathered by distance with one get_rows over the cache slots, the scores
// are k·q plus that bias, the sink logit joins the softmax as one more
// column, and the values are read transposed in place. The caches are read
// padded to the bucket a recorded step reads them at, the slots past the
// query masked: the graph is the same for every position in the bucket.
func (b *Backend) RelAttend(q, k, v, rel, relProj, sinks engine.Tensor, pos, window int, scale, relScale float32) engine.Tensor {
	tq, tk, tv, tr, tsk := as(q), as(k), as(v), as(rel), as(sinks)
	// relProj [d_rel, R+1] as ggml_mul_mat's first operand, [R+1, d_rel]:
	// made once of a weight, else copied in the graph.
	tp := as(relProj)
	dr, R1 := tp.shape[0], tp.shape[1]
	proj := b.madeOf(tp, fmt.Sprintf("T*%g", relScale), func(v []float32) ([]float32, []int) {
		out := make([]float32, len(v))
		for k := 0; k < dr; k++ {
			for n := 0; n < R1; n++ {
				out[n*dr+k] = v[k*R1+n] * relScale
			}
		}
		return out, []int{R1, dr}
	})
	H, D := tq.shape[1], tq.shape[3]
	G, S := tk.shape[1], tk.shape[2]
	extent := tp.shape[1] - 1
	if tq.shape[2] > 1 {
		return b.relAttendRows(tq, tk, tv, tr, tp, proj, tsk, pos, window, scale, relScale, false)
	}
	replay := tk.replay && tv.replay
	// The keys' and the values' buffers are sized apart, from the memory
	// free when each was made (reservedSpare): a recorded step reads no
	// further than the shorter of the two. Read to the keys' bucket, the
	// values' view ran past its buffer (an abort at 11,008 tokens of a
	// reply, RTX 5000 Ada, 2026-11-27).
	n := min(S, tv.shape[2])
	if replay {
		b.mu.Lock()
		rs := b.rec0
		b.mu.Unlock()
		if rs == nil || rs.offs != nil {
			return nil
		}
		if pos != rs.offset {
			rs.spoil("attention away from the step's position")
			return nil
		}
	} else {
		if S+tk.firstPos() != pos+1 {
			return nil
		}
		if n = tk.replayPad(tv); n <= S {
			return nil
		}
	}
	if tk.grp == nil || tv.grp == nil || tk.grp.base == nil || tv.grp.base == nil || !tv.grp.vt || tk.grp.vt || tk.grp.off != tv.grp.off {
		return nil
	}
	// A sliding layer reads the slots its window reaches from here to the
	// end of the bucket, not the whole cache: a recorded step runs at this
	// position and the ones after it. base is the first position read,
	// slot the cache's slot that holds it (a cache cut at its front,
	// TrimFront, starts past position 0).
	off := tk.grp.off
	base := off
	if window > 0 {
		base = max(off, pos-(window-1))
	}
	slot := base - off
	n -= slot
	idx, hidden := b.relInputsFor(replay, pos, window, extent, base, n)
	zero := b.zeroSinks(H)
	per := H / G
	shape := []int{1, H, 1, D}
	return b.op(engine.F32, shape, []*tensor{tq, tk, tv, tr, tp, proj, tsk, idx, hidden, zero}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cn, cH, cG, cper, cD := C.int64_t(n), C.int64_t(H), C.int64_t(G), C.int64_t(per), C.int64_t(D)
		// The slots base.. of the caches, where they are: the keys
		// ne (D, n, G), the values kept tokens innermost ne (n, D, G).
		kb, vb := tk.grp.base, tv.grp.base
		kk := C.ggml_view_4d(ctx, kb, cD, cn, cG, 1, kb.nb[1], kb.nb[2], kb.nb[3], C.size_t(slot)*C.size_t(kb.nb[1]))
		C.ggml_backend_view_init(kk)
		vT := C.ggml_view_4d(ctx, vb, cn, cD, cG, 1, vb.nb[1], vb.nb[2], vb.nb[3], C.size_t(slot)*C.size_t(vb.nb[0]))
		C.ggml_backend_view_init(vT)
		if envvar.Getenv("MEMDOORLLM_GGML_REL_F32") == "1" {
			// For tests: the CPU's f16 matmul rounds the query to f16 too,
			// which a tiny model of random weights turns into another reply.
			kk = C.ggml_cast(ctx, C.ggml_cont(ctx, kk), C.GGML_TYPE_F32)
			vT = C.ggml_cast(ctx, C.ggml_cont(ctx, vT), C.GGML_TYPE_F32)
		}
		// The bias of each head at each distance, ne (H, extent+1), then of
		// each head for each slot: rows of that table by the slot's distance.
		var pT *C.struct_ggml_tensor
		if proj != nil {
			pT = proj.t
		} else {
			pT = C.ggml_scale(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tp))), C.float(relScale))
		}
		rows := C.ggml_mul_mat(ctx, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(dr), cH), pT)
		// The sink logit t joins each head's softmax: exp(s - t)/(1 + sum
		// exp(s - t)) is exp(s)/(exp(t) + sum exp(s)), so t leaves the
		// table and the softmax takes a sink of zero, as llama.cpp does.
		rows = C.ggml_sub(ctx, rows, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), cH, 1))
		bias := C.ggml_get_rows(ctx, C.ggml_reshape_3d(ctx, rows, cH, C.int64_t(extent+1), 1), C.ggml_reshape_2d(ctx, idx.t, cn, 1)) // ne (H, n, 1)
		bias = C.ggml_cont(ctx, C.ggml_permute(ctx, bias, 2, 0, 1, 3))                                                               // ne (n, 1, H)
		// The scores of head g*per+p are key head g against the query.
		qq := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tq)), cD, cper, cG)
		kq := C.ggml_reshape_3d(ctx, C.ggml_mul_mat(ctx, kk, qq), cn, 1, cH) // ne (n, per, G) -> (n, 1, H)
		scores := C.ggml_add(ctx, C.ggml_scale(ctx, kq, C.float(scale)), bias)
		p := C.ggml_soft_max_ext(ctx, scores, hidden.t, 1, 0) // ne (n, 1, H)
		C.ggml_soft_max_add_sinks(p, zero.t)
		out := C.ggml_mul_mat(ctx, vT, C.ggml_reshape_3d(ctx, p, cn, cper, cG)) // ne (D, per, G)
		return C.ggml_reshape_4d(ctx, out, cD, 1, cH, 1)
	})
}

// relPieceBytes bounds what a chunk's attention holds at its peak: the
// queries are taken in pieces that keep it under this.
const relPieceBytes = 512 << 20

// relSlidingPiece is how many queries of a chunk a sliding layer takes at a
// time: each piece reads the slots its own queries' windows reach, window-1
// before its first query and its own. A whole chunk of 1,024 queries reads
// 2,047 slots for each, half of them masked; pieces of 128 read 1,151. A
// 3.2k-token prompt read at 868, 956 and 1,006 tok/s in pieces of 512, 256
// and 128 (RTX 5000 Ada, 2026-11-27).
const relSlidingPiece = 128

// relRows are the inputs of one piece of a chunk's attention, kept for the
// forward pass that made them: every layer of a kind reads the same.
type relRows struct {
	idx, hidden *tensor
}

// HoldRelPass makes the attentions that follow one forward pass, whatever
// their positions, until it is called with false: a forward of several
// conversations, each at its own position (inkling2.Model.PrefillRows).
// Named by position, each conversation's attention began a pass, and each
// pass flushed the graph to free the one before: a flush a conversation, a
// layer, and the allocator out of free blocks at 8 conversations.
func (b *Backend) HoldRelPass(on bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if !on {
		b.relPassHeld = [2]int{}
		return
	}
	b.relPassHolds++
	b.relPassHeld = [2]int{-1, b.relPassHolds}
}

// relRowsFor is, for the ql queries at qpos.. over the n cache slots that
// hold positions base..base+n-1: each slot's bias row for each query (its
// distance, extent from there on), I32 [ql, n], and the mask [ql, n] (-inf
// where the query does not see the slot). pass names
// the forward pass, its position and length: the inputs of the pass before
// are freed when another begins.
func (b *Backend) relRowsFor(pass [2]int, qpos, ql, window, extent, base, n int) (idx, hidden *tensor) {
	key := [6]int{qpos, ql, window, extent, base, n}
	b.mu.Lock()
	if b.relPassHeld != ([2]int{}) {
		pass = b.relPassHeld
	}
	var old map[[6]int]*relRows
	if b.relPass != pass {
		old, b.relRows, b.relPass = b.relRows, map[[6]int]*relRows{}, pass
	}
	in := b.relRows[key]
	b.mu.Unlock()
	if len(old) > 0 {
		b.flush() // the pass before may still be computing with them
		for _, o := range old {
			o.idx.free()
			o.hidden.free()
		}
	}
	if in != nil {
		return in.idx, in.hidden
	}
	iv, hv := make([]int32, ql*n), make([]float32, ql*n)
	ninf := float32(math.Inf(-1))
	for i := 0; i < ql; i++ {
		for j := 0; j < n; j++ {
			d := qpos + i - (base + j)
			iv[i*n+j] = int32(extent)
			switch {
			case d < 0 || (window > 0 && d >= window):
				hv[i*n+j] = ninf
			case d < extent:
				iv[i*n+j] = int32(d)
			}
		}
	}
	in = &relRows{idx: b.kept(as(b.FromInt32(iv, ql, n))), hidden: b.kept(as(b.FromFloats(hv, ql, n)))}
	b.mu.Lock()
	b.relRows[key] = in
	b.mu.Unlock()
	return in.idx, in.hidden
}

// relAttendRows is RelAttend for a chunk of L queries at pos.., the keys
// and values read in place from their caches. The queries are taken in
// pieces: on a sliding layer each piece reads the slots its windows reach;
// on a full one each reads every slot, and the pieces bound the tensors of
// slots by queries by heads the attention goes through (the gathered bias,
// the scores, the weights), which are the graph's to reuse inside one
// operation. Nil when the caches are not buffers it can read in place (the
// first chunk of a prompt), which the model's own operations compute.
func (b *Backend) relAttendRows(tq, tk, tv, tr, tp, proj, tsk *tensor, pos, window int, scale, relScale float32, tokens bool) engine.Tensor {
	H, L, D := tq.shape[1], tq.shape[2], tq.shape[3]
	if tokens {
		H, L = tq.shape[2], tq.shape[1]
	}
	G, S := tk.shape[1], tk.shape[2]
	dr, extent := tp.shape[0], tp.shape[1]-1
	if tk.replay || tv.replay || tk.grp == nil || tv.grp == nil || tk.grp.base == nil || tv.grp.base == nil ||
		tk.grp.vt || !tv.grp.vt || tk.cacheLen != S || tv.cacheLen != S || tk.grp.off != tv.grp.off || S+tk.grp.off != pos+L {
		return nil
	}
	// A cache cut at its front (TrimFront) holds the positions from off.
	off := tk.grp.off
	if (window == 0 && off != 0) || (window > 0 && off > max(0, pos-(window-1))) {
		return nil
	}
	per := H / G
	// Five tensors of slots by queries by heads floats are alive at the
	// peak: a piece is the queries that keep them under relPieceBytes.
	piece := max(16, min(L, relPieceBytes/(5*4*H*S)))
	if window > 0 {
		piece = min(piece, relSlidingPiece)
	}
	if v, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_REL_PIECE")); err == nil && v > 0 {
		piece = v // for measuring, and for tests
	}
	type part struct {
		l0, ql, base, n int
		idx, hidden     *tensor
	}
	var parts []part
	inputs := []*tensor{tq, tk, tv, tr, tp, proj, tsk}
	f32read := envvar.Getenv("MEMDOORLLM_GGML_REL_F32") == "1"
	// The kernel copies keys and values 16 bytes at a time: rows that start
	// on 16 bytes, else the pieces (a node it refused would go to the CPU).
	kb, vb := tk.grp.base, tv.grp.base
	one := relOne() && D == 128 && b.relOnePatched() && relFlash(f32read, kb, vb) &&
		kb.nb[1]%16 == 0 && kb.nb[2]%16 == 0 && vb.nb[1]%16 == 0 && vb.nb[2]%16 == 0
	for l0 := 0; l0 < L && !one; l0 += piece {
		pt := part{l0: l0, ql: min(piece, L-l0)}
		end := pos + l0 + pt.ql // one past the piece's last query
		pt.base = off
		if window > 0 {
			pt.base = max(off, pos+l0-(window-1))
		}
		pt.n = end - pt.base
		pt.idx, pt.hidden = b.relRowsFor([2]int{pos, L}, pos+l0, pt.ql, window, extent, pt.base, pt.n)
		parts = append(parts, pt)
		inputs = append(inputs, pt.idx, pt.hidden)
	}
	outShape := []int{1, H, L, D}
	if tokens {
		if !relFlash(f32read, tk.grp.base, tv.grp.base) || !(b.cpu || D == 64 || D == 128) {
			return nil
		}
		outShape = []int{1, L, H * D}
	}
	zero := b.zeroSinks(H)
	inputs = append(inputs, zero)
	var minus *tensor
	if relSinkRow() {
		minus = b.minusOnesRow(extent + 1)
		inputs = append(inputs, minus)
	}
	return b.op(engine.F32, outShape, inputs, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cL, cH, cG, cD, cper := C.int64_t(L), C.int64_t(H), C.int64_t(G), C.int64_t(D), C.int64_t(per)
		kb, vb := tk.grp.base, tv.grp.base
		var pT *C.struct_ggml_tensor
		if proj != nil {
			pT = proj.t
		} else {
			pT = C.ggml_scale(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tp))), C.float(relScale))
		}
		if one {
			var m *C.struct_ggml_tensor
			if minus != nil {
				m = minus.t
			}
			// The views begin at the cache's first slot, aligned; the kernel
			// skips the keys a window hides.
			n := pos + L - off
			if tokens {
				q := C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tq)), cD, cH, cL), 0, 2, 1, 3)
				out := relFlashOne(ctx, q, tr, tsk, pT, m, kb, vb, zero.t, off, off, n, pos, window, H, L, D, G, dr, extent, scale)
				return C.ggml_reshape_3d(ctx, out, cD*cH, cL, 1)
			}
			q := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tq)), cD, cL, cH)
			out := relFlashOne(ctx, q, tr, tsk, pT, m, kb, vb, zero.t, off, off, n, pos, window, H, L, D, G, dr, extent, scale)
			return C.ggml_reshape_4d(ctx, C.ggml_cont(ctx, C.ggml_permute(ctx, out, 0, 2, 1, 3)), cD, cL, cH, 1)
		}
		if relFlash(f32read, kb, vb) && (b.cpu || D == 64 || D == 128) {
			fp := make([]flashPart, len(parts))
			for i, pt := range parts {
				fp[i] = flashPart{pt.l0, pt.ql, pt.base, pt.n, pt.idx.t, pt.hidden.t}
			}
			var m *C.struct_ggml_tensor
			if minus != nil {
				m = minus.t
			}
			if tokens {
				// The queries read where they are, ne (D, L, H) through a
				// permuted view; ggml's flash attention writes the heads of
				// each token together, the projection's order.
				q := C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tq)), cD, cH, cL), 0, 2, 1, 3)
				out := relFlashParts(ctx, q, tr, tsk, pT, m, kb, vb, zero.t, fp, off, H, L, D, G, dr, extent, scale)
				return C.ggml_reshape_3d(ctx, contig(ctx, out), cD*cH, cL, 1)
			}
			q := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tq)), cD, cL, cH)
			out := relFlashParts(ctx, q, tr, tsk, pT, m, kb, vb, zero.t, fp, off, H, L, D, G, dr, extent, scale)
			return C.ggml_reshape_4d(ctx, C.ggml_cont(ctx, C.ggml_permute(ctx, out, 0, 2, 1, 3)), cD, cL, cH, 1)
		}
		// Each head's bias at each distance for each query, ne (H, L,
		// extent+1), turned to (H, extent+1, L).
		rows := C.ggml_mul_mat(ctx, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(dr), cH*cL), pT)
		// Less each query's sink logit, which the softmax then takes as a
		// sink of zero (RelAttend).
		rows = C.ggml_sub(ctx, rows, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), cH*cL, 1))
		rows = C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, rows, cH, cL, C.int64_t(extent+1)), 0, 2, 1, 3))
		// The queries with the scale in them: one pass over the scores less.
		q4 := C.ggml_reshape_4d(ctx, C.ggml_scale(ctx, contig(ctx, f32(ctx, tq)), C.float(scale)), cD, cL, cper, cG)
		var out *C.struct_ggml_tensor
		for _, pt := range parts {
			cn, ql, o := C.int64_t(pt.n), C.int64_t(pt.ql), C.size_t(pt.l0)
			// The slots base.. of the caches, where they are: the keys
			// ne (D, n, G), the values kept tokens innermost ne (n, D, G).
			kk := C.ggml_view_4d(ctx, kb, cD, cn, cG, 1, kb.nb[1], kb.nb[2], kb.nb[3], C.size_t(pt.base-off)*C.size_t(kb.nb[1]))
			C.ggml_backend_view_init(kk)
			vT := C.ggml_view_4d(ctx, vb, cn, cD, cG, 1, vb.nb[1], vb.nb[2], vb.nb[3], C.size_t(pt.base-off)*C.size_t(vb.nb[0]))
			C.ggml_backend_view_init(vT)
			if f32read {
				kk = C.ggml_cast(ctx, C.ggml_cont(ctx, kk), C.GGML_TYPE_F32)
				vT = C.ggml_cast(ctx, C.ggml_cont(ctx, vT), C.GGML_TYPE_F32)
			}
			rp := C.ggml_view_3d(ctx, rows, cH, C.int64_t(extent+1), ql, rows.nb[1], rows.nb[2], o*C.size_t(rows.nb[2]))
			bias := C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_get_rows(ctx, rp, pt.idx.t), 2, 0, 1, 3)) // ne (n, ql, H)
			qp := C.ggml_view_4d(ctx, q4, cD, ql, cper, cG, q4.nb[1], q4.nb[2], q4.nb[3], o*C.size_t(q4.nb[1]))
			qp = C.ggml_reshape_3d(ctx, contig(ctx, qp), cD, ql*cper, cG)
			scores := C.ggml_add(ctx, C.ggml_reshape_3d(ctx, C.ggml_mul_mat(ctx, kk, qp), cn, ql, cH), bias)
			p := C.ggml_soft_max_ext(ctx, scores, pt.hidden.t, 1, 0)
			C.ggml_soft_max_add_sinks(p, zero.t)
			op := C.ggml_reshape_4d(ctx, C.ggml_mul_mat(ctx, vT, C.ggml_reshape_3d(ctx, p, cn, ql*cper, cG)), cD, ql, cper, cG)
			if out == nil {
				out = op
			} else {
				out = C.ggml_concat(ctx, out, op, 1)
			}
		}
		return C.ggml_reshape_4d(ctx, out, cD, cL, cH, 1)
	})
}

// DepthMix is the mix of the states for each query (engine.RelAttention),
// as llama.cpp builds it: the scores are one matmul against the queries,
// the softmax takes the scale, and the states are copied transposed once
// for the product with the weights. With shortDots every length takes the
// chunk's way, its scores a matmul with the states as rows and its product
// laneDot once per query, so that a token's mix is the same alone, in a
// batch and in a prompt.
func (b *Backend) DepthMix(stack, queryT engine.Tensor) engine.Tensor {
	ts := as(stack)
	S, D := ts.shape[2], ts.shape[3]
	tq := as(queryT)
	q := b.transposedWeight(tq) // [Q, D]
	Q := tq.shape[1]
	if L := ts.shape[1]; L > 1 || shortDots() {
		// A chunk: the scores of every token's states in one matmul, the
		// states as its columns; the product with the weights a batch.
		return b.op(engine.F32, []int{1, L, Q, D}, []*tensor{ts, tq, q}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			cD, cS, cL, cQ := C.int64_t(D), C.int64_t(S), C.int64_t(L), C.int64_t(Q)
			st := contig(ctx, f32(ctx, ts))
			var scores *C.struct_ggml_tensor // ne (S, Q, L)
			if shortDots() {
				// The states as the rows and the queries as the columns: each
				// score is one state's dot with a query, the same kernel
				// whatever the tokens (mul_mat_vec_f on a GPU, for up to 8
				// queries). The states as the columns took a kernel by their
				// number: a token alone and in a chunk of 4 rounded apart on
				// the CPU (4 queries), and cuBLAS's TF32 on a GPU.
				scores = C.ggml_mul_mat(ctx, C.ggml_reshape_2d(ctx, st, cD, cS*cL), transposed(ctx, tq, q)) // ne (S*L, Q)
				if Q == 1 {
					scores = C.ggml_reshape_3d(ctx, scores, cS, 1, cL)
				} else {
					scores = C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, scores, cS, cL, cQ), 0, 2, 1, 3))
				}
			} else {
				scores = C.ggml_mul_mat(ctx, transposed(ctx, tq, q), C.ggml_reshape_2d(ctx, st, cD, cS*cL)) // ne (Q, S*L)
				if Q == 1 {
					scores = C.ggml_reshape_3d(ctx, scores, cS, 1, cL)
				} else {
					scores = C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, scores, cQ, cS, cL), 1, 0, 2, 3))
				}
			}
			p := C.ggml_soft_max_ext(ctx, scores, nil, C.float(1/math.Sqrt(float64(D))), 0) // ne (S, Q, L)
			if shortDots() {
				st3 := C.ggml_reshape_3d(ctx, st, cD, cS, cL)
				var out *C.struct_ggml_tensor // ne (D, Q, L)
				for i := 0; i < Q; i++ {
					var pq *C.struct_ggml_tensor // query i's weights, ne (1, S, L)
					if Q == 1 {
						pq = C.ggml_reshape_3d(ctx, p, 1, cS, cL)
					} else {
						pq = C.ggml_cont(ctx, C.ggml_view_3d(ctx, p, 1, cS, cL, p.nb[0], p.nb[2], C.size_t(i)*p.nb[1]))
					}
					o := laneDot(ctx, st3, pq)
					if out == nil {
						out = o
					} else {
						out = C.ggml_concat(ctx, out, o, 1)
					}
				}
				return C.ggml_reshape_4d(ctx, out, cD, cQ, cL, 1)
			}
			stT := C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, st, cD, cS, cL), 1, 0, 2, 3)) // ne (S, D, L)
			return C.ggml_reshape_4d(ctx, C.ggml_mul_mat(ctx, stT, p), cD, cQ, cL, 1)
		})
	}
	return b.op(engine.F32, []int{1, 1, Q, D}, []*tensor{ts, tq, q}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		st := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, ts)), C.int64_t(D), C.int64_t(S))
		p := C.ggml_soft_max_ext(ctx, C.ggml_mul_mat(ctx, st, transposed(ctx, tq, q)), nil, C.float(1/math.Sqrt(float64(D))), 0) // ne (S, Q)
		out := C.ggml_mul_mat(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, st)), p)                                               // ne (D, Q)
		return C.ggml_reshape_4d(ctx, out, C.int64_t(D), C.int64_t(Q), 1, 1)
	})
}

// depthMixRows is GGML_CUDA_DEPTH_MIX_MAX_ROWS in ggml b13070: the most
// blocks ggml-cuda's fused depth mix takes.
const depthMixRows = 16

// DepthMixRMS is llama.cpp's depth mix, node for node (src/models/inkling2.cpp,
// mix): RMS_NORM, CONCAT, [REPEAT], MUL_MAT, SOFT_MAX, TRANSPOSE, CONT,
// MUL_MAT, which ggml-cuda runs as one kernel a query and token
// (ggml_cuda_try_fuse_depth_mix) with x's norm inside it. CUDA only, for 1 to
// 16 blocks; MEMDOORLLM_GGML_DEPTH_MIX=0 leaves it to DepthMix.
func (b *Backend) DepthMixRMS(blocks, x engine.Tensor, eps float32, queryT engine.Tensor) engine.Tensor {
	tb, tx, tq := as(blocks), as(x), as(queryT)
	B := tb.shape[2]
	if b.cpu || B < 1 || B > depthMixRows || envvar.Getenv("MEMDOORLLM_GGML_DEPTH_MIX") == "0" {
		return nil
	}
	q := b.transposedWeight(tq)
	if q == nil {
		return nil
	}
	L, D, Q := tb.shape[1], tb.shape[3], tq.shape[1]
	return b.op(engine.F32, []int{1, L, Q, D}, []*tensor{tb, tx, tq, q}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cD, cB, cL, cQ := C.int64_t(D), C.int64_t(B), C.int64_t(L), C.int64_t(Q)
		stack := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tb)), cD, cB, cL)
		norm := C.ggml_rms_norm(ctx, C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), cD, 1, cL), C.float(eps))
		states := C.ggml_concat(ctx, stack, norm, 1) // ne (D, B+1, L)
		queries := q.t                               // ne (D, Q)
		if L > 1 {
			queries = C.ggml_repeat(ctx, queries, C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F32, cD, cQ, cL))
		}
		scores := C.ggml_soft_max_ext(ctx, C.ggml_mul_mat(ctx, states, queries), nil, C.float(1/math.Sqrt(float64(D))), 0) // ne (B+1, Q, L)
		out := C.ggml_mul_mat(ctx, scores, C.ggml_cont(ctx, C.ggml_transpose(ctx, states)))                                // ne (Q, D, L)
		if Q > 1 {
			out = C.ggml_cont(ctx, C.ggml_permute(ctx, out, 1, 0, 2, 3))
		}
		return C.ggml_reshape_4d(ctx, out, cD, cQ, cL, 1)
	})
}

// moeReduce is MEMDOORLLM_GGML_MOE_REDUCE=1: WeightedSum, with shortDots,
// adds the products one row after another, in llama.cpp's node order for a
// mixture of experts' sum (build_moe_ffn), which ggml-cuda runs as one
// kernel (moe_weighted_reduction_f32), not 8.
func moeReduce() bool { return envvar.Getenv("MEMDOORLLM_GGML_MOE_REDUCE") == "1" }

// moeReduceMax is MOE_WEIGHTED_REDUCTION_MAX_EXPERTS in ggml b13070: the
// most rows ggml-cuda's fused sum takes.
const moeReduceMax = 15

// rowChain is the sum over the rows of prod ne (D, K, L), ne (D, L): row 0
// plus row 1, plus row 2, and so on, each a view of prod.
func rowChain(ctx *C.struct_ggml_context, prod *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	row := func(k int) *C.struct_ggml_tensor {
		return C.ggml_view_2d(ctx, prod, prod.ne[0], prod.ne[2], prod.nb[2], C.size_t(k)*prod.nb[1])
	}
	sum := C.ggml_add(ctx, row(0), row(1))
	for k := 2; k < int(prod.ne[1]); k++ {
		sum = C.ggml_add(ctx, sum, row(k))
	}
	return sum
}

// expertSum is MEMDOORLLM_GGML_EXPERT_SUM=1: a mixture's experts summed by
// ExpertSum, the products and their rows added in turn (rowChain), which
// ggml-cuda runs as one kernel, not as a mean over the experts' axis: the
// products copied transposed and each token's K values reduced (Nemotron 3.5
// Lightning on an RTX 3090: 52 of a 1,100-token prompt's 224 ms of kernels).
func expertSum() bool { return envvar.Getenv("MEMDOORLLM_GGML_EXPERT_SUM") == "1" }

// ExpertSum is engine.ExpertSummer: y [1, L, K, D] times w [1, L, K], the
// rows added in turn; nil without MEMDOORLLM_GGML_EXPERT_SUM=1 or past the
// fused sum's 2 to 15 experts.
func (b *Backend) ExpertSum(y, w engine.Tensor) engine.Tensor {
	ty, tw := as(y), as(w)
	if !expertSum() || len(ty.shape) != 4 || ty.shape[0] != 1 {
		return nil
	}
	L, K, D := ty.shape[1], ty.shape[2], ty.shape[3]
	if K < 2 || K > moeReduceMax {
		return nil
	}
	return b.op(engine.F32, []int{1, L, D}, []*tensor{ty, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cL, cK, cD := C.int64_t(L), C.int64_t(K), C.int64_t(D)
		yy := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, ty)), cD, cK, cL)
		ww := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tw)), 1, cK, cL)
		return C.ggml_reshape_3d(ctx, rowChain(ctx, C.ggml_mul(ctx, yy, ww)), cD, cL, 1)
	})
}

// WeightedSum is y's k rows summed by w (engine.RelAttention): the rows
// copied transposed, then one matmul; with shortDots, laneDot, or the rows
// added in turn (moeReduce).
func (b *Backend) WeightedSum(y, w engine.Tensor) engine.Tensor {
	ty, tw := as(y), as(w)
	L, K, D := ty.shape[1], ty.shape[2], ty.shape[3]
	return b.op(engine.F32, []int{1, L, D}, []*tensor{ty, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cL, cK, cD := C.int64_t(L), C.int64_t(K), C.int64_t(D)
		if shortDots() {
			yy := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, ty)), cD, cK, cL)
			ww := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tw)), 1, cK, cL)
			if moeReduce() && K >= 2 && K <= moeReduceMax {
				return C.ggml_reshape_3d(ctx, rowChain(ctx, C.ggml_mul(ctx, yy, ww)), cD, cL, 1)
			}
			return C.ggml_reshape_3d(ctx, laneDot(ctx, yy, ww), cD, cL, 1)
		}
		yT := C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, ty)), cD, cK, cL), 1, 0, 2, 3)) // ne (K, D, L)
		ww := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tw)), cK, 1, cL)
		return C.ggml_reshape_3d(ctx, C.ggml_mul_mat(ctx, yT, ww), cD, cL, 1)
	})
}

// ConvTaps is one position of a short convolution (engine.RelAttention):
// the window times the taps, summed over the K inputs of each channel.
// The taps are made once from the filter, with the residual (one more on
// the newest input) and the 1/sqrt(K+1) in them.
func (b *Backend) ConvTaps(window, taps engine.Tensor) engine.Tensor {
	tw := as(window)
	C_, K := tw.shape[1], tw.shape[2]
	w := b.convTapsWeight(as(taps), C_, K)
	if w == nil {
		return nil
	}
	B := tw.shape[0] // rows, each its own window (RelRows)
	flat := B > 1 && b.warpSums()
	ssm := convSSM() && C_%128 == 0
	return b.op(engine.F32, []int{1, B, C_}, []*tensor{tw, w}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		if ssm {
			// ne (K, C, B) is ssm_conv's input of one position a row, the
			// taps ne (K, C) its filter: one kernel, ne (C, 1, B).
			sx := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tw)), C.int64_t(K), C.int64_t(C_), C.int64_t(B))
			out := C.ggml_ssm_conv(ctx, sx, C.ggml_reshape_2d(ctx, w.t, C.int64_t(K), C.int64_t(C_)))
			return C.ggml_reshape_3d(ctx, out, C.int64_t(C_), C.int64_t(B), 1)
		}
		prod := C.ggml_mul(ctx, f32(ctx, tw), w.t)
		var sum *C.struct_ggml_tensor // ne (1, C, B)
		if flat {
			sum = warpSum(ctx, prod)
		} else {
			sum = C.ggml_sum_rows(ctx, prod)
		}
		return C.ggml_reshape_3d(ctx, sum, C.int64_t(C_), C.int64_t(B), 1)
	})
}

// convTapsWeight is ConvTaps' filter [1, C, K]: the taps scaled by
// 1/sqrt(K+1), the newest tap with the residual in it. nil when taps is not
// a weight.
func (b *Backend) convTapsWeight(taps *tensor, C_, K int) *tensor {
	return b.madeOf(taps, "taps", func(v []float32) ([]float32, []int) {
		s := float32(1 / math.Sqrt(float64(K+1)))
		out := make([]float32, len(v))
		for c := 0; c < C_; c++ {
			for k := 0; k < K; k++ {
				out[c*K+k] = v[c*K+k] * s
			}
			out[c*K+K-1] += s
		}
		return out, []int{1, C_, K}
	})
}

// flatShiftRows is the fewest rows ShiftIn shifts flat (flatConv), from
// MEMDOORLLM_GGML_FLAT_SHIFT_ROWS: 2 when not set. Under it the rows'
// windows are one concat with the taps innermost.
func flatShiftRows() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_FLAT_SHIFT_ROWS")); err == nil && n >= 2 {
		return n
	}
	return 2
}

// convSSM is MEMDOORLLM_GGML_CONV_SSM=1: ConvTaps as one ssm_conv over the
// rows' windows, as a prompt's convolution is computed, not a product and
// a sum over the taps (two kernels a convolution, 136 a decode step of
// Inkling 2 Mini). ggml-cuda's ssm_conv takes channels by 128.
func convSSM() bool { return envvar.Getenv("MEMDOORLLM_GGML_CONV_SSM") == "1" }

// flatConv (MEMDOORLLM_GGML_FLATCONV=1) shifts and sums the convolution
// windows of a batch's rows with element-wise operations. The windows keep
// their K taps innermost, and ggml-cuda gives a concat or a sum over 4
// elements a row a block of threads a row: at 32 rows of Inkling 2 Mini on
// an RTX 5090 the concats took 4.9 ms a step and the sums 4.9 ms
// (2026-11-29, nsys), a fifth of the step's kernel time. The shift is the
// concat with the channels innermost and a copy back; the sum adds the products in the order ggml-cuda's
// row sum does, so a GPU gives the bits it gave. Opt-in until measured.
func flatConv() bool { return envvar.Getenv("MEMDOORLLM_GGML_FLATCONV") == "1" }

// warpSums is whether the rows' convolutions sum their taps by warpSum:
// with flatConv, on a GPU. The CPU backend's row sum adds in double
// precision, which float adds do not give: there the row sum stays.
func (b *Backend) warpSums() bool { return flatConv() && !b.cpu }

// sumRows is x [.., K] summed over its last axis, by warpSum (warp) or
// ggml_sum_rows: for the tests that hold the two to the same bits.
func (b *Backend) sumRows(x engine.Tensor, warp bool) engine.Tensor {
	tx := as(x)
	shape := append(append([]int(nil), tx.shape[:len(tx.shape)-1]...), 1)
	return b.op(engine.F32, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		v := contig(ctx, f32(ctx, tx))
		if warp {
			return C.ggml_cont(ctx, warpSum(ctx, v))
		}
		return C.ggml_sum_rows(ctx, v)
	})
}

// shortRowSum is ggml-cuda's CUDA_REDUCE_ROWS_SHORT_NCOLS (reduce_rows.cuh).
const shortRowSum = 8

// warpSum is ggml_sum_rows of x over its ne0 ≤ 32 elements as element-wise
// adds in the order ggml-cuda adds them. A row of up to 8 elements
// (reduce_rows_f32_short) is one thread's, summed in order: x0 + x1 + x2 + x3.
// A longer row has a warp of its own (reduce_rows_f32, more than twice as many
// rows as SMs): lane i holds element i, and the lanes are summed by xor
// butterfly, at offset 16, 8, 4, 2, 1. Lane 0 at offset o adds lane o; an
// element past ne0 is a zero, left out.
func warpSum(ctx *C.struct_ggml_context, x *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	n := int(x.ne[0])
	lanes := make([]*C.struct_ggml_tensor, n)
	for i := range lanes {
		lanes[i] = C.ggml_view_4d(ctx, x, 1, x.ne[1], x.ne[2], x.ne[3], x.nb[1], x.nb[2], x.nb[3], C.size_t(i)*x.nb[0])
	}
	if n <= shortRowSum {
		sum := lanes[0]
		for _, l := range lanes[1:] {
			sum = C.ggml_add(ctx, sum, l)
		}
		if n == 1 {
			return C.ggml_cont(ctx, sum)
		}
		return sum
	}
	for o := 16; o >= 1; o >>= 1 {
		for i := 0; i < o && i+o < len(lanes); i++ {
			lanes[i] = C.ggml_add(ctx, lanes[i], lanes[i+o])
		}
		lanes = lanes[:min(len(lanes), o)]
	}
	if n == 1 {
		return C.ggml_cont(ctx, lanes[0])
	}
	return lanes[0]
}

// shortDots (MEMDOORLLM_GGML_SHORTDOTS=1) makes the dots over a few states,
// DepthMix's product with the weights and WeightedSum's, element-wise
// products and adds (laneDot) instead of a transposed copy and a batched
// matmul. ggml-cuda gives each token and output element of that matmul a
// warp for its few products: at 2,200-token prompts of Inkling 2 Mini on an
// RTX 5090 those matmuls took 886 ms of 3,718 ms of kernels, 0.58 ms each
// for the 151 MB of a 2,048-token chunk (2026-11-29, nsys). Not the same
// bits: the matmul fuses a lane's second product into its add. Opt-in until
// measured.
func shortDots() bool { return envvar.Getenv("MEMDOORLLM_GGML_SHORTDOTS") == "1" }

// laneDot is x ne (D, S, L) times w ne (1, S, L) summed over S, ne (D, 1, L),
// in the order of ggml-cuda's mul_mat_vec_f for f32: lane t adds the
// products of the pairs t, t+32, ... in turn, and the lanes are summed by
// xor butterfly at offset 16, 8, 4, 2, 1 (warpSum). The matmul fuses each
// product but a lane's first into its add; here each is rounded first.
func laneDot(ctx *C.struct_ggml_context, x, w *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	S := int(x.ne[1])
	prod := C.ggml_mul(ctx, x, w) // ne (D, S, L)
	elem := func(s int) *C.struct_ggml_tensor {
		return C.ggml_view_3d(ctx, prod, prod.ne[0], 1, prod.ne[2], prod.nb[1], prod.nb[2], C.size_t(s)*prod.nb[1])
	}
	pairs := (S + 1) / 2
	lanes := make([]*C.struct_ggml_tensor, min(pairs, 32))
	added := false
	for t := range lanes {
		for c := t; c < pairs; c += 32 {
			for _, s := range []int{2 * c, 2*c + 1} {
				if s >= S {
					continue
				}
				if lanes[t] == nil {
					lanes[t] = elem(s)
				} else {
					lanes[t] = C.ggml_add(ctx, lanes[t], elem(s))
					added = true
				}
			}
		}
	}
	for o := 16; o >= 1; o >>= 1 {
		for i := 0; i < o && i+o < len(lanes); i++ {
			lanes[i] = C.ggml_add(ctx, lanes[i], lanes[i+o])
			added = true
		}
		lanes = lanes[:min(len(lanes), o)]
	}
	if !added {
		return C.ggml_cont(ctx, lanes[0])
	}
	return lanes[0]
}

// ShiftIn is the window of the next position (engine.RelAttention): one
// concat of the K-1 newest inputs, read where they are, and x.
func (b *Backend) ShiftIn(window, x engine.Tensor) engine.Tensor {
	tw, tx := as(window), as(x)
	B, C_, K := tw.shape[0], tw.shape[1], tw.shape[2]
	// x of fewer rows than the windows: their first rows, the rows a step
	// over a batch's first rows computes (engine.PrefixWriter).
	B = min(B, numel(tx.shape)/C_)
	if B >= flatShiftRows() && flatConv() {
		// The concat with the channels innermost, a block of threads a
		// tap and row over the channels, then the taps put back innermost:
		// copies both.
		return b.op(engine.F32, []int{B, C_, K}, []*tensor{tw, tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			w := f32(ctx, tw)
			newest := C.ggml_view_3d(ctx, w, C.int64_t(K-1), C.int64_t(C_), C.int64_t(B), w.nb[1], w.nb[2], w.nb[0])
			x := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(C_), 1, C.int64_t(B))
			cat := C.ggml_concat(ctx, C.ggml_permute(ctx, newest, 1, 0, 2, 3), x, 1) // ne (C, K, B)
			return C.ggml_cont(ctx, C.ggml_permute(ctx, cat, 1, 0, 2, 3))
		})
	}
	if B > 1 {
		// B rows' windows in one concat, row j's input x's row j.
		return b.op(engine.F32, []int{B, C_, K}, []*tensor{tw, tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			w := f32(ctx, tw)
			newest := C.ggml_view_3d(ctx, w, C.int64_t(K-1), C.int64_t(C_), C.int64_t(B), w.nb[1], w.nb[2], w.nb[0])
			return C.ggml_concat(ctx, newest, C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), 1, C.int64_t(C_), C.int64_t(B)), 0)
		})
	}
	return b.op(engine.F32, []int{1, C_, K}, []*tensor{tw, tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		w := f32(ctx, tw)
		newest := C.ggml_view_2d(ctx, w, C.int64_t(K-1), C.int64_t(C_), w.nb[1], w.nb[0])
		return C.ggml_concat(ctx, newest, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tx)), 1, C.int64_t(C_)), 0)
	})
}

// ConvTapsDyn is ConvTaps with a filter the input chooses per head: the
// static part is made once in the window's order (newest last, so by lag
// reversed) with the residual in it, the dynamic part is put in that
// order by a gather, and the sum is scaled by 1/sqrt(2K+1).
func (b *Backend) ConvTapsDyn(window, static, dyn engine.Tensor) engine.Tensor {
	tw, td := as(window), as(dyn)
	C_, K := tw.shape[1], tw.shape[2]
	ts := as(static)
	H := ts.shape[0]
	D := C_ / H
	w := b.madeOf(ts, "taps", func(v []float32) ([]float32, []int) {
		out := make([]float32, len(v))
		for c := 0; c < C_; c++ {
			for k := 0; k < K; k++ {
				out[c*K+k] = v[c*K+K-1-k]
			}
			out[c*K+K-1]++
		}
		return out, []int{H, D, K}
	})
	if w == nil {
		return nil
	}
	b.mu.Lock()
	order := b.lagOrder[[2]int{H, K}]
	b.mu.Unlock()
	if order == nil {
		idx := make([]int32, H*K)
		for h := 0; h < H; h++ {
			for k := 0; k < K; k++ {
				idx[h*K+k] = int32(h*K + K - 1 - k)
			}
		}
		order = b.kept(as(b.FromInt32(idx, H*K)))
		b.mu.Lock()
		if b.lagOrder == nil {
			b.lagOrder = map[[2]int]*tensor{}
		}
		b.lagOrder[[2]int{H, K}] = order
		b.mu.Unlock()
	}
	scale := float32(1 / math.Sqrt(float64(2*K+1)))
	if out := b.convTapsDynOne(tw, w, td, H, D, K, scale); out != nil {
		return out
	}
	if B := tw.shape[0]; B > 1 {
		return b.convTapsDynRows(tw, w, td, B, H, D, K, scale)
	}
	return b.op(engine.F32, []int{1, 1, C_}, []*tensor{tw, w, td, order}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cK, cD, cH := C.int64_t(K), C.int64_t(D), C.int64_t(H)
		d := C.ggml_get_rows(ctx, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, td)), 1, cH*cK), order.t) // ne (1, H*K), newest last
		filter := C.ggml_add(ctx, w.t, C.ggml_reshape_3d(ctx, d, cK, 1, cH))                            // ne (K, D, H)
		win := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tw)), cK, cD, cH)
		sum := C.ggml_scale(ctx, C.ggml_sum_rows(ctx, C.ggml_mul(ctx, win, filter)), C.float(scale)) // ne (1, D, H)
		return C.ggml_reshape_3d(ctx, sum, C.int64_t(C_), 1, 1)
	})
}

// convTaps is MEMDOORLLM_GGML_CONV_TAPS=1, on for Inkling 2 on CUDA
// (defaults.go): a decode step's dynamic convolution as one kernel
// (scripts/ggml-patches/conv-taps.py).
func convTaps() bool { return envvar.Getenv("MEMDOORLLM_GGML_CONV_TAPS") == "1" }

// convTapsDynOne is ConvTapsDyn as one node (convTaps) for windows of at
// most shortRowSum taps: the gather of the chosen taps, the add of the
// static ones, the products, the sum and the scale in one kernel, with
// the bits of those nine; nil where it does not apply.
func (b *Backend) convTapsDynOne(tw, w, td *tensor, H, D, K int, scale float32) engine.Tensor {
	if !convTaps() || !b.convTapsPatched() || K > shortRowSum || w.t._type != C.GGML_TYPE_F32 {
		return nil
	}
	B, C_ := tw.shape[0], H*D
	return b.op(engine.F32, []int{1, B, C_}, []*tensor{tw, w, td}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		win := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tw)), C.int64_t(K), C.int64_t(C_), C.int64_t(B))
		// TOP_K's shape from a view of the windows: the kernel reads only
		// its srcs.
		shape := C.ggml_view_2d(ctx, win, C.int64_t(C_), C.int64_t(B), C.size_t(C_*4), 0)
		nd := C.ggml_top_k(ctx, shape, C.int(C_))
		nd._type = C.GGML_TYPE_F32
		nd.op_params[1] = 12
		*(*C.float)(unsafe.Pointer(&nd.op_params[2])) = C.float(scale)
		nd.src[1] = win
		nd.src[2] = contig(ctx, f32(ctx, td))
		nd.src[3] = w.t
		return C.ggml_reshape_3d(ctx, nd, C.int64_t(C_), C.int64_t(B), 1)
	})
}

// convTapsDynRows is ConvTapsDyn for B rows, window [B, C, K] and dyn
// [1, B, H*K]: the dynamic taps of every row put in the window's order by
// one gather, then added to the static ones per row, as for one row.
func (b *Backend) convTapsDynRows(tw, w, td *tensor, B, H, D, K int, scale float32) engine.Tensor {
	key := [3]int{H, K, B}
	b.mu.Lock()
	order := b.lagOrderRows[key]
	b.mu.Unlock()
	if order == nil {
		idx := make([]int32, B*H*K)
		for j := 0; j < B; j++ {
			for h := 0; h < H; h++ {
				for k := 0; k < K; k++ {
					idx[(j*H+h)*K+k] = int32((j*H+h)*K + K - 1 - k)
				}
			}
		}
		order = b.kept(as(b.FromInt32(idx, B*H*K)))
		b.mu.Lock()
		if b.lagOrderRows == nil {
			b.lagOrderRows = map[[3]int]*tensor{}
		}
		b.lagOrderRows[key] = order
		b.mu.Unlock()
	}
	flat := b.warpSums()
	return b.op(engine.F32, []int{1, B, H * D}, []*tensor{tw, w, td, order}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cK, cD, cH, cB := C.int64_t(K), C.int64_t(D), C.int64_t(H), C.int64_t(B)
		d := C.ggml_get_rows(ctx, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, td)), 1, cB*cH*cK), order.t) // ne (1, B*H*K), newest last
		win := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tw)), cK, cD, cH, cB)
		// Each row's dynamic taps for each of its channels, then the static
		// ones added: the filter of one row, B times.
		filter := C.ggml_add(ctx, C.ggml_repeat(ctx, C.ggml_reshape_4d(ctx, d, cK, 1, cH, cB), win), w.t) // ne (K, D, H, B)
		prod := C.ggml_mul(ctx, win, filter)
		var sum *C.struct_ggml_tensor // ne (1, D, H, B)
		if flat {
			sum = warpSum(ctx, prod)
		} else {
			sum = C.ggml_sum_rows(ctx, prod)
		}
		sum = C.ggml_scale(ctx, sum, C.float(scale))
		return C.ggml_reshape_3d(ctx, sum, cH*cD, cB, 1)
	})
}

// GateMix is a looped layer's mix of its input with the message of the
// pass before (engine.RelAttention), as llama.cpp's control: the two as
// rows of one rms_norm, one matmul down, one matmul for both gates (the
// forget gate's weights negated: tanh is odd), and the two products added
// to the input.
func (b *Backend) GateMix(h, message, downT, forgetT, admitT engine.Tensor, eps float32) engine.Tensor {
	th, tm, tf, ta := as(h), as(message), as(forgetT), as(admitT)
	D := th.shape[2]
	down := b.transposedWeight(as(downT)) // [rank, 2D]
	if down == nil || !isWeight(ta) {
		return nil
	}
	rank := down.shape[0]
	if loopCtrl() {
		if out := b.loopCtrl(th, tm, down, tf, ta, D, eps); out != nil {
			return out
		}
	}
	// Both gates as one matrix [2D, rank]: -forget's columns, then admit's.
	gates := b.madeOf(tf, "gates", func(f []float32) ([]float32, []int) {
		a := weightFloats(ta)
		if a == nil {
			return nil, nil
		}
		out := make([]float32, 2*D*rank)
		for r := 0; r < rank; r++ {
			for i := 0; i < D; i++ {
				out[i*rank+r] = -f[r*D+i]
				out[(D+i)*rank+r] = a[r*D+i]
			}
		}
		return out, []int{2 * D, rank}
	})
	if gates == nil {
		return nil
	}
	return b.op(engine.F32, []int{1, 1, D}, []*tensor{th, tm, down, gates}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cD := C.int64_t(D)
		hh := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, th)), cD, 1)
		both := C.ggml_concat(ctx, hh, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tm)), cD, 1), 1) // ne (D, 2)
		s := C.ggml_mul_mat(ctx, down.t, C.ggml_reshape_2d(ctx, C.ggml_rms_norm(ctx, both, C.float(eps)), 2*cD, 1))
		g := C.ggml_reshape_2d(ctx, C.ggml_tanh(ctx, gatesTimes(ctx, gates.t, s, 1)), cD, 2) // -forget, admit
		prod := C.ggml_mul(ctx, g, both)
		out := C.ggml_add(ctx, hh, C.ggml_view_2d(ctx, prod, cD, 1, prod.nb[1], 0))
		out = C.ggml_add(ctx, out, C.ggml_view_2d(ctx, prod, cD, 1, prod.nb[1], prod.nb[1]))
		return C.ggml_reshape_3d(ctx, out, cD, 1, 1)
	})
}

// loopCtrl (MEMDOORLLM_GGML_LOOP_CTRL=1) is GateMix in llama.cpp's nodes
// (src/models/inkling2.cpp control), in their order: ggml-cuda computes
// the twelve as two kernels, loop_ctrl_down and loop_ctrl_up, in f32. The
// weights are the checkpoint's orientation: down [rank, 2D], forget and
// admit [D, rank]. Nil where its operands are not weights.
func loopCtrl() bool { return envvar.Getenv("MEMDOORLLM_GGML_LOOP_CTRL") == "1" }

func (b *Backend) loopCtrl(th, tm, down, tf, ta *tensor, D int, eps float32) engine.Tensor {
	wf, wg := b.transposedWeight(tf), b.transposedWeight(ta)
	if wf == nil || wg == nil {
		return nil
	}
	return b.op(engine.F32, []int{1, 1, D}, []*tensor{th, tm, down, wf, wg}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cD := C.int64_t(D)
		cur := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, th)), cD, 1)
		msg := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tm)), cD, 1)
		gate := C.ggml_concat(ctx, C.ggml_reshape_3d(ctx, cur, cD, 1, 1), C.ggml_reshape_3d(ctx, msg, cD, 1, 1), 1)
		gate = C.ggml_reshape_2d(ctx, C.ggml_rms_norm(ctx, gate, C.float(eps)), 2*cD, 1)
		gate = C.ggml_mul_mat(ctx, down.t, gate)
		gain := C.ggml_tanh(ctx, C.ggml_mul_mat(ctx, wg.t, gate))
		forget := C.ggml_tanh(ctx, C.ggml_mul_mat(ctx, wf.t, gate))
		out := C.ggml_add(ctx, C.ggml_sub(ctx, cur, C.ggml_mul(ctx, forget, cur)), C.ggml_mul(ctx, gain, msg))
		return C.ggml_reshape_3d(ctx, out, cD, 1, 1)
	})
}

// GateMixRows is GateMix for n inputs as one batch (engine.RelAttention):
// the same eight nodes, the two matmuls batched over the n gates' weights
// stacked once.
func (b *Backend) GateMixRows(h, messages engine.Tensor, downT, forgetT, admitT []engine.Tensor, eps float32) engine.Tensor {
	return b.gateMixRows(h, messages, downT, forgetT, admitT, eps, nil, 0)
}

// GateMixRowsNorm is GateMixRows, then each of the n rows normed by norm,
// ne (D) or ne (D, n), with normEps: one kernel where ggml has tail-norm.py
// and the gates are mixed in place with their tail; nil otherwise, and with
// MEMDOORLLM_GGML_TAIL_NORM=0.
func (b *Backend) GateMixRowsNorm(h, messages engine.Tensor, downT, forgetT, admitT []engine.Tensor, eps float32, norm engine.Tensor, normEps float32) engine.Tensor {
	if !gatesInPlace() || !gateTail() || !b.gateTailPatched() || !b.tailNormPatched() || envvar.Getenv("MEMDOORLLM_GGML_TAIL_NORM") == "0" {
		return nil
	}
	tw := as(norm)
	D := as(h).shape[len(as(h).shape)-1]
	if D%4 != 0 || D/4 > 4096 || tw.shape[len(tw.shape)-1] != D || (numel(tw.shape) != D && numel(tw.shape) != len(downT)*D) {
		return nil
	}
	return b.gateMixRows(h, messages, downT, forgetT, admitT, eps, tw, normEps)
}

func (b *Backend) gateMixRows(h, messages engine.Tensor, downT, forgetT, admitT []engine.Tensor, eps float32, norm *tensor, normEps float32) engine.Tensor {
	th, tm := as(h), as(messages)
	n := len(downT)
	D := th.shape[len(th.shape)-1]
	d0 := as(downT[0])
	if len(d0.shape) != 2 {
		return nil
	}
	rank := d0.shape[1]
	for i := 0; i < n; i++ {
		if !isWeight(as(downT[i])) || !isWeight(as(forgetT[i])) || !isWeight(as(admitT[i])) {
			return nil
		}
	}
	// The n down projections [2D, rank] as [n, rank, 2D], ggml_mul_mat's
	// first operand, and the n pairs of gates as [n, 2D, rank]: -forget's
	// columns, then admit's.
	down := b.madeOf(d0, fmt.Sprintf("down*%d", n), func([]float32) ([]float32, []int) {
		out := make([]float32, n*rank*2*D)
		for i := 0; i < n; i++ {
			v := weightFloats(as(downT[i]))
			if v == nil {
				return nil, nil
			}
			for r := 0; r < rank; r++ {
				for k := 0; k < 2*D; k++ {
					out[(i*rank+r)*2*D+k] = v[k*rank+r]
				}
			}
		}
		return out, []int{n, rank, 2 * D}
	})
	gates := b.madeOf(as(forgetT[0]), fmt.Sprintf("gates*%d", n), func([]float32) ([]float32, []int) {
		out := make([]float32, n*2*D*rank)
		for i := 0; i < n; i++ {
			f, a := weightFloats(as(forgetT[i])), weightFloats(as(admitT[i]))
			if f == nil || a == nil {
				return nil, nil
			}
			for r := 0; r < rank; r++ {
				for k := 0; k < D; k++ {
					out[(i*2*D+k)*rank+r] = -f[r*D+k]
					out[(i*2*D+D+k)*rank+r] = a[r*D+k]
				}
			}
		}
		return out, []int{n, 2 * D, rank}
	})
	if down == nil || gates == nil {
		return nil
	}
	// h is [1, L, n, D], or [1, L, D] for one input shared by the n gates.
	shared := len(th.shape) == 3
	L := th.shape[1]
	if gatesInPlace() {
		if out := b.gateMixInPlace(th, tm, downT, gates, n, D, rank, L, shared, eps, norm, normEps); out != nil {
			return out
		}
	}
	if norm != nil {
		return nil
	}
	return b.op(engine.F32, []int{1, L, n, D}, []*tensor{th, tm, down, gates}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cD, cL, cn := C.int64_t(D), C.int64_t(L), C.int64_t(n)
		// Each gate's tokens as columns, the gates the batch: ne (D, 1, L, n).
		rows := func(t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
			if L == 1 {
				return C.ggml_reshape_4d(ctx, t, cD, 1, 1, cn)
			}
			return C.ggml_reshape_4d(ctx, C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, t, cD, cn, cL), 0, 2, 1, 3)), cD, 1, cL, cn)
		}
		var hh *C.struct_ggml_tensor
		if shared {
			hh = C.ggml_repeat(ctx, C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, th)), cD, 1, cL, 1), C.memdoorllm_new4(ctx, cD, 1, cL, cn))
		} else {
			hh = rows(contig(ctx, f32(ctx, th)))
		}
		mm := rows(contig(ctx, f32(ctx, tm)))
		both := C.ggml_concat(ctx, hh, mm, 1) // ne (D, 2, L, n)
		s := thinMul(ctx, down.t, C.ggml_reshape_3d(ctx, C.ggml_rms_norm(ctx, both, C.float(eps)), 2*cD, cL, cn))
		g := C.ggml_reshape_4d(ctx, C.ggml_tanh(ctx, gatesTimes(ctx, gates.t, s, L)), cD, 2, cL, cn) // -forget, admit
		prod := C.ggml_mul(ctx, g, both)
		out := C.ggml_add(ctx, hh, C.ggml_view_4d(ctx, prod, cD, 1, cL, cn, prod.nb[1], prod.nb[2], prod.nb[3], 0))
		out = C.ggml_add(ctx, out, C.ggml_view_4d(ctx, prod, cD, 1, cL, cn, prod.nb[1], prod.nb[2], prod.nb[3], prod.nb[1]))
		if L == 1 {
			return C.ggml_reshape_2d(ctx, out, cD, cn)
		}
		// Back to each token's n rows together: ne (D, n, L).
		return C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, out, cD, cL, cn), 0, 2, 1, 3))
	})
}

// gatesTimes is the gates ne (rank, 2D, n) times s ne (rank, L, n): ne
// (2D, L, n). With MEMDOORLLM_GGML_GATES_SWAP=1 and one token, the operands
// swapped: ne (1, 2D, n) is the same memory, and ggml-cuda computes the
// 2D rows of 64 as a matrix product, not one warp a row (13,824 blocks
// of 32 threads for the q, k and v gates).
func gatesTimes(ctx *C.struct_ggml_context, gates, s *C.struct_ggml_tensor, L int) *C.struct_ggml_tensor {
	if L != 1 || envvar.Getenv("MEMDOORLLM_GGML_GATES_SWAP") != "1" {
		return C.ggml_mul_mat(ctx, gates, s)
	}
	w := gates
	if w.ne[2] == 1 {
		// One gate: its halves (-forget, admit) as two batches, s for both.
		// ggml-cuda gives one batch of one row back to the vector kernel.
		w = C.ggml_reshape_3d(ctx, gates, gates.ne[0], gates.ne[1]/2, 2)
	}
	out := C.ggml_mul_mat(ctx, s, w)
	return C.ggml_reshape_3d(ctx, out, gates.ne[1], 1, gates.ne[2])
}

// transposed is matrix w transposed: made, its copy made once, else a
// copy in the graph.
func transposed(ctx *C.struct_ggml_context, w, made *tensor) *C.struct_ggml_tensor {
	if made != nil {
		return made.t
	}
	return C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, w)))
}

var _ engine.RelAttention = (*Backend)(nil)

// relFlash is MEMDOORLLM_GGML_REL_FA=1: a prompt's relative attention is
// ggml's flash attention with the bias indexed by distance (the tile kernel
// on CUDA), not the bias gathered for every slot and query, the scores, the
// softmax and the product each a tensor of their own. F16 keys and values
// only, as the caches hold them, and on CUDA heads of 64 or 128, the sizes
// its kernels with a bias are built for.
func relFlash(f32read bool, kb, vb *C.struct_ggml_tensor) bool {
	return envvar.Getenv("MEMDOORLLM_GGML_REL_FA") == "1" && !f32read &&
		kb._type == C.GGML_TYPE_F16 && vb._type == C.GGML_TYPE_F16
}

// flashPart is one piece of a chunk's queries (relAttendRows): its first
// query l0, ql queries, the slots base..base+n-1, each slot's distance bin
// for each query and the mask.
type flashPart struct {
	l0, ql, base, n int
	idx, hidden     *C.struct_ggml_tensor
}

// relBiasRows is the bias of each head at each distance for each query,
// ne (extent+1, H, L), less the query's sink logit. With minus, a row of
// extent+1 -1s, the sink is one more term of the product (relSinkRow).
func relBiasRows(ctx *C.struct_ggml_context, tr, tsk *tensor, pT, minus *C.struct_ggml_tensor, H, L, dr, extent int) *C.struct_ggml_tensor {
	cL, cH, cE := C.int64_t(L), C.int64_t(H), C.int64_t(extent+1)
	rows := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(dr), cH*cL) // ne (dr, H*L)
	sinks := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), 1, cH*cL)
	var bias *C.struct_ggml_tensor // ne (extent+1, H*L)
	if minus != nil {
		bias = C.ggml_mul_mat(ctx, C.ggml_concat(ctx, pT, C.ggml_reshape_2d(ctx, minus, 1, cE), 0), C.ggml_concat(ctx, rows, sinks, 0))
	} else {
		bias = C.ggml_sub(ctx, C.ggml_mul_mat(ctx, pT, rows), sinks)
	}
	return C.ggml_reshape_3d(ctx, bias, cE, cH, cL)
}

// relOne is MEMDOORLLM_GGML_REL_ONE=1 (a default for Inkling 2 on CUDA,
// finding 303): a prompt's attention in one call a layer on
// scripts/ggml-patches/rel-one.py's kernel (relFlashOne), where its ggml
// has it. Read at each call.
func relOne() bool { return envvar.Getenv("MEMDOORLLM_GGML_REL_ONE") == "1" }

// relOneMark is rel-one.py's marker in a FLASH_ATTN_EXT node's op_params[10].
const relOneMark = 0x72656c31

// relFlashOne is relAttendRows' attention in one call (rel-one.py): the
// L queries at positions pos.. over the n slots holding positions base..,
// the distance of a query to a slot and its bias row computed in the
// kernel, which reads the bias of relBiasRows by distance: no mask, no
// index, no pieces. q is ne (D, L, H), of any strides; out ne (D, H, L).
func relFlashOne(ctx *C.struct_ggml_context, q *C.struct_ggml_tensor, tr, tsk *tensor, pT, minus, kb, vb, zero *C.struct_ggml_tensor, off, base, n, pos, window, H, L, D, G, dr, extent int, scale float32) *C.struct_ggml_tensor {
	cD, cG, cn := C.int64_t(D), C.int64_t(G), C.int64_t(n)
	bias := relBiasRows(ctx, tr, tsk, pT, minus, H, L, dr, extent)
	kk := C.ggml_view_3d(ctx, kb, cD, cn, cG, kb.nb[1], kb.nb[2], C.size_t(base-off)*C.size_t(kb.nb[1]))
	C.ggml_backend_view_init(kk)
	vT := C.ggml_view_3d(ctx, vb, cn, cD, cG, vb.nb[1], vb.nb[2], C.size_t(base-off)*C.size_t(vb.nb[0]))
	C.ggml_backend_view_init(vT)
	// ne (D, n, G), the keys innermost as the cache keeps them: read in place.
	r := C.ggml_flash_attn_ext(ctx, q, kk, C.ggml_transpose(ctx, vT), nil, C.float(scale), 0, 0) // ne (D, H, L)
	C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
	C.ggml_flash_attn_ext_set_sinks(r, zero)
	r.src[6] = bias
	p := (*[16]C.int32_t)(unsafe.Pointer(&r.op_params[0]))
	p[10], p[11], p[12], p[13], p[14] = relOneMark, C.int32_t(pos), C.int32_t(base), C.int32_t(window), C.int32_t(extent)
	return r
}

// relFlashParts is relAttendRows' attention for its pieces by flash
// attention: the bias of each head at each distance for each query, ne
// (extent+1, H, L), less the query's sink logit, indexed per slot by the
// piece's bins; the values copied untransposed once for the chunk. With
// minus, a row of extent+1 -1s, the sink is one more term of the product
// (relSinkRow). q is ne (D, L, H), of any strides; out ne (D, H, L), each
// token's heads together, as ggml's flash attention writes them.
func relFlashParts(ctx *C.struct_ggml_context, q *C.struct_ggml_tensor, tr, tsk *tensor, pT, minus, kb, vb, zero *C.struct_ggml_tensor, parts []flashPart, off, H, L, D, G, dr, extent int, scale float32) *C.struct_ggml_tensor {
	cL, cH, cG, cD, cE := C.int64_t(L), C.int64_t(H), C.int64_t(G), C.int64_t(D), C.int64_t(extent+1)
	bias := relBiasRows(ctx, tr, tsk, pT, minus, H, L, dr, extent)
	first, last := parts[0].base, parts[0].base+parts[0].n
	for _, pt := range parts {
		first, last = min(first, pt.base), max(last, pt.base+pt.n)
	}
	cS := C.int64_t(last - first)
	vT := C.ggml_view_3d(ctx, vb, cS, cD, cG, vb.nb[1], vb.nb[2], C.size_t(first-off)*C.size_t(vb.nb[0]))
	C.ggml_backend_view_init(vT)
	vv := C.ggml_cont(ctx, C.ggml_transpose(ctx, vT)) // ne (D, S, G)
	// The pieces' results written where they go in one buffer
	// (relJoin), the last piece first: each write's destination is a view
	// taken from the write before it, so the first piece's write depends
	// on them all, and the result is a view of the whole buffer from it.
	// A chain of concats copied the 9 pieces of 1,138 queries 4.9 times.
	join := relJoin() && len(parts) > 1
	var whole, prev *C.struct_ggml_tensor
	var prevOff C.size_t
	if join {
		whole = C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F32, cD, cH, cL)
	}
	var out *C.struct_ggml_tensor
	for i := range parts {
		pt := parts[i]
		if join {
			pt = parts[len(parts)-1-i]
		}
		cn, ql, o := C.int64_t(pt.n), C.int64_t(pt.ql), C.size_t(pt.l0)
		kk := C.ggml_view_3d(ctx, kb, cD, cn, cG, kb.nb[1], kb.nb[2], C.size_t(pt.base-off)*C.size_t(kb.nb[1]))
		C.ggml_backend_view_init(kk)
		v := C.ggml_view_3d(ctx, vv, cD, cn, cG, vv.nb[1], vv.nb[2], C.size_t(pt.base-first)*C.size_t(vv.nb[1]))
		qp := C.ggml_view_3d(ctx, q, cD, ql, cH, q.nb[1], q.nb[2], o*C.size_t(q.nb[1]))
		bp := C.ggml_view_3d(ctx, bias, cE, cH, ql, bias.nb[1], bias.nb[2], o*C.size_t(bias.nb[2]))
		r := C.ggml_flash_attn_ext(ctx, qp, kk, v, C.ggml_cast(ctx, pt.hidden, C.GGML_TYPE_F16), C.float(scale), 0, 0) // ne (D, H, ql)
		C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
		C.ggml_flash_attn_ext_set_sinks(r, zero)
		C.ggml_flash_attn_ext_set_bias(r, bp, pt.idx)
		if join {
			// A view's offset adds to its source's, in size_t: the
			// difference to an earlier piece wraps to the offset from the
			// buffer's start.
			at := o * whole.nb[2]
			var dst *C.struct_ggml_tensor
			if prev == nil {
				dst = C.ggml_view_3d(ctx, whole, cD, cH, ql, whole.nb[1], whole.nb[2], at)
			} else {
				dst = C.ggml_view_3d(ctx, prev, cD, cH, ql, whole.nb[1], whole.nb[2], at-prevOff)
			}
			prev, prevOff = C.ggml_cpy(ctx, r, dst), at
			continue
		}
		if out == nil {
			out = r
		} else {
			out = C.ggml_concat(ctx, out, r, 2)
		}
	}
	if join {
		return C.ggml_view_3d(ctx, prev, cD, cH, cL, whole.nb[1], whole.nb[2], 0)
	}
	return out
}

// relJoin is MEMDOORLLM_GGML_REL_JOIN=1 (a default for Inkling 2 on CUDA,
// finding 291): a prompt's attention taken in pieces writes each piece's
// result once into the layer's output, not through a chain of concats.
func relJoin() bool { return envvar.Getenv("MEMDOORLLM_GGML_REL_JOIN") == "1" }

// freshIdx is the bias index of B conversations' n queries over their own
// n keys, each at positions 0..n-1 (RelAttendFresh): I32 ne (n, n*B), the
// distance clipped to extent, the queries of every conversation in order.
// Kept by (n, extent, B).
func (b *Backend) freshIdx(n, extent, B int) *tensor {
	key := [3]int{n, extent, B}
	b.mu.Lock()
	t := b.freshIdxs[key]
	b.mu.Unlock()
	if t != nil {
		return t
	}
	iv := make([]int32, n*n*B)
	for r := 0; r < B; r++ {
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				d := i - j
				v := int32(extent)
				if d >= 0 && d < extent {
					v = int32(d)
				}
				iv[(r*n+i)*n+j] = v
			}
		}
	}
	t = b.kept(as(b.FromInt32(iv, n*B, n)))
	b.mu.Lock()
	if b.freshIdxs == nil {
		b.freshIdxs = map[[3]int]*tensor{}
	}
	b.freshIdxs[key] = t
	b.mu.Unlock()
	return t
}

// freshMask is the mask of B conversations' n queries over their own n
// keys at positions 0..n-1: -inf past the query and, with a window, as far
// back as it, F32 ne (n, n, 1, B), cast to F16 in the graph (flash attention
// takes no mask broadcast over the bias's streams). Kept by (n, window, B).
func (b *Backend) freshMask(n, window, B int) *tensor {
	key := [3]int{n, -1 - window, B}
	b.mu.Lock()
	t := b.freshIdxs[key]
	b.mu.Unlock()
	if t != nil {
		return t
	}
	hv := make([]float32, n*n*B)
	ninf := float32(math.Inf(-1))
	for r := 0; r < B; r++ {
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				if d := i - j; d < 0 || (window > 0 && d >= window) {
					hv[(r*n+i)*n+j] = ninf
				}
			}
		}
	}
	t = b.kept(as(b.FromFloats(hv, B, 1, n, n)))
	b.mu.Lock()
	if b.freshIdxs == nil {
		b.freshIdxs = map[[3]int]*tensor{}
	}
	b.freshIdxs[key] = t
	b.mu.Unlock()
	return t
}

// freshIdxEntries bounds RelAttendFresh's index, n*n*B entries (4 bytes
// each): 16M, 64 MiB.
const freshIdxEntries = 16 << 20

// RelAttendFresh is RelAttend for the prompts of B conversations of n
// tokens each, none with keys before them (engine.RelAttention): one flash
// attention with the conversations as its fourth axis, the keys and values
// read from the forward itself, one mask for all, the bias of every query
// from one product with the sink in it (relFlashParts' sink row), indexed
// by distance. On with MEMDOORLLM_INKLING_PROMPT_ROWS=1, which the server
// sets for Inkling 2 on CUDA (defaults.go); off on the CPU, for heads not of
// 64 or 128, and under MEMDOORLLM_GGML_REL_F32.
func (b *Backend) RelAttendFresh(q, k, v, rel, relProj, sinks engine.Tensor, B, window int, scale, relScale float32) engine.Tensor {
	tq, tk, tv, tr, tsk, tp := as(q), as(k), as(v), as(rel), as(sinks), as(relProj)
	L, H, D := tq.shape[1], tq.shape[2], tq.shape[3]
	G := tk.shape[2]
	dr, R1 := tp.shape[0], tp.shape[1]
	extent := R1 - 1
	if B < 2 || L%B != 0 || b.cpu || (D != 64 && D != 128) || envvar.Getenv("MEMDOORLLM_GGML_REL_F32") == "1" ||
		envvar.Getenv("MEMDOORLLM_INKLING_PROMPT_ROWS") != "1" {
		return nil
	}
	n := L / B
	if n < 2 || n*n*B > freshIdxEntries {
		return nil
	}
	proj := b.madeOf(tp, fmt.Sprintf("T*%g", relScale), func(v []float32) ([]float32, []int) {
		out := make([]float32, len(v))
		for k := 0; k < dr; k++ {
			for i := 0; i < R1; i++ {
				out[i*dr+k] = v[k*R1+i] * relScale
			}
		}
		return out, []int{R1, dr}
	})
	idx, mask := b.freshIdx(n, extent, B), b.freshMask(n, window, B)
	minus, zero := b.minusOnesRow(R1), b.zeroSinks(H)
	return b.op(engine.F32, []int{1, L, H * D}, []*tensor{tq, tk, tv, tr, tsk, tp, proj, idx, mask, minus, zero}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cn, cB, cH, cG, cD, cE := C.int64_t(n), C.int64_t(B), C.int64_t(H), C.int64_t(G), C.int64_t(D), C.int64_t(R1)
		qq := C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), cD, cH, cn, cB), 0, 2, 1, 3)) // ne (D, n, H, B)
		kv := func(t *tensor) *C.struct_ggml_tensor {
			x := C.ggml_cont(ctx, C.ggml_permute(ctx, C.ggml_reshape_4d(ctx, contig(ctx, t.t), cD, cG, cn, cB), 0, 2, 1, 3)) // ne (D, n, G, B)
			if x._type != C.GGML_TYPE_F16 {
				x = C.ggml_cast(ctx, x, C.GGML_TYPE_F16)
			}
			return x
		}
		rows := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(dr), cH*cn*cB)
		sk := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), 1, cH*cn*cB)
		var pT *C.struct_ggml_tensor // ne (dr, R1)
		if proj != nil {
			pT = proj.t
		} else {
			pT = C.ggml_scale(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tp))), C.float(relScale))
		}
		bias := C.ggml_mul_mat(ctx, C.ggml_concat(ctx, pT, C.ggml_reshape_2d(ctx, minus.t, 1, cE), 0), C.ggml_concat(ctx, rows, sk, 0)) // ne (R1, H*n*B)
		bias = C.ggml_reshape_3d(ctx, bias, cE, cH, cn*cB)
		r := C.ggml_flash_attn_ext(ctx, qq, kv(tk), kv(tv), C.ggml_cast(ctx, mask.t, C.GGML_TYPE_F16), C.float(scale), 0, 0) // ne (D, H, n, B)
		C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
		C.ggml_flash_attn_ext_set_sinks(r, zero.t)
		C.ggml_flash_attn_ext_set_bias(r, bias, idx.t)
		return C.ggml_reshape_3d(ctx, r, cH*cD, cn*cB, 1)
	})
}

// gatesInPlace is MEMDOORLLM_GGML_GATES_IN_PLACE=1 (a default for Inkling 2 on
// CUDA, finding 205): GateMixRows reads h and
// the messages where they are, a prompt's tokens or one row's (finding 209), as vLLM's controllers read
// theirs stored by gate: the norms through views in the gates' order, the
// matmuls batched over the gates, and the mix written in the tokens' order
// from views of the gates' values. The batched form copied h, the messages
// and the result between the tokens' order and the gates' (three copies a
// layer) and concatenated h with the messages.
func gatesInPlace() bool { return envvar.Getenv("MEMDOORLLM_GGML_GATES_IN_PLACE") == "1" }

// gateTail is MEMDOORLLM_GGML_GATE_TAIL=1: the end of the gates mixed in
// place, a tanh, two multiplies and two adds, as one kernel
// (scripts/ggml-patches/gate-tail.py). Finding 238.
func gateTail() bool { return envvar.Getenv("MEMDOORLLM_GGML_GATE_TAIL") == "1" }

// gateMixInPlace is GateMixRows with nothing moved
// (gatesInPlace); nil where a weight is not one. gates is GateMixRows'
// [n, 2D, rank] of -forget and admit.
func (b *Backend) gateMixInPlace(th, tm *tensor, downT []engine.Tensor, gates *tensor, n, D, rank, L int, shared bool, eps float32, norm *tensor, normEps float32) engine.Tensor {
	// The down projection's halves as ggml_mul_mat's first operand: for h,
	// ne (D, rank, n), or (D, n*rank) for one h shared by the gates; for
	// the messages ne (D, rank, n).
	half := func(key string, from int, stacked bool) *tensor {
		return b.madeOf(as(downT[0]), fmt.Sprintf("%s*%d stacked %v", key, n, stacked), func([]float32) ([]float32, []int) {
			out := make([]float32, n*rank*D)
			for i := 0; i < n; i++ {
				v := weightFloats(as(downT[i])) // [2D, rank]
				if v == nil {
					return nil, nil
				}
				for r := 0; r < rank; r++ {
					for k := 0; k < D; k++ {
						out[(i*rank+r)*D+k] = v[(from+k)*rank+r]
					}
				}
			}
			if stacked {
				return out, []int{n * rank, D}
			}
			return out, []int{n, rank, D}
		})
	}
	dh := half("down h", 0, shared)
	dm := half("down m", D, false)
	if dh == nil || dm == nil {
		return nil
	}
	tail := gateTail() && b.gateTailPatched()
	if norm != nil && !tail {
		return nil
	}
	in := []*tensor{th, tm, dh, dm, gates}
	if norm != nil {
		in = append(in, norm)
	}
	return b.op(engine.F32, []int{1, L, n, D}, in, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cD, cL, cn, cR := C.int64_t(D), C.int64_t(L), C.int64_t(n), C.int64_t(rank)
		m := f32(ctx, tm) // ne (D, n, L), the rows where they are
		mg := C.ggml_permute(ctx, m, 0, 2, 1, 3)
		// The gates' products stacked where that is faster: a view, read
		// by the add below through its strides.
		gateMul := func(w, x *C.struct_ggml_tensor) *C.struct_ggml_tensor {
			if out := stackedMul(ctx, w, x); out != nil {
				return out
			}
			return thinMul(ctx, w, x)
		}
		h := f32(ctx, th)
		var down *C.struct_ggml_tensor // ne (rank, L, n)
		if down = gateDownNode(ctx, b, h, m, dh.t, dm.t, D, rank, L, n, shared, eps); down != nil {
			if shared {
				h = C.ggml_reshape_3d(ctx, contig(ctx, h), cD, 1, cL)
			}
		} else {
			sm := gateMul(dm.t, C.ggml_rms_norm(ctx, mg, C.float(eps))) // ne (rank, L, n)
			var sh *C.struct_ggml_tensor
			if shared {
				// One h: one matmul for the n gates, its small result put in
				// the gates' order.
				hs := C.ggml_rms_norm(ctx, h, C.float(eps)) // ne (D, L)
				sh = C.ggml_reshape_3d(ctx, thinMul(ctx, dh.t, hs), cR, cn, cL)
				sh = C.ggml_cont(ctx, C.ggml_permute(ctx, sh, 0, 2, 1, 3)) // ne (rank, L, n)
				h = C.ggml_reshape_3d(ctx, contig(ctx, h), cD, 1, cL)
			} else {
				sh = gateMul(dh.t, C.ggml_rms_norm(ctx, C.ggml_permute(ctx, h, 0, 2, 1, 3), C.float(eps)))
			}
			down = C.ggml_add(ctx, sh, sm)
		}
		x := gatesTimes(ctx, gates.t, down, L) // ne (2D, L, n)
		if tail {
			// The tanh, the two products and the two sums as one kernel,
			// written in the tokens' order.
			nd := C.ggml_top_k(ctx, contig(ctx, x), C.int(D))
			nd._type = C.GGML_TYPE_F32
			nd.op_params[1] = 5
			nd.src[1] = h
			nd.src[2] = m
			if norm != nil {
				// The norm after the tail in the same kernel (tail-norm.py).
				w := contig(ctx, f32(ctx, norm))
				nd.src[3] = C.ggml_reshape_2d(ctx, w, cD, C.int64_t(numel(norm.shape)/D))
				*(*C.float)(unsafe.Pointer(&nd.op_params[2])) = C.float(normEps)
			}
			return C.ggml_reshape_3d(ctx, nd, cD, cn, cL)
		}
		g := C.ggml_tanh(ctx, x)
		// The gates' halves in the tokens' order: ne (D, n, L).
		forget := C.ggml_view_3d(ctx, g, cD, cn, cL, g.nb[2], g.nb[1], 0)
		admit := C.ggml_view_3d(ctx, g, cD, cn, cL, g.nb[2], g.nb[1], g.nb[0]*C.size_t(D))
		out := C.ggml_add(ctx, C.ggml_mul(ctx, forget, h), h)
		return C.ggml_add(ctx, out, C.ggml_mul(ctx, admit, m))
	})
}

// gateDown is MEMDOORLLM_GGML_GATE_DOWN=1, on for Inkling 2 on CUDA
// (defaults.go): a decode step's message gates take their inputs' norms and
// down projections in one kernel (scripts/ggml-patches/gate-down.py).
func gateDown() bool { return envvar.Getenv("MEMDOORLLM_GGML_GATE_DOWN") == "1" }

// gateDownNode is rms(h) times Dh plus rms(m) times Dm, ne (rank, L, n), as
// one node (gateDown): h ne (D, n, L), or (D, L) for one shared by the n
// gates, m ne (D, n, L), dh and dm f32 rows of D, gate i's row r at i*rank
// + r. nil where the kernel does not apply.
func gateDownNode(ctx *C.struct_ggml_context, b *Backend, h, m, dh, dm *C.struct_ggml_tensor, D, rank, L, n int, shared bool, eps float32) *C.struct_ggml_tensor {
	if !gateDown() || !b.gateDownPatched() || L > thinRowsMax || D%128 != 0 || dh._type != C.GGML_TYPE_F32 || dm._type != C.GGML_TYPE_F32 ||
		!bool(C.ggml_is_contiguous(dh)) || !bool(C.ggml_is_contiguous(dm)) || h.nb[0] != 4 || m.nb[0] != 4 {
		return nil
	}
	cD, cL, cn, cR := C.int64_t(D), C.int64_t(L), C.int64_t(n), C.int64_t(rank)
	hh := h
	if shared {
		hh = C.ggml_reshape_3d(ctx, contig(ctx, h), cD, 1, cL)
	}
	// TOP_K's shape from a view of a weight: the kernel reads only its srcs.
	shape := C.ggml_view_3d(ctx, dm, cR, cL, cn, C.size_t(rank*4), C.size_t(rank*L*4), 0)
	nd := C.ggml_top_k(ctx, shape, C.int(rank))
	nd._type = C.GGML_TYPE_F32
	nd.op_params[1] = 11
	*(*C.float)(unsafe.Pointer(&nd.op_params[2])) = C.float(eps)
	nd.src[1] = hh
	nd.src[2] = m
	nd.src[3] = dh
	nd.src[4] = dm
	return nd
}

// RelAttendTokens is RelAttend for a prompt's queries in the tokens' order
// (engine.RelTokensAttention), MEMDOORLLM_GGML_REL_TOKENS=1 (a default for
// Inkling 2 on CUDA, finding 206): the rows by
// flash attention, q read through a view and the output left as ggml's
// flash attention writes it, each token's heads together. vLLM's attention
// takes and gives (T, H, D) the same way. RelAttend's rows copy q into the
// heads' order, and the output out of it and back (three copies a layer).
func (b *Backend) RelAttendTokens(q, k, v, rel, relProj, sinks engine.Tensor, pos, window int, scale, relScale float32) engine.Tensor {
	if envvar.Getenv("MEMDOORLLM_GGML_REL_TOKENS") != "1" {
		return nil
	}
	tq, tp := as(q), as(relProj)
	if len(tq.shape) != 4 || tq.shape[1] < 2 {
		return nil
	}
	dr, R1 := tp.shape[0], tp.shape[1]
	proj := b.madeOf(tp, fmt.Sprintf("T*%g", relScale), func(v []float32) ([]float32, []int) {
		out := make([]float32, len(v))
		for k := 0; k < dr; k++ {
			for n := 0; n < R1; n++ {
				out[n*dr+k] = v[k*R1+n] * relScale
			}
		}
		return out, []int{R1, dr}
	})
	return b.relAttendRows(tq, as(k), as(v), as(rel), tp, proj, as(sinks), pos, window, scale, relScale, true)
}

var _ engine.RelTokensAttention = (*Backend)(nil)
