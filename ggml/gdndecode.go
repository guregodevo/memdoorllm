//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // RTLD_DEFAULT on glibc
#endif
#include <dlfcn.h>
#include <stddef.h>
#include <string.h>
#include "ggml.h"
#include "ggml-backend.h"

// memdoorllm_gdn_decode_patched reports whether the ggml-cuda this process
// loaded has scripts/ggml-patches/gdn-decode.py: its exported marker.
static int memdoorllm_gdn_decode_marker(const char *marker) {
	const char *names[] = {"libggml-cuda.so", "libggml-cuda.so.0", NULL};
	for (int i = 0; names[i] != NULL; i++) {
		void *h = dlopen(names[i], RTLD_NOW | RTLD_NOLOAD);
		if (h == NULL) continue;
		int (*f)(void) = (int (*)(void)) dlsym(h, marker);
		dlclose(h);
		if (f != NULL) return f();
	}
	int (*g)(void) = (int (*)(void)) dlsym(RTLD_DEFAULT, marker);
	return g != NULL ? g() : 0;
}

static int memdoorllm_gdn_decode_patched(void) { return memdoorllm_gdn_decode_marker("memdoorllm_gdn_decode_v1"); }

// memdoorllm_sample_patched: scripts/ggml-patches/sample.py is in.
static int memdoorllm_sample_patched(void) { return memdoorllm_gdn_decode_marker("memdoorllm_sample_v1"); }

// memdoorllm_gdn_prompt_patched: scripts/ggml-patches/gdn-prompt.py is in.
static int memdoorllm_gdn_prompt_patched(void) { return memdoorllm_gdn_decode_marker("memdoorllm_gdn_prompt_v1"); }

// memdoorllm_gdn_mma_patched: scripts/ggml-patches/gdn-mma.py is in.
static int memdoorllm_gdn_mma_patched(void) { return memdoorllm_gdn_decode_marker("memdoorllm_gdn_mma_v1"); }

// memdoorllm_gdn_decode_holds reports whether the patch takes the rows on and
// held (src4 of the prep mode).
static int memdoorllm_gdn_decode_holds(void) { return memdoorllm_gdn_decode_marker("memdoorllm_gdn_decode_v2"); }

// memdoorllm_set_param_f32 writes a float into a node's op_params at slot i.
static void memdoorllm_set_param_f32(struct ggml_tensor *t, int i, float v) {
	memcpy((char *) t->op_params + i * sizeof(int32_t), &v, sizeof(float));
}
*/
import "C"

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"

	"github.com/guregodevo/memdoorllm/engine"
)

// The modes of an RMS_NORM node's op_params[1]
// (scripts/ggml-patches/gdn-decode.py).
const (
	gdnPrepOp = 0x4a475050
	gdnPostOp = 0x4a47504f
)

// gdnFuseWanted is MEMDOORLLM_GGML_GDN_FUSE=1: a decode step's gated delta net
// layer prepares the scan's inputs in one kernel and its output in another,
// where the backend's ggml has the patch (engine.GatedDeltaDecoder), in
// place of ~18 small ones a layer.
var gdnFuseWanted = envvar.Getenv("MEMDOORLLM_GGML_GDN_FUSE") == "1"

// SetGDNFuse sets MEMDOORLLM_GGML_GDN_FUSE for the graphs built from now on and
// returns the value it replaces: for tests and measurements.
func SetGDNFuse(on bool) bool {
	old := gdnFuseWanted
	gdnFuseWanted = on
	return old
}

// gdnPromptOp is op_params[0] of an SSM_CONV node in prompt mode
// (scripts/ggml-patches/gdn-prompt.py).
const gdnPromptOp = 0x4a475052

// gdnPromptWanted is MEMDOORLLM_GGML_GDN_PROMPT=1: a prompt's gated delta net
// layer runs its conv, SiLU, q and k norm and gates in one kernel, vLLM's
// gdn_prefill_conv in f32 (engine.GatedDeltaPrompter), and its output in the
// fused output op, where the backend's ggml has the patches.
var gdnPromptWanted = envvar.Getenv("MEMDOORLLM_GGML_GDN_PROMPT") == "1"

// SetGDNPrompt sets MEMDOORLLM_GGML_GDN_PROMPT for the graphs built from now on
// and returns the value it replaces: for tests and measurements.
func SetGDNPrompt(on bool) bool {
	old := gdnPromptWanted
	gdnPromptWanted = on
	return old
}

// GDNPromptOn reports whether MEMDOORLLM_GGML_GDN_PROMPT is set and the backend
// runs the prompt op.
func (b *Backend) GDNPromptOn() bool { return gdnPromptWanted && b.GDNPrompts() }

// GDNPrompts reports whether this backend runs the prompt op (its ggml has
// the patch), whatever MEMDOORLLM_GGML_GDN_PROMPT says: for tests.
func (b *Backend) GDNPrompts() bool {
	b.GDNFuses()
	return b.gdnPromptPatched
}

// GatedDeltaPrompt is a prompt's S tokens through a gated delta net layer's
// conv and scan (engine.GatedDeltaPrompter): whole [1, S, inner] the fused
// projection (the conv's input from element 0, the decay's input at offA,
// the write's at offB), tail [1, 3, C] the stored conv inputs, newTail a
// buffer of its own [1, 3, C] the last 3 inputs are written into, w the
// conv's [C, 4, 1] weight, state [1, Hv, D, D]. It returns y [1, S, Hv, D]
// and the new state. ok false, nothing built, when MEMDOORLLM_GGML_GDN_PROMPT is
// off, the backend has no patch, or the shapes are not the kernel's (D 128,
// a conv of 4 taps, rows of 4-float multiples).
func (b *Backend) GatedDeltaPrompt(whole, tail, newTail, w engine.Tensor, offA, offB int, dtBias, negA, state engine.Tensor, Hk, Hv, D int) (y, st engine.Tensor, ok bool) {
	if !gdnPromptWanted || !b.GDNPrompts() || D != 128 || Hv%Hk != 0 {
		return nil, nil, false
	}
	tx, tt, tn, tw, td, ta, ts := as(whole), as(tail), as(newTail), as(w), as(dtBias), as(negA), as(state)
	C := (2*Hk + Hv) * D
	inner := tx.shape[len(tx.shape)-1]
	S := numel(tx.shape) / inner
	if tx.dt != engine.F32 || tt.dt != engine.F32 || tn.dt != engine.F32 || td.dt != engine.F32 || ta.dt != engine.F32 ||
		inner%4 != 0 || numel(tt.shape) != 3*C || numel(tn.shape) != 3*C || !ownsBuffer(tn) || tw.shape[1] != 4 ||
		offA+Hv > inner || offB+Hv > inner || numel(ts.shape) != Hv*D*D {
		return nil, nil, false
	}
	n := S * Hv * D
	prep := b.op(engine.F32, []int{3*n + 2*S*Hv}, []*tensor{tx, tt, tn, tw, td, ta}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		r := C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_F32, C.int64_t(3*n+2*S*Hv))
		r.op = C.GGML_OP_SSM_CONV
		r.src[0] = contig(ctx, tt.t)
		r.src[1] = C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tw)), 4, C.int64_t(C))
		r.src[2] = C.ggml_reshape_2d(ctx, contig(ctx, tx.t), C.int64_t(inner), C.int64_t(S))
		r.src[3], r.src[4], r.src[5] = contig(ctx, td.t), contig(ctx, ta.t), tn.t
		r.op_params[0] = C.int32_t(gdnPromptOp)
		r.op_params[2], r.op_params[3] = C.int32_t(offA), C.int32_t(offB)
		r.op_params[4], r.op_params[5] = C.int32_t(Hk), C.int32_t(Hv)
		C.memdoorllm_set_param_f32(r, 6, C.float(1/math.Sqrt(float64(D))))
		C.memdoorllm_set_param_f32(r, 7, 1e-6)
		return r
	})
	tp := as(prep)
	rows := S + D
	res := b.op(engine.F32, []int{rows, Hv * D}, []*tensor{tp, ts}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		es := C.size_t(4)
		view := func(off, d, heads int) *C.struct_ggml_tensor {
			return C.ggml_view_4d(ctx, tp.t, C.int64_t(d), C.int64_t(heads), C.int64_t(S), 1,
				C.size_t(d)*es, C.size_t(d*heads)*es, C.size_t(S*d*heads)*es, C.size_t(off)*es)
		}
		sh := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, ts)), C.int64_t(D), C.int64_t(D), C.int64_t(Hv), 1)
		r := C.ggml_gated_delta_net_ext(ctx, view(0, D, Hv), view(n, D, Hv), view(2*n, D, Hv), view(3*n, 1, Hv), view(3*n+S*Hv, 1, Hv), sh, nil, nil, nil, nil, false)
		gdnKernel(r, S)
		return r
	})
	gdnFused++
	return b.Reshape(b.Slice(res, 0, 0, S), 1, S, Hv, D), b.Reshape(b.Slice(res, 0, S, rows), 1, Hv, D, D), true
}

// gdnFused counts the fused decode ops built: for tests.
var gdnFused int

// GDNFused is how many fused decode ops have been built since the start.
func GDNFused() int { return gdnFused }

// sampleIn reports whether this ggml draws tokens on the device
// (scripts/ggml-patches/sample.py). The patches' markers are read once, by
// GDNFuses: a model with no gated delta layer never asked, and drew on the host.
func (b *Backend) sampleIn() bool {
	b.GDNFuses()
	return b.samplePatched
}

// GDNFuses reports whether this backend runs the fused decode ops (its
// ggml has the patch), whatever MEMDOORLLM_GGML_GDN_FUSE says: for tests.
func (b *Backend) GDNFuses() bool {
	b.gdnFuseOnce.Do(func() {
		b.gdnFusePatched = !b.cpu && C.memdoorllm_gdn_decode_patched() == 1
		b.gdnFuseHolds = b.gdnFusePatched && C.memdoorllm_gdn_decode_holds() == 1
		b.gdnPromptPatched = !b.cpu && C.memdoorllm_gdn_prompt_patched() == 1
		b.gdnMMAPatched = !b.cpu && C.memdoorllm_gdn_mma_patched() == 1
		b.samplePatched = !b.cpu && C.memdoorllm_sample_patched() == 1
	})
	return b.gdnFusePatched
}

// GatedDeltaDecode is one decode token a row through the scan, its inputs
// prepared in one kernel (engine.GatedDeltaDecoder): conv [B, 1, 2*Hk*D +
// Hv*D] is the conv's output after its SiLU, whole's rows the fused
// projection with the decay's input at offA and the write's at offB (Hv
// each), dtBias and negA [Hv], state the rows' states [N >= B, Hv, D, D]:
// with more rows than conv's, a stack whose first B rows are scanned. on,
// not nil, is the rows on (1) and held (0), B values: a held row's decay
// is 1 and its write 0, which leave its state. It returns y [B, 1, Hv, D]
// and the new state (state itself when written in place, else [B, Hv, D,
// D]), as GatedDeltaConvScan with logG = softplus(a + dtBias) * negA and
// beta = sigmoid(b) does: the same values. ok false, nothing built, when
// MEMDOORLLM_GGML_GDN_FUSE is off or the backend has no patch.
func (b *Backend) GatedDeltaDecode(conv, whole engine.Tensor, offA, offB int, dtBias, negA, state, on engine.Tensor, Hk, Hv, D int) (y, st engine.Tensor, ok bool) {
	if !gdnFuseWanted || !b.GDNFuses() || (on != nil && !b.gdnFuseHolds) {
		return nil, nil, false
	}
	tc, tx, td, tn, ts := as(conv), as(whole), as(dtBias), as(negA), as(state)
	var to *tensor
	if on != nil {
		to = as(on)
		if to.dt != engine.F32 || numel(to.shape) != tc.shape[0] {
			return nil, nil, false
		}
	}
	B, Cn := tc.shape[0], tc.shape[len(tc.shape)-1]
	inner := tx.shape[len(tx.shape)-1]
	if len(tc.shape) != 3 || tc.shape[1] != 1 || Cn != 2*Hk*D+Hv*D || Hv%Hk != 0 || Hv > 256 || D > 256 ||
		numel(tx.shape)/inner != B || offA+Hv > inner || offB+Hv > inner || numel(td.shape) != Hv || numel(tn.shape) != Hv ||
		tc.dt != engine.F32 || tx.dt != engine.F32 || td.dt != engine.F32 || tn.dt != engine.F32 || ts.shape[0] < B {
		return nil, nil, false
	}
	gdnFused++
	per := 2*Hv*D + 2*Hv
	prepIn := []*tensor{tc, tx, td, tn}
	if to != nil {
		prepIn = append(prepIn, to)
	}
	prep := b.op(engine.F32, []int{B * per}, prepIn, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		c2 := C.ggml_reshape_2d(ctx, contig(ctx, tc.t), C.int64_t(Cn), C.int64_t(B))
		x2 := C.ggml_reshape_2d(ctx, contig(ctx, tx.t), C.int64_t(inner), C.int64_t(B))
		r := C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_F32, C.int64_t(B*per))
		r.op = C.GGML_OP_RMS_NORM
		r.src[0], r.src[1], r.src[2], r.src[3] = c2, x2, contig(ctx, td.t), contig(ctx, tn.t)
		if to != nil {
			r.src[4] = contig(ctx, to.t)
		}
		C.memdoorllm_set_param_f32(r, 0, 1e-6)
		r.op_params[1] = C.int32_t(gdnPrepOp)
		r.op_params[2], r.op_params[3] = C.int32_t(offA), C.int32_t(offB)
		r.op_params[4], r.op_params[5], r.op_params[6] = C.int32_t(Hk), C.int32_t(Hv), C.int32_t(D)
		C.memdoorllm_set_param_f32(r, 7, C.float(1/math.Sqrt(float64(D))))
		return r
	})
	tp := as(prep)
	keys := 2 * Hk * D
	rows := B + D*B
	inPlace := b.gdnInPlaceFor(ts)
	res := b.op(engine.F32, []int{rows, Hv * D}, []*tensor{tp, tc, ts}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		es := C.size_t(4)
		qkRow := C.size_t(2*Hv*D) * es
		half := func(off int) *C.struct_ggml_tensor {
			return C.ggml_view_4d(ctx, tp.t, C.int64_t(D), C.int64_t(Hv), 1, C.int64_t(B), C.size_t(D)*es, qkRow, qkRow, C.size_t(off)*es)
		}
		gate := func(off int) *C.struct_ggml_tensor {
			return C.ggml_view_4d(ctx, tp.t, 1, C.int64_t(Hv), 1, C.int64_t(B), es, C.size_t(Hv)*es, C.size_t(Hv)*es, C.size_t(off)*es)
		}
		x := C.ggml_reshape_2d(ctx, contig(ctx, tc.t), C.int64_t(Cn), C.int64_t(B))
		vh := C.ggml_view_4d(ctx, x, C.int64_t(D), C.int64_t(Hv), 1, C.int64_t(B), C.size_t(D)*x.nb[0], x.nb[1], x.nb[1], C.size_t(keys)*C.size_t(x.nb[0]))
		var sh *C.struct_ggml_tensor
		if all := contig(ctx, f32(ctx, ts)); ts.shape[0] > B {
			// The stack's first B rows (engine.PrefixWriter).
			sh = C.ggml_view_4d(ctx, all, C.int64_t(D), C.int64_t(D), C.int64_t(Hv), C.int64_t(B), C.size_t(D)*all.nb[0], C.size_t(D*D)*all.nb[0], C.size_t(D*D*Hv)*all.nb[0], 0)
			if all == ts.t && ts.t.data != nil {
				C.ggml_backend_view_init(sh)
			}
		} else {
			sh = C.ggml_reshape_4d(ctx, all, C.int64_t(D), C.int64_t(D), C.int64_t(Hv), C.int64_t(B))
		}
		r := C.ggml_gated_delta_net_ext(ctx, half(0), half(Hv*D), vh, gate(B*2*Hv*D), gate(B*2*Hv*D+B*Hv), sh, nil, nil, nil, nil, false)
		if inPlace {
			r.op_params[gdnInPlaceParam] = 1 // the new state into ts (gdnInPlace)
		}
		return r
	})
	y = b.Reshape(b.Slice(res, 0, 0, B), B, 1, Hv, D)
	if inPlace {
		return y, state, true
	}
	return y, b.Reshape(b.Slice(res, 0, B, rows), B, Hv, D, D), true
}

// GatedDeltaOutput is silu(z) * RMSNorm(y, w, eps) in one kernel
// (engine.GatedDeltaDecoder): y [.., Hv, D] the scan's output for B rows,
// whole's rows the fused projection with the gate z (Hv*D values) at offZ,
// w the norm's weight [D]. The result is [1, B, Hv, D]; nil when
// MEMDOORLLM_GGML_GDN_FUSE is off or the backend has no patch.
func (b *Backend) GatedDeltaOutput(y, whole engine.Tensor, offZ int, w engine.Tensor, eps float32, Hv, D int) engine.Tensor {
	if !gdnFuseWanted || !b.GDNFuses() {
		return nil
	}
	ty, tx, tw := as(y), as(whole), as(w)
	inner := tx.shape[len(tx.shape)-1]
	B := numel(tx.shape) / inner
	if numel(ty.shape) != B*Hv*D || numel(tw.shape) != D || offZ+Hv*D > inner || D > 256 ||
		ty.dt != engine.F32 || tx.dt != engine.F32 || tw.dt != engine.F32 {
		return nil
	}
	gdnFused++
	return b.op(engine.F32, []int{1, B, Hv, D}, []*tensor{ty, tx, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		y3 := C.ggml_reshape_3d(ctx, contig(ctx, ty.t), C.int64_t(D), C.int64_t(Hv), C.int64_t(B))
		x2 := C.ggml_reshape_2d(ctx, contig(ctx, tx.t), C.int64_t(inner), C.int64_t(B))
		r := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F32, C.int64_t(D), C.int64_t(Hv), C.int64_t(B), 1)
		r.op = C.GGML_OP_RMS_NORM
		r.src[0], r.src[1], r.src[2] = y3, x2, contig(ctx, tw.t)
		C.memdoorllm_set_param_f32(r, 0, C.float(eps))
		r.op_params[1] = C.int32_t(gdnPostOp)
		r.op_params[2] = C.int32_t(offZ)
		r.op_params[5], r.op_params[6] = C.int32_t(Hv), C.int32_t(D)
		return r
	})
}
