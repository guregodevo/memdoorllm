//go:build ggml

package ggml

/*
#cgo linux LDFLAGS: -ldl
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // RTLD_DEFAULT on glibc
#endif
#include <dlfcn.h>
#include <stddef.h>
#include "ggml.h"

// memdoorllm_conv_update_patched reports whether the ggml-cuda this process
// loaded has scripts/ggml-patches/conv-update.py: its exported marker.
static int memdoorllm_conv_update_marker(const char *marker) {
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

static int memdoorllm_conv_update_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_conv_update_v1"); }

// memdoorllm_conv_update_skips reports whether the patch skips rows: a negative
// slot, or a row off in an f32 mask.
static int memdoorllm_conv_update_skips(void) { return memdoorllm_conv_update_marker("memdoorllm_conv_update_v2"); }

// memdoorllm_conv_update_windows reports whether the patch shifts a window of
// K inputs, its channels and taps at any stride.
static int memdoorllm_conv_update_windows(void) { return memdoorllm_conv_update_marker("memdoorllm_conv_update_v3"); }

// memdoorllm_conv_update_plus reports whether the patch adds a residual to its
// result (src4).
static int memdoorllm_conv_update_plus(void) { return memdoorllm_conv_update_marker("memdoorllm_conv_update_v4"); }

// memdoorllm_fattn_live_patched reports whether the library has
// scripts/ggml-patches/fattn-live.py.
static int memdoorllm_fattn_live_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_fattn_live_v1"); }

// memdoorllm_route_patched reports whether the library has
// scripts/ggml-patches/route.py.
static int memdoorllm_route_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_route_v1"); }

// memdoorllm_route_one_patched reports whether route.py's mode 7, the
// choice and the weights in one kernel, is in.
static int memdoorllm_route_one_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_route_v2"); }

// memdoorllm_route_scores_patched reports whether route.py's kernels take
// the score of a logit from op_params[3].
static int memdoorllm_route_scores_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_route_v3"); }

// memdoorllm_rel_one_patched reports whether the library has
// scripts/ggml-patches/rel-one.py.
static int memdoorllm_rel_one_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_rel_one_v1"); }

// memdoorllm_gate_tail_patched reports whether the library has
// scripts/ggml-patches/gate-tail.py.
static int memdoorllm_gate_tail_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_gate_tail_v1"); }

// memdoorllm_gate_down_patched reports whether the library has
// scripts/ggml-patches/gate-down.py.
static int memdoorllm_gate_down_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_gate_down_v1"); }

// memdoorllm_conv_taps_patched reports whether the library has
// scripts/ggml-patches/conv-taps.py.
static int memdoorllm_conv_taps_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_conv_taps_v1"); }

// memdoorllm_tail_norm_patched reports whether the library has
// scripts/ggml-patches/tail-norm.py.
static int memdoorllm_tail_norm_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_tail_norm_v1"); }

// memdoorllm_conv_add_patched reports whether the library has
// scripts/ggml-patches/conv-add.py.
static int memdoorllm_conv_add_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_conv_add_v1"); }

// memdoorllm_cell_attn_patched reports whether the library has
// scripts/ggml-patches/cell-attn.py.
static int memdoorllm_cell_attn_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_cell_attn_v1"); }

// memdoorllm_cell_unit_patched reports whether the library has
// scripts/ggml-patches/cell-attn.py's unit mode.
static int memdoorllm_cell_unit_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_cell_unit_v1"); }

// memdoorllm_kv_write_patched reports whether the library has
// scripts/ggml-patches/kv-write.py.
static int memdoorllm_kv_write_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_kv_write_v1"); }

// memdoorllm_conv_add_dyn_patched reports whether conv-add.py takes a
// filter each token adds (src4).
static int memdoorllm_conv_add_dyn_patched(void) { return memdoorllm_conv_update_marker("memdoorllm_conv_add_v2"); }

// memdoorllm_graph_uid gives g a uid of its own where the library has
// scripts/ggml-patches/graph-uid.py: 1 when it did, 0 without the patch.
static int memdoorllm_graph_uid(struct ggml_cgraph *g) {
	const char *names[] = {"libggml-cuda.so", "libggml-cuda.so.0", NULL};
	for (int i = 0; names[i] != NULL; i++) {
		void *h = dlopen(names[i], RTLD_NOW | RTLD_NOLOAD);
		if (h == NULL) continue;
		int (*f)(struct ggml_cgraph *) = (int (*)(struct ggml_cgraph *)) dlsym(h, "memdoorllm_graph_uid_v1");
		dlclose(h);
		if (f != NULL) return f(g);
	}
	int (*f)(struct ggml_cgraph *) = (int (*)(struct ggml_cgraph *)) dlsym(RTLD_DEFAULT, "memdoorllm_graph_uid_v1");
	return f != NULL ? f(g) : 0;
}
*/
import "C"

import (
	"sync"

	"github.com/guregodevo/memdoorllm/envvar"

	"github.com/guregodevo/memdoorllm/engine"
)

// convUpdateOp is op_params[0] of an SSM_CONV node in update mode
// (JANIS_CONV_UPDATE in scripts/ggml-patches/conv-update.py).
const convUpdateOp = 0x4a435550

// convUpdateWanted is MEMDOORLLM_GGML_CONV_UPDATE=1: a decode step's
// convolution is one kernel a layer that reads each row's new input where it
// lies and shifts the row's stored inputs in place, where the backend's ggml
// has the patch (engine.ConvUpdater).
var convUpdateWanted = envvar.Getenv("MEMDOORLLM_GGML_CONV_UPDATE") == "1"

// SetConvUpdate sets MEMDOORLLM_GGML_CONV_UPDATE for the graphs built from now on
// and returns the value it replaces: for tests and measurements.
func SetConvUpdate(on bool) bool {
	old := convUpdateWanted
	convUpdateWanted = on
	return old
}

// convUpdatePatched reports whether this backend's ggml runs the update
// mode: a CUDA backend whose library exports the patch's marker. An
// unpatched SSM_CONV asserts on the node, so it is never built without it.
func (b *Backend) convUpdatePatched() bool {
	b.convOnce.Do(func() {
		b.convPatched = !b.cpu && C.memdoorllm_conv_update_patched() == 1
		b.convSkips = b.convPatched && C.memdoorllm_conv_update_skips() == 1
		b.convWindows = b.convPatched && C.memdoorllm_conv_update_windows() == 1
		b.convPlus = b.convWindows && C.memdoorllm_conv_update_plus() == 1
	})
	return b.convPatched
}

// ConvUpdates reports whether this backend runs ConvUpdate's op (its ggml
// has the patch), whatever MEMDOORLLM_GGML_CONV_UPDATE says: for tests.
func (b *Backend) ConvUpdates() bool { return b.convUpdatePatched() }

// ConvUpdateSkips reports whether ConvUpdate's op skips rows (a negative
// slot, a row off in a mask): for tests.
func (b *Backend) ConvUpdateSkips() bool { return b.convUpdatePatched() && b.convSkips }

// ConvUpdate is one decode token a row convolved with the row's stored
// inputs, the stored inputs then shifted in place (engine.ConvUpdater): pool
// [N, K-1, width] holds them, x's rows hold the new inputs at
// x[..., off:off+width], one row a decode row ([B, 1, ·] or [1, B, ·]), w is
// the conv's [width, K, 1] weight, and slots, nil for rows 0..B-1, names each
// row's slot in pool (int32 [B], a negative slot a row to skip), or the rows
// on (f32, B elements: 1 on, 0 a row to skip, row b in slot b). A skipped
// row's result is 0 and its stored inputs stay. The result is [B, 1,
// width], before the activation. nil when MEMDOORLLM_GGML_CONV_UPDATE is off,
// the backend has no patch (or none that skips rows, for a mask), or pool
// is not a buffer of its own to write into.
func (b *Backend) ConvUpdate(pool, x engine.Tensor, off, width int, w, slots engine.Tensor) engine.Tensor {
	if !convUpdateWanted || !b.convUpdatePatched() {
		return nil
	}
	tp, tx, tw := as(pool), as(x), as(w)
	if tp.dt != engine.F32 || !ownsBuffer(tp) || len(tp.shape) != 3 || tp.shape[2] != width {
		return nil
	}
	K := tw.shape[1]
	if tp.shape[1] != K-1 || (K != 3 && K != 4) {
		return nil
	}
	xs := tx.shape
	inner := xs[len(xs)-1]
	B := numel(xs) / inner
	if off+width > inner || (slots == nil && B > tp.shape[0]) {
		return nil
	}
	inputs := []*tensor{tp, tx, tw}
	var ts *tensor
	if slots != nil {
		ts = as(slots)
		mask := ts.dt == engine.F32
		if (ts.dt != engine.I32 && !mask) || numel(ts.shape) != B || (mask && (!b.convSkips || B > tp.shape[0])) {
			return nil
		}
		inputs = append(inputs, ts)
	}
	return b.op(engine.F32, []int{B, 1, width}, inputs, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xx := contig(ctx, f32(ctx, tx))
		x2 := C.ggml_reshape_2d(ctx, xx, C.int64_t(inner), C.int64_t(B))
		c := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tw)), C.int64_t(K), C.int64_t(width))
		r := C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F32, C.int64_t(width), 1, C.int64_t(B))
		r.op = C.GGML_OP_SSM_CONV
		r.src[0] = tp.t
		r.src[1] = c
		r.src[2] = x2
		if ts != nil {
			r.src[3] = ts.t
		}
		r.op_params[0] = C.int32_t(convUpdateOp)
		r.op_params[1] = C.int32_t(off)
		return r
	})
}

// convWindow is MEMDOORLLM_GGML_CONV_WINDOW=1: a decode step of a batch's
// rows shifts each row's convolution window in place and convolves it in
// one kernel (ShiftConvTaps), as vLLM's short convolution, where the
// backend's ggml has the patch's window mode.
func convWindow() bool { return envvar.Getenv("MEMDOORLLM_GGML_CONV_WINDOW") == "1" }

// ShiftConvTaps is ShiftIn then ConvTaps in one kernel: window [B, C, K]
// holds each row's last K inputs (newest last), x the new input of its
// first rows ([1, rows, C] or [rows, 1, C], rows <= B). The windows of
// those rows are shifted in place, the oldest input dropped and x's
// appended, and the result is [1, rows, C], ConvTaps of the shifted
// windows. nil when MEMDOORLLM_GGML_CONV_WINDOW is off, the backend has no
// window mode, or window is not a buffer of its own to write into.
func (b *Backend) ShiftConvTaps(window, x, taps engine.Tensor) engine.Tensor {
	return b.shiftConvTaps(window, x, taps, nil)
}

// ShiftConvTapsPlus is ShiftConvTaps with plus ([1, rows, C], float32)
// added to its result in the same kernel: plus + the convolution, the bits
// of an Add after it, with no kernel and no pass of its own. nil where
// ShiftConvTaps is, when MEMDOORLLM_GGML_CONV_PLUS is 0, or when the
// backend's ggml has no residual in its window mode.
func (b *Backend) ShiftConvTapsPlus(window, x, taps, plus engine.Tensor) engine.Tensor {
	if plus == nil || !convPlus() || !b.convUpdatePatched() || !b.convPlus {
		return nil
	}
	return b.shiftConvTaps(window, x, taps, as(plus))
}

// convPlus is MEMDOORLLM_GGML_CONV_PLUS, on unless 0: a decode step's
// residual is added inside its short convolution (ShiftConvTapsPlus).
func convPlus() bool { return envvar.Getenv("MEMDOORLLM_GGML_CONV_PLUS") != "0" }

func (b *Backend) shiftConvTaps(window, x, taps engine.Tensor, tp *tensor) engine.Tensor {
	if !convWindow() || !b.convUpdatePatched() || !b.convWindows {
		return nil
	}
	tw, tx := as(window), as(x)
	if tw.dt != engine.F32 || !ownsBuffer(tw) || len(tw.shape) != 3 {
		return nil
	}
	B, C_, K := tw.shape[0], tw.shape[1], tw.shape[2]
	rows := numel(tx.shape) / C_
	if (K != 3 && K != 4) || tx.shape[len(tx.shape)-1] != C_ || rows > B {
		return nil
	}
	if tp != nil && (tp.dt != engine.F32 || numel(tp.shape) != rows*C_) {
		return nil
	}
	w := b.convTapsWeight(as(taps), C_, K)
	if w == nil {
		return nil
	}
	return b.op(engine.F32, []int{1, rows, C_}, []*tensor{tw, tx, w, tp}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		r := C.ggml_new_tensor_3d(ctx, C.GGML_TYPE_F32, C.int64_t(C_), 1, C.int64_t(rows))
		r.op = C.GGML_OP_SSM_CONV
		r.src[0] = C.ggml_permute(ctx, tw.t, 1, 0, 2, 3) // ne (C, K, B): the taps by nb[1]
		r.src[1] = C.ggml_reshape_2d(ctx, w.t, C.int64_t(K), C.int64_t(C_))
		r.src[2] = C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(C_), C.int64_t(rows))
		if tp != nil {
			r.src[4] = C.ggml_reshape_2d(ctx, contig(ctx, tp.t), C.int64_t(C_), C.int64_t(rows))
		}
		r.op_params[0] = C.int32_t(convUpdateOp)
		return C.ggml_reshape_3d(ctx, r, C.int64_t(C_), C.int64_t(rows), 1)
	})
}

// graphUID is MEMDOORLLM_GGML_GRAPH_UID=1: a recorded step's graph gets a
// uid of its own once, and ggml-cuda then launches its CUDA graph without
// comparing every node with the capture first (scripts/ggml-patches/
// graph-uid.py). A recorded step's nodes are built once and never written
// again: a run changes what its inputs hold, not the graph.
func graphUID() bool { return envvar.Getenv("MEMDOORLLM_GGML_GRAPH_UID") == "1" }

// staticGraph marks g as a graph whose nodes do not change between two
// computes (graphUID): false on the CPU, or with a ggml without the patch,
// where every compute compares as before.
func (b *Backend) staticGraph(g *C.struct_ggml_cgraph) bool {
	return !b.cpu && graphUID() && C.memdoorllm_graph_uid(g) == 1
}

// graphUIDPatched reports whether the ggml-cuda this process loaded has
// scripts/ggml-patches/graph-uid.py: for the tests.
func graphUIDPatched() bool { return C.memdoorllm_graph_uid(nil) == 1 }

// The markers of the patches the graph builders ask for, looked up once a
// process: each lookup is a dlopen, a dlsym and a dlclose, and the
// builders asked on every node they built, 0.34 s of a 12 s CPU profile of
// bursts of 8 prompts of 1,139 tokens on Inkling 2 Mini, with the device
// waiting (RTX 5090). The library does not change once loaded, and a
// backend not on the CPU has loaded it.
var (
	routeMarker      = sync.OnceValue(func() bool { return C.memdoorllm_route_patched() == 1 })
	routeOneMarker   = sync.OnceValue(func() bool { return C.memdoorllm_route_one_patched() == 1 })
	routeScoreMarker = sync.OnceValue(func() bool { return C.memdoorllm_route_scores_patched() == 1 })
	relOneMarker     = sync.OnceValue(func() bool { return C.memdoorllm_rel_one_patched() == 1 })
	gateTailMarker   = sync.OnceValue(func() bool { return C.memdoorllm_gate_tail_patched() == 1 })
	gateDownMarker   = sync.OnceValue(func() bool { return C.memdoorllm_gate_down_patched() == 1 })
	convTapsMarker   = sync.OnceValue(func() bool { return C.memdoorllm_conv_taps_patched() == 1 })
	tailNormMarker   = sync.OnceValue(func() bool { return C.memdoorllm_tail_norm_patched() == 1 })
	convAddMarker    = sync.OnceValue(func() bool { return C.memdoorllm_conv_add_patched() == 1 })
	cellAttnMarker   = sync.OnceValue(func() bool { return C.memdoorllm_cell_attn_patched() == 1 })
	cellUnitMarker   = sync.OnceValue(func() bool { return C.memdoorllm_cell_unit_patched() == 1 })
	kvWriteMarker    = sync.OnceValue(func() bool { return C.memdoorllm_kv_write_patched() == 1 })
	convAddDynMarker = sync.OnceValue(func() bool { return C.memdoorllm_conv_add_dyn_patched() == 1 })
	fattnLiveMarker  = sync.OnceValue(func() bool { return C.memdoorllm_fattn_live_patched() == 1 })
)

// routePatched reports whether this backend's ggml has route.py.
func (b *Backend) routePatched() bool { return !b.cpu && routeMarker() }

func (b *Backend) routeOnePatched() bool { return !b.cpu && routeOneMarker() }

func (b *Backend) routeScoresPatched() bool { return !b.cpu && routeScoreMarker() }

// relOnePatched reports whether this backend's ggml has rel-one.py.
func (b *Backend) relOnePatched() bool { return !b.cpu && relOneMarker() }

// gateTailPatched reports whether this backend's ggml has gate-tail.py.
func (b *Backend) gateTailPatched() bool { return !b.cpu && gateTailMarker() }

// gateDownPatched reports whether this backend's ggml has gate-down.py.
func (b *Backend) gateDownPatched() bool { return !b.cpu && gateDownMarker() }

// convTapsPatched reports whether this backend's ggml has conv-taps.py.
func (b *Backend) convTapsPatched() bool { return !b.cpu && convTapsMarker() }

// tailNormPatched reports whether this backend's ggml has tail-norm.py.
func (b *Backend) tailNormPatched() bool { return !b.cpu && tailNormMarker() }

// convAddPatched reports whether this backend's ggml has conv-add.py.
func (b *Backend) convAddPatched() bool { return !b.cpu && convAddMarker() }

func (b *Backend) convAddDynPatched() bool { return !b.cpu && convAddDynMarker() }

func (b *Backend) kvWritePatched() bool { return !b.cpu && kvWriteMarker() }

func (b *Backend) cellAttnPatched() bool { return !b.cpu && cellAttnMarker() }

// cellUnitPatched reports whether this backend's ggml has cell-attn.py's
// unit mode.
func (b *Backend) cellUnitPatched() bool { return !b.cpu && cellUnitMarker() }

// fattnLivePatched reports whether this backend's ggml skips the blocks of
// keys a flash attention's mask hides (scripts/ggml-patches/fattn-live.py):
// for tests; a ggml without it reads every key of a node that asks.
func (b *Backend) fattnLivePatched() bool {
	return !b.cpu && fattnLiveMarker()
}
