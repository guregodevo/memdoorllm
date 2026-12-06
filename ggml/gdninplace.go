//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"strconv"

	"github.com/guregodevo/memdoorllm/engine"
)

// gdnInPlaceWanted is MEMDOORLLM_GGML_GDN_INPLACE=1: a recorded batched step's
// gated delta net writes its new states into the carried ones, where the
// backend's ggml does it (scripts/ggml-patches/gdn-inplace.py), instead of
// beside its outputs and copied back: 3.0 GB of copies a step of the 27B at
// 20 rows, 4 ms of 41 (RTX 5090, 2026-11-30).
var gdnInPlaceWanted = envvar.Getenv("MEMDOORLLM_GGML_GDN_INPLACE") == "1"

// gdnTiles is MEMDOORLLM_GGML_GDN_TILES=N: a gated delta net over a prompt
// reads its tokens' q, k, v, g and beta from shared memory, a tile at a
// time, where the backend's ggml does it (scripts/ggml-patches/gdn-tiles.py):
// the same results. 1 is the layout used; 2-5 other block layouts, for
// measuring; 6 and 7 a column's rows held in 4 or 8 lanes, summed in
// another order (results within rounding of the kernel's). ggml without
// the patch, the CPU's among them, ignores it.
var gdnTiles = func() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_GDN_TILES"))
	return n
}()

// SetGDNTiles sets MEMDOORLLM_GGML_GDN_TILES for the graphs built from now on
// and returns the value it replaces: for tests and measurements.
func SetGDNTiles(n int) int {
	old := gdnTiles
	gdnTiles = n
	return old
}

// gdnTiled asks r, a gated delta net over T tokens, for the tiled kernel,
// with MEMDOORLLM_GGML_GDN_TILES set and more than one token: a decode step's
// single token gains nothing from a tile. With MEMDOORLLM_GGML_GDN_MMA set and
// 64 tokens or more it asks for llama.cpp's chunked kernel first.
func gdnTiled(r *C.struct_ggml_tensor, T int) {
	if gdnTiles > 0 && T > 1 {
		r.op_params[1] = C.int32_t(gdnTiles)
	}
	if gdnMMAWanted && T >= gdnMMAMinTokens {
		r.op_params[2] = 1
	}
}

// gdnMMAWanted is MEMDOORLLM_GGML_GDN_MMA=1: a gated delta net over a prompt of
// 64 tokens or more runs llama.cpp's chunked kernel (bf16 tensor cores, each
// value a high and a low term), where the backend's ggml has it
// (scripts/ggml-patches/gdn-mma.py) and the GPU and the heads are ones the
// kernel takes; elsewhere the op runs as before.
var gdnMMAWanted = envvar.Getenv("MEMDOORLLM_GGML_GDN_MMA") == "1"

// gdnMMAMinTokens is the kernel's own floor: shorter prompts it leaves to
// the op as before.
const gdnMMAMinTokens = 64

// SetGDNMMA sets MEMDOORLLM_GGML_GDN_MMA for the graphs built from now on and
// returns the value it replaces: for tests and measurements.
func SetGDNMMA(on bool) bool {
	old := gdnMMAWanted
	gdnMMAWanted = on
	return old
}

// GDNMMA reports whether this backend's ggml has the chunked kernel,
// whatever MEMDOORLLM_GGML_GDN_MMA says: for tests.
func (b *Backend) GDNMMA() bool {
	b.GDNFuses()
	return b.gdnMMAPatched
}

// gdnInPlace reports whether this backend's gated delta net writes its
// state in place when asked: a node of 16 values a head, run once with the
// flag, changed the state it read. An unpatched ggml, the CPU's among them,
// leaves it as it was, and the step copies as before. Called before a step
// is recorded (BeginStep, BeginBatchStep): its flush would spoil one.
func (b *Backend) gdnInPlace() bool {
	b.gdnOnce.Do(func() {
		defer func() { b.gdnChecked = true }()
		if !gdnInPlaceWanted || b.cpu {
			return
		}
		const D = 16
		state := make([]float32, D*D)
		for i := range state {
			state[i] = 0.5
		}
		st := as(b.FromFloats(state, 1, 1, D, D))
		b.Pin(st)
		one := func(n int, v float32) engine.Tensor {
			x := make([]float32, n)
			for i := range x {
				x[i] = v
			}
			return b.FromFloats(x, 1, 1, 1, n)
		}
		q, k, v := as(one(D, 0.1)), as(one(D, 0.2)), as(one(D, 0.3))
		g, beta := as(one(1, -0.1)), as(one(1, 0.5))
		y := b.op(engine.F32, []int{1 + D, D}, []*tensor{q, k, v, g, beta, st}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			r := C.ggml_gated_delta_net(ctx,
				C.ggml_reshape_4d(ctx, q.t, D, 1, 1, 1), C.ggml_reshape_4d(ctx, k.t, D, 1, 1, 1),
				C.ggml_reshape_4d(ctx, v.t, D, 1, 1, 1), C.ggml_reshape_4d(ctx, g.t, 1, 1, 1, 1),
				C.ggml_reshape_4d(ctx, beta.t, 1, 1, 1, 1), C.ggml_reshape_4d(ctx, st.t, D, D, 1, 1))
			r.op_params[0] = 1
			return r
		})
		b.Floats(y)
		after := b.Floats(st)
		for i := range after {
			if after[i] != state[i] {
				b.gdnInPlaceOK = true
				break
			}
		}
		b.Unpin(st)
	})
	return b.gdnInPlaceOK
}

// gdnInPlaceFor reports whether a gated delta net reading state may write
// its new state into it: state is a carried state of the step being
// recorded, no row is held (a held row reads the state it came with after
// the scan) or held rows are kept by their gates (engine.HoldByGate), and
// the backend writes in place.
func (b *Backend) gdnInPlaceFor(state *tensor) bool {
	if !gdnInPlaceWanted || b.cpu {
		return false
	}
	b.mu.Lock()
	rs := b.rec0
	carried := false
	if rs != nil && (rs.onB == nil || engine.HoldByGate) {
		for _, c := range rs.carry {
			if c == state {
				carried = true
				break
			}
		}
	}
	b.mu.Unlock()
	return carried && b.gdnChecked && b.gdnInPlaceOK
}
