//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"strconv"
	"sync/atomic"
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// RelAttendCells is RelAttendPool over keys and values kept as cells every
// row shares (llama.cpp's kv_rows, ggml_flash_attn_ext_rows): kc and vc
// [1, G, cells, D] f16, tensors or a pool of one row (RelPool), and cells (I32 [B, n]) the cell of each of row j's
// n slots. q [B, H, 1, D], rel [B, 1, H, d_rel], sinks [B, 1, H]; idx (I32
// [n]) each slot's column of relProj, hidden (F32 [B, 1, 1, n]) -inf where
// row j's query does not see the slot. It returns [B, H, 1, D].
func (b *Backend) RelAttendCells(q, kc, vc, rel, relProj, sinks, idx, hidden, cells engine.Tensor, scale, relScale float32) engine.Tensor {
	tq, tk, tv, tr, tp, tsk, ti, th, tc := as(q), as(kc), as(vc), as(rel), as(relProj), as(sinks), as(idx), as(hidden), as(cells)
	B, H, D := tq.shape[0], tq.shape[1], tq.shape[3]
	n := tc.shape[1]
	dr, R1 := tp.shape[0], tp.shape[1]
	zero := b.zeroSinks(H)
	rowsOf := b.zeroRows(B)
	proj, projS := b.relProjT(tp, relScale), b.relProjTSinkFor(tp, relScale)
	return b.op(engine.F32, []int{B, H, 1, D}, []*tensor{tq, tk, tv, tr, tp, proj, projS, tsk, ti, th, tc, zero, rowsOf}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cn, cH, cD, cB := C.int64_t(n), C.int64_t(H), C.int64_t(D), C.int64_t(B)
		var pT *C.struct_ggml_tensor
		if proj != nil {
			pT = proj.t
		} else {
			pT = C.ggml_scale(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tp))), C.float(relScale))
		}
		qq := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), cD, 1, cH, cB)
		cellsRows := func() *C.struct_ggml_tensor { return C.ggml_reshape_2d(ctx, tc.t, cn, cB) }
		maskF32 := func() *C.struct_ggml_tensor { return C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, th)), cn, cB) }
		slotBins := func() *C.struct_ggml_tensor { return C.ggml_reshape_1d(ctx, ti.t, cn) }
		if projS != nil && cellAttnBias() {
			rel := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(dr), cH*cB)
			sk := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), 1, cH*cB)
			if nd := b.cellAttn(ctx, qq, cellsOf(tk), cellsOf(tv), cellsRows(), maskF32(), projS.t, slotBins(), scale, rel, sk); nd != nil {
				return nd
			}
		}
		bias := sinkBias(ctx, pT, madeT(projS), tr, tsk, dr, cH*cB)
		bias = C.ggml_reshape_3d(ctx, bias, C.int64_t(R1), cH, cB)
		if nd := b.cellAttn(ctx, qq, cellsOf(tk), cellsOf(tv), cellsRows(), maskF32(), bias, slotBins(), scale, nil, nil); nd != nil {
			return nd
		}
		bins := C.ggml_get_rows(ctx, C.ggml_reshape_2d(ctx, ti.t, cn, 1), rowsOf.t) // ne (n, B)
		mask := C.ggml_cast(ctx, C.ggml_reshape_4d(ctx, th.t, cn, 1, 1, cB), C.GGML_TYPE_F16)
		r := C.ggml_flash_attn_ext_rows(ctx, qq, cellsOf(tk), cellsOf(tv), mask, C.ggml_reshape_2d(ctx, tc.t, cn, cB), C.float(scale), 0, 0)
		C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
		C.ggml_flash_attn_ext_set_sinks(r, zero.t)
		C.ggml_flash_attn_ext_set_bias(r, bias, bins)
		return C.ggml_reshape_4d(ctx, r, cD, 1, cH, cB)
	})
}

// RelReadCells is engine.RelCells' read of n tokens a conversation: one
// ggml_flash_attn_ext_rows whose slice j is conversation j's n queries over
// its cells, so each conversation's keys and values are read once for its
// n queries, not once for each (RelAttendCells with a row a token).
func (b *Backend) RelReadCells(q, kc, vc, rel, relProj, sinks, idx, hidden, cells engine.Tensor, n int, scale, relScale float32) engine.Tensor {
	tq, tk, tv, tr, tp, tsk, ti, th, tc := as(q), as(kc), as(vc), as(rel), as(relProj), as(sinks), as(idx), as(hidden), as(cells)
	L, H, D := tq.shape[0], tq.shape[1], tq.shape[3]
	B, m := tc.shape[0], tc.shape[1]
	dr, R1 := tp.shape[0], tp.shape[1]
	zero := b.zeroSinks(H)
	proj, projS := b.relProjT(tp, relScale), b.relProjTSinkFor(tp, relScale)
	return b.op(engine.F32, []int{L, H, 1, D}, []*tensor{tq, tk, tv, tr, tp, proj, projS, tsk, ti, th, tc, zero}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cn, cm, cH, cD, cB, cL := C.int64_t(n), C.int64_t(m), C.int64_t(H), C.int64_t(D), C.int64_t(B), C.int64_t(L)
		var pT *C.struct_ggml_tensor
		if proj != nil {
			pT = proj.t
		} else {
			pT = C.ggml_scale(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tp))), C.float(relScale))
		}
		bias := sinkBias(ctx, pT, madeT(projS), tr, tsk, dr, cH*cL)
		bias = C.ggml_reshape_3d(ctx, bias, C.int64_t(R1), cH, cL)
		mask := C.ggml_cast(ctx, C.ggml_reshape_4d(ctx, th.t, cm, cn, 1, cB), C.GGML_TYPE_F16)
		// The queries where they are, token after token with the heads of
		// each together: ne (D, n, H, B) through a permuted view.
		qq := C.ggml_permute(ctx, C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), cD, cH, cn, cB), 0, 2, 1, 3)
		r := C.ggml_flash_attn_ext_rows(ctx, qq, cellsOf(tk), cellsOf(tv), mask, C.ggml_reshape_2d(ctx, tc.t, cm, cB), C.float(scale), 0, 0)
		C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
		C.ggml_flash_attn_ext_set_sinks(r, zero.t)
		C.ggml_flash_attn_ext_set_bias(r, bias, C.ggml_reshape_2d(ctx, ti.t, cm, cL))
		// ne (D, H, n, B): each token's heads together, as RelAttendCells'.
		return C.ggml_reshape_4d(ctx, r, cD, 1, cH, cL)
	})
}

// cellsOf is a store of cells as the kernel reads it, ne (D, cells, G, 1):
// a pool's whole buffer, or the tensor.
func cellsOf(t *tensor) *C.struct_ggml_tensor {
	if t.grp != nil {
		return t.grp.base
	}
	return t.t
}

// RelCellsWrite writes k and v [1, B, G, D], row j's at the cell cells
// holds for it (I32 [B]), into a store of cells (a pool of one row, values
// kept as the keys): RelPoolWrite where each row has its own place.
func (b *Backend) RelCellsWrite(kc, vc, k, v, cells engine.Tensor) {
	tkc, tvc, tk, tv, tc := as(kc), as(vc), as(k), as(v), as(cells)
	B, G, D := tk.shape[1], tk.shape[2], tk.shape[3]
	if tvc.grp.vt || tkc.kv8() {
		panic("ggml: a store of cells keeps f16 keys, and values as the keys")
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	ctx := b.rec
	cD, cG, cB := C.int64_t(D), C.int64_t(G), C.int64_t(B)
	rows := func(t *tensor) *C.struct_ggml_tensor {
		// ne (D, G, B, 1) to (D, B, G, 1): a row a cell
		x := f32(ctx, t)
		if !bool(C.ggml_is_contiguous(x)) {
			x = C.ggml_cont(ctx, x) // a copy only of what is not contiguous: 96 kernels a step of 8 rows
		}
		x = C.ggml_reshape_4d(ctx, x, cD, cG, cB, 1)
		if castViews() {
			// set_rows reads the rows through their strides and converts
			// them to f16 as it writes: no reordered copy first (96
			// kernels a step of 40 rows, finding 298).
			return C.ggml_permute(ctx, x, 0, 2, 1, 3)
		}
		return C.ggml_cont(ctx, C.ggml_permute(ctx, x, 0, 2, 1, 3))
	}
	if kvWriteOn() && b.kvWritePatched() {
		if nd := kvWrite(ctx, tk.t, tv.t, tkc.grp.base, tvc.grp.base, tc.t, D, G, B); nd != nil {
			// What the clip and the norm read is held, not their results:
			// a result held is computed though nothing reads it.
			kvWrites.Add(1)
			b.extra = append(b.extra, sited(nd))
			b.extraDeps = append(b.extraDeps, &tensor{deps: tk.deps, via: tk.via}, &tensor{deps: tv.deps, via: tv.via}, tc, tkc, tvc)
			return
		}
	}
	idx := C.ggml_reshape_3d(ctx, tc.t, cB, 1, 1)
	b.extra = append(b.extra, sited(C.ggml_set_rows(ctx, tkc.grp.base, rows(tk), idx)))
	b.extra = append(b.extra, sited(C.ggml_set_rows(ctx, tvc.grp.base, rows(tv), idx)))
	b.extraDeps = append(b.extraDeps, tk, tv, tc, tkc, tvc)
}

// RelCells is an empty store of cells cells (engine.RelCells): a pool of
// one row, f16 keys, and values kept as the keys.
func (b *Backend) RelCells(G, D, cells int) (engine.Tensor, engine.Tensor) {
	shape := []int{1, G, cells, D}
	kc := b.poolBuffer(shape, false, C.GGML_TYPE_F16)
	vc := b.poolBuffer(shape, false, C.GGML_TYPE_F16)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec0 != nil {
		b.rec0.spoil("a store of cells made while a step is recorded")
	}
	if b.rec == nil {
		b.newRec()
	}
	return kc, vc
}

// RelCellsRow is the runs of cells runs (each its first cell and its
// length), one after the other, as a key and a value cache of their own
// whose first token is at position first (engine.RelCells): RelPoolRow
// for a row whose cells are not one run.
func (b *Backend) RelCellsRow(kc, vc engine.Tensor, runs [][2]int, first int) (engine.Tensor, engine.Tensor) {
	if len(runs) == 0 {
		return nil, nil
	}
	return b.poolRunsCache(as(kc), 0, runs, first, false), b.poolRunsCache(as(vc), 0, runs, first, true)
}

// CellsOn reports whether keys and values can be kept as cells: where the
// pool is read by flash attention with the indexed bias (engine.RelCells).
func (b *Backend) CellsOn(D int) bool {
	return b.relFlashPool(D, C.GGML_TYPE_F16)
}

// kvWriteOn is MEMDOORLLM_GGML_KV_WRITE=1, on for Inkling 2 on CUDA
// (defaults.go): a decode step's keys clipped and values normed are written
// into the store of cells by one kernel (scripts/ggml-patches/kv-write.py).
// kvWrites counts the steps written by the one kernel.
var kvWrites atomic.Int64

func kvWriteOn() bool { return envvar.Getenv("MEMDOORLLM_GGML_KV_WRITE") == "1" }

func opF32(t *C.struct_ggml_tensor, i int) float32 {
	return float32(*(*C.float)(unsafe.Pointer(&t.op_params[i])))
}

// unreshaped is t past the reshapes that made it.
func unreshaped(t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	for t.op == C.GGML_OP_RESHAPE {
		t = t.src[0]
	}
	return t
}

// kvWrite is the node that writes k = ggml_scale(ggml_l2_norm(x, eps), s)
// and v = ggml_rms_norm(y, eps) into the stores kc and vc at cells, from
// x and y, ne (D, G, B) with rows of D float32 together; nil when k and v
// are not those.
func kvWrite(ctx *C.struct_ggml_context, k, v, kc, vc, cells *C.struct_ggml_tensor, D, G, B int) *C.struct_ggml_tensor {
	sk, rv := unreshaped(k), unreshaped(v)
	if sk.op != C.GGML_OP_SCALE || opF32(sk, 1) != 0 || rv.op != C.GGML_OP_RMS_NORM {
		return nil
	}
	nk := unreshaped(sk.src[0])
	if nk.op != C.GGML_OP_L2_NORM {
		return nil
	}
	x, y := nk.src[0], rv.src[0]
	fits := func(t *C.struct_ggml_tensor) bool {
		return t._type == C.GGML_TYPE_F32 && t.nb[0] == 4 && int(t.ne[0]) == D && int(t.ne[1]) == G && int(t.ne[2]) == B && t.ne[3] == 1
	}
	if !fits(x) || !fits(y) || D > 128 || D%4 != 0 || y.nb[1]%16 != 0 || y.nb[2]%16 != 0 {
		return nil
	}
	nd := C.ggml_top_k(ctx, x, 1)
	nd.op_params[1] = 9
	*(*C.float)(unsafe.Pointer(&nd.op_params[2])) = C.float(opF32(nk, 0))
	*(*C.float)(unsafe.Pointer(&nd.op_params[3])) = C.float(opF32(sk, 0))
	*(*C.float)(unsafe.Pointer(&nd.op_params[4])) = C.float(opF32(rv, 0))
	nd.src[1], nd.src[2], nd.src[3], nd.src[4] = y, kc, vc, cells
	return nd
}

// cellAttnOn is MEMDOORLLM_GGML_CELL_ATTN=1 (on by default for Inkling 2 on
// CUDA, defaults.go): a decode step's attention over cells by
// scripts/ggml-patches/cell-attn.py, the query heads of a key head reading
// its cells once, the sums in f32 (finding 346).
func cellAttnOn() bool { return envvar.Getenv("MEMDOORLLM_GGML_CELL_ATTN") == "1" }

// cellAttnTarget is the blocks the splits of the slots aim at: two for
// each of an RTX 5090's 170 multiprocessors. At 12 rows that is 4 splits,
// the fastest of 2, 3, 4, 8 and 16 there (finding 346);
// MEMDOORLLM_GGML_CELL_ATTN_SPLITS sets the splits.
const cellAttnTarget = 340

// cellAttnMinSplits is the fewest splits past 21 rows: at 40 rows 2 splits
// lost 1.1% on a burst of 40, 3 none (finding 346).
const cellAttnMinSplits = 3

// cellAttn is the node of cell-attn.py for queries q ne (D, 1, H, B), the
// stores kc and vc ne (D, cells, G), each row's cells ne (n, B), the mask
// ne (n, B) in f32, the bias table ne (R, H, B) and each slot's bin ne (n);
// ne (D, 1, H, B). With rel and sinks, bias is the projection ne (K, R)
// with the sink row (relProjTSink), rel ne (K-1, H*B) and sinks ne (1, H*B):
// the kernel makes each slot's bias from its bin, no table. Nil without the
// patch, off, or for a shape it does not run.
func (b *Backend) cellAttn(ctx *C.struct_ggml_context, q, kc, vc, cells, mask, bias, bins *C.struct_ggml_tensor, scale float32, rel, sinks *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	D, H, B, G, n := int(q.ne[0]), int(q.ne[2]), int(q.ne[3]), int(kc.ne[2]), int(cells.ne[0])
	relK := -1
	if rel != nil {
		relK = int(rel.ne[0])
	}
	if !b.cellAttnFits(D, H, kc, vc, bias, relK) {
		return nil
	}
	S := max(1, min(max(cellAttnMinSplits, (cellAttnTarget+B*G-1)/(B*G)), n/64))
	if v, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_CELL_ATTN_SPLITS")); err == nil && v > 0 {
		S = v
	}
	nd := C.ggml_top_k(ctx, q, C.int(D))
	nd._type = C.GGML_TYPE_F32
	nd.op_params[1] = 10
	*(*C.float)(unsafe.Pointer(&nd.op_params[2])) = C.float(scale)
	nd.op_params[3] = C.int32_t(S)
	nd.src[1], nd.src[2], nd.src[3], nd.src[4], nd.src[5], nd.src[6] = kc, vc, cells, mask, bias, bins
	nd.src[7], nd.src[8] = rel, sinks
	return nd
}

// cellAttnFits reports whether cellAttn makes its node for queries of D
// and H heads over stores kc and vc, with bias as cellAttn's and relK the
// length of rel's rows, -1 for no rel.
func (b *Backend) cellAttnFits(D, H int, kc, vc, bias *C.struct_ggml_tensor, relK int) bool {
	G := int(kc.ne[2])
	return cellAttnOn() && b.cellAttnPatched() && D == 128 && H%G == 0 && map[int]bool{1: true, 2: true, 3: true, 4: true, 8: true}[H/G] &&
		kc._type == C.GGML_TYPE_F16 && vc._type == C.GGML_TYPE_F16 && bool(C.ggml_is_contiguous(bias)) &&
		(relK < 0 || (bias.ne[0] <= cellAttnMaxK && int64(relK) == int64(bias.ne[0])-1))
}

// cellUnit is MEMDOORLLM_GGML_CELL_UNIT=1, on for Inkling 2 on CUDA
// (defaults.go): the cell kernel takes a decode step's queries before their
// clips and the full layers' query scale (RelAttendCellsUnit, finding 359).
func cellUnit() bool { return envvar.Getenv("MEMDOORLLM_GGML_CELL_UNIT") == "1" }

// RelAttendCellsUnit is RelAttendCells for the queries before their clips:
// q [1, B, H, D] and rel [1, B, H, d_rel] f32 as their projections gave
// them, each head's floats together, and tau (F32, B values) the factor of
// row j after the clips, or nil. The cell kernel takes the clips, ggml's
// l2_norm with eps qClip and relClip, and the factor (cell-attn.py's unit
// mode). Nil, nothing recorded, where that kernel does not run (cellUnit
// off, no patch, a shape or layout it does not take): the caller clips the
// queries and calls RelAttendCells.
func (b *Backend) RelAttendCellsUnit(q, kc, vc, rel, relProj, sinks, idx, hidden, cells, tau engine.Tensor, scale, relScale, qClip, relClip float32) engine.Tensor {
	if !cellUnit() || !cellAttnBias() || !b.cellUnitPatched() {
		return nil
	}
	tq, tk, tv, tr, tp, tsk, ti, th, tc := as(q), as(kc), as(vc), as(rel), as(relProj), as(sinks), as(idx), as(hidden), as(cells)
	B, H, D := tq.shape[1], tq.shape[2], tq.shape[3]
	dr := tr.shape[3]
	projS := b.relProjTSinkFor(tp, relScale)
	if projS == nil || tq.dt != engine.F32 || tr.dt != engine.F32 || tq.t.nb[0] != 4 || tq.t.nb[1] != C.size_t(4*D) ||
		tr.t.nb[0] != 4 || tr.t.nb[1] != C.size_t(4*dr) || !b.cellAttnFits(D, H, cellsOf(tk), cellsOf(tv), projS.t, dr) {
		return nil
	}
	ins := []*tensor{tq, tk, tv, tr, tp, projS, tsk, ti, th, tc}
	var tt *tensor
	if tau != nil {
		tt = as(tau)
		if tt.dt != engine.F32 || !bool(C.ggml_is_contiguous(tt.t)) || int(C.ggml_nelements(tt.t)) != B {
			return nil
		}
		ins = append(ins, tt)
	}
	n := tc.shape[1]
	return b.op(engine.F32, []int{B, H, 1, D}, ins, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cn, cH, cD, cB, cR := C.int64_t(n), C.int64_t(H), C.int64_t(D), C.int64_t(B), C.int64_t(dr)
		qq := C.ggml_view_4d(ctx, tq.t, cD, 1, cH, cB, tq.t.nb[1], tq.t.nb[1], tq.t.nb[2], 0)
		rr := C.ggml_view_3d(ctx, tr.t, cR, cH, cB, tr.t.nb[1], tr.t.nb[2], 0)
		sk := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), 1, cH*cB)
		nd := b.cellAttn(ctx, qq, cellsOf(tk), cellsOf(tv), C.ggml_reshape_2d(ctx, tc.t, cn, cB),
			C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, th)), cn, cB), projS.t, C.ggml_reshape_1d(ctx, ti.t, cn), scale, rr, sk)
		if nd == nil {
			panic("ggml: the cell kernel refused what cellAttnFits took")
		}
		nd.op_params[4] = 1
		*(*C.float)(unsafe.Pointer(&nd.op_params[5])) = C.float(qClip)
		*(*C.float)(unsafe.Pointer(&nd.op_params[6])) = C.float(relClip)
		if tt != nil {
			nd.src[9] = tt.t
		}
		return nd
	})
}

// cellAttnMaxK is MEMDOORLLM_CA_MAXK of cell-attn.py: the longest
// projection row the kernel takes.
const cellAttnMaxK = 32

// cellAttnBias is MEMDOORLLM_GGML_CELL_ATTN_BIAS, on unless "0": the cell
// kernel makes each slot's bias from the projection, no table.
func cellAttnBias() bool { return envvar.Getenv("MEMDOORLLM_GGML_CELL_ATTN_BIAS") != "0" }
