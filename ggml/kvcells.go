//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import "github.com/guregodevo/memdoorllm/engine"

// RelAttendCells is RelAttendPool over keys and values kept as cells every
// row shares (llama.cpp's kv_rows, ggml_flash_attn_ext_rows): kc and vc
// [1, G, cells, D] f16, and cells (I32 [B, n]) the cell of each of row j's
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
	return b.op(engine.F32, []int{B, H, 1, D}, []*tensor{tq, tk, tv, tr, tp, tsk, ti, th, tc, zero, rowsOf}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cn, cH, cD, cB := C.int64_t(n), C.int64_t(H), C.int64_t(D), C.int64_t(B)
		pT := C.ggml_scale(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tp))), C.float(relScale))
		bias := C.ggml_mul_mat(ctx, pT, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(dr), cH*cB))
		bias = C.ggml_sub(ctx, bias, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), 1, cH*cB))
		bias = C.ggml_reshape_3d(ctx, bias, C.int64_t(R1), cH, cB)
		bins := C.ggml_get_rows(ctx, C.ggml_reshape_2d(ctx, ti.t, cn, 1), rowsOf.t) // ne (n, B)
		mask := C.ggml_cast(ctx, C.ggml_reshape_4d(ctx, th.t, cn, 1, 1, cB), C.GGML_TYPE_F16)
		qq := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), cD, 1, cH, cB)
		r := C.ggml_flash_attn_ext_rows(ctx, qq, tk.t, tv.t, mask, C.ggml_reshape_2d(ctx, tc.t, cn, cB), C.float(scale), 0, 0)
		C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
		C.ggml_flash_attn_ext_set_sinks(r, zero.t)
		C.ggml_flash_attn_ext_set_bias(r, bias, bins)
		return C.ggml_reshape_4d(ctx, r, cD, 1, cH, cB)
	})
}
