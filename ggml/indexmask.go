//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"

// memdoorllm_retype names the bytes of the view t in another type of
// elements: a row's bytes stay where they are, its first axis counts them
// in the new type.
static struct ggml_tensor * memdoorllm_retype(struct ggml_tensor * t, enum ggml_type type) {
	int64_t bytes = t->ne[0] * (int64_t) ggml_type_size(t->type);
	t->type  = type;
	t->ne[0] = bytes / (int64_t) ggml_type_size(type);
	t->nb[0] = ggml_type_size(type);
	return t;
}
*/
import "C"

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// IndexMask is an indexer's mask of the keys L queries read, [L, T] of 0
// and -Inf, made on the device from their block scores s [L, nb]: query l,
// at positions[l], reads the k highest of its blocks wholly in its
// past (done = (offset+l+1)/r of them), ties to the lower index, and its
// own unfinished block up to itself (engine.IndexMasker). The set is the
// host's (qwen35's topBlocks), so the mask is the same bits: the k-th
// highest score is the threshold, the blocks above it are read, and of
// those equal to it the first in index order until k are (a cumulative
// sum). Everything stays 0 or 1 until the log at the end.
func (b *Backend) IndexMask(s engine.Tensor, positions []int, T, r, k int) engine.Tensor {
	ts := as(s)
	L, nb := ts.shape[0], ts.shape[1]
	// Each query's blocks done, their tokens, and its past, from its
	// position: in a batched step being recorded, inputs each run fills
	// from the rows' offsets (one query a row).
	of := func(f func(p int) int) func([]int) []float32 {
		return func(ps []int) []float32 {
			out := make([]float32, len(ps))
			for l, p := range ps {
				out[l] = float32(f(p))
			}
			return out
		}
	}
	td := as(b.StepRowFloats(positions, of(func(p int) int { return (p + 1) / r }), L, 1))
	tdr := as(b.StepRowFloats(positions, of(func(p int) int { return (p + 1) / r * r }), L, 1))
	tp := as(b.StepRowFloats(positions, of(func(p int) int { return p + 1 }), L, 1))
	// A prompt's chunk: L > 1 queries at consecutive positions, in a graph
	// of its own (never a recorded step's rows).
	consecutive := L > 1
	for l, p := range positions {
		if p != positions[0]+l {
			consecutive = false
		}
	}
	return b.op(engine.F32, []int{L, T}, []*tensor{ts, td, tdr, tp}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		sv := contig(ctx, f32(ctx, ts)) // ne (nb, L)
		grid := func(t *C.struct_ggml_tensor, like *C.struct_ggml_tensor) *C.struct_ggml_tensor {
			return C.ggml_repeat(ctx, t, like)
		}
		// A block is valid while wholly in the query's past: n < done, and
		// both are whole numbers, so done - n > 0.
		n := C.ggml_reshape_2d(ctx, C.ggml_arange(ctx, 0, C.float(nb), 1), C.int64_t(nb), 1)
		valid := C.ggml_step(ctx, C.ggml_sub(ctx, grid(td.t, sv), grid(n, sv)))
		var sel *C.struct_ggml_tensor
		if nb <= k {
			sel = valid // every block in the past is read
		} else {
			// Invalid blocks score -1, under every score (a ReLU's mean).
			sv = C.ggml_add(ctx, C.ggml_mul(ctx, sv, valid), C.ggml_sub(ctx, valid, C.ggml_fill(ctx, valid, 1)))
			order := C.ggml_argsort(ctx, sv, C.GGML_SORT_ORDER_DESC) // ne (nb, L)
			kth := C.ggml_view_2d(ctx, order, 1, C.int64_t(L), order.nb[1], C.size_t(k-1)*order.nb[0])
			kth = C.ggml_cont(ctx, kth) // ne (1, L)
			// Row l's value at its k-th index: a batched get_rows over rows
			// of one value.
			vals := C.ggml_reshape_3d(ctx, sv, 1, C.int64_t(nb), C.int64_t(L))
			thr := C.ggml_get_rows(ctx, vals, C.ggml_reshape_2d(ctx, kth, 1, C.int64_t(L))) // ne (1, 1, L)
			thr = grid(C.ggml_reshape_2d(ctx, thr, 1, C.int64_t(L)), sv)
			gt := C.ggml_step(ctx, C.ggml_sub(ctx, sv, thr))
			lt := C.ggml_step(ctx, C.ggml_sub(ctx, thr, sv))
			eq := C.ggml_sub(ctx, C.ggml_sub(ctx, C.ggml_fill(ctx, sv, 1), gt), lt)
			// Of the equal ones, those whose rank (1, 2, ...) is at most
			// k less the count above: k + 1 - count - rank > 0.
			above := C.ggml_sum_rows(ctx, gt) // ne (1, L)
			room := grid(C.ggml_sub(ctx, C.ggml_fill(ctx, above, C.float(k+1)), above), sv)
			take := C.ggml_mul(ctx, eq, C.ggml_step(ctx, C.ggml_sub(ctx, room, C.ggml_cumsum(ctx, eq))))
			sel = C.ggml_mul(ctx, C.ggml_add(ctx, gt, take), valid)
		}
		if consecutive {
			// A prompt's chunk: each query's picks over its blocks' r
			// tokens, plus its own unfinished block (done) up to itself,
			// the first (p+1) - done*r of that block's r tokens. 5 passes
			// over [T, L] where the cut below made 15, 1.8 s of a 32k
			// prompt's 10.1 s of kernels on an RTX 3090 (2026-12-22). The
			// same 0 and -Inf.
			nbT := (T + r - 1) / r
			if nbT > nb {
				sel = C.ggml_concat(ctx, sel, C.ggml_fill(ctx, C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, C.int64_t(nbT-nb), C.int64_t(L)), 0), 0)
			}
			nT := C.ggml_reshape_2d(ctx, C.ggml_arange(ctx, 0, C.float(nbT), 1), C.int64_t(nbT), 1)
			d := C.ggml_sub(ctx, grid(td.t, sel), grid(nT, sel)) // done - n, whole numbers
			own := C.ggml_sub(ctx, C.ggml_step(ctx, C.ggml_scale_bias(ctx, d, 1, 0.5)), C.ggml_step(ctx, C.ggml_scale_bias(ctx, d, 1, -0.5)))
			// Token j of the own block is read while j < (p+1) - done*r.
			j := C.ggml_reshape_3d(ctx, C.ggml_arange(ctx, 0, C.float(r), 1), C.int64_t(r), 1, 1)
			m := C.ggml_reshape_3d(ctx, C.ggml_sub(ctx, tp.t, tdr.t), 1, 1, C.int64_t(L))
			upTo := C.ggml_step(ctx, C.ggml_sub(ctx, C.ggml_repeat_4d(ctx, m, C.int64_t(r), 1, C.int64_t(L), 1), j)) // [r, 1, L]
			cells := C.ggml_repeat_4d(ctx, C.ggml_reshape_3d(ctx, own, 1, C.int64_t(nbT), C.int64_t(L)), C.int64_t(r), C.int64_t(nbT), C.int64_t(L), 1)
			cells = C.ggml_add(ctx, C.ggml_mul(ctx, cells, upTo), C.ggml_reshape_3d(ctx, sel, 1, C.int64_t(nbT), C.int64_t(L)))
			cells = C.ggml_reshape_2d(ctx, cells, C.int64_t(nbT*r), C.int64_t(L))
			if nbT*r != T {
				cells = C.ggml_cont(ctx, C.ggml_view_2d(ctx, cells, C.int64_t(T), C.int64_t(L), cells.nb[1], 0))
			}
			return C.ggml_log(ctx, cells)
		}
		// Each block's r tokens, then zeros to T.
		exp := C.ggml_repeat_4d(ctx, C.ggml_reshape_3d(ctx, sel, 1, C.int64_t(nb), C.int64_t(L)), C.int64_t(r), C.int64_t(nb), C.int64_t(L), 1)
		exp = C.ggml_reshape_2d(ctx, C.ggml_cont(ctx, exp), C.int64_t(nb*r), C.int64_t(L))
		if pad := T - nb*r; pad > 0 {
			z := C.ggml_fill(ctx, C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F32, C.int64_t(pad), C.int64_t(L)), 0)
			exp = C.ggml_concat(ctx, exp, z, 0)
		}
		// Token t: its block's pick while t < done*r, else read while t <= p.
		t := C.ggml_reshape_2d(ctx, C.ggml_arange(ctx, 0, C.float(T), 1), C.int64_t(T), 1)
		tg := grid(t, exp)
		inBlocks := C.ggml_step(ctx, C.ggml_sub(ctx, grid(tdr.t, exp), tg))
		causal := C.ggml_step(ctx, C.ggml_sub(ctx, grid(tp.t, exp), tg))
		allowed := C.ggml_add(ctx, C.ggml_mul(ctx, exp, inBlocks), C.ggml_mul(ctx, C.ggml_sub(ctx, C.ggml_fill(ctx, inBlocks, 1), inBlocks), causal))
		return C.ggml_log(ctx, allowed)
	})
}

// MaxPool is the highest of each k values of x's rows, [L, n] -> [L, n/k]
// (engine.MaxPooler): ggml's pool of k.
func (b *Backend) MaxPool(x engine.Tensor, k int) engine.Tensor {
	tx := as(x)
	L, n := tx.shape[0], tx.shape[1]
	if n%k != 0 {
		panic("ggml: a max pool of rows that are no multiple of the pool")
	}
	return b.op(engine.F32, []int{L, n / k}, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_pool_1d(ctx, contig(ctx, f32(ctx, tx)), C.GGML_OP_POOL_MAX, C.int(k), C.int(k), 0) // ne (n/k, L)
	})
}

var _ engine.MaxPooler = (*Backend)(nil)

// RoPEAt is RoPE with token i of x at pos[i] (engine.PositionsRoPE).
func (b *Backend) RoPEAt(x engine.Tensor, dims int, traditional bool, base, scale float32, pos engine.Tensor) engine.Tensor {
	return b.ropeAt(as(x), dims, traditional, base, scale, as(pos), nil)
}

// RowsAt is entry j's row idx[j] of x [B, N, M] -> [B, 1, M] in f32
// (engine.RowGatherer): one batched get_rows, read where x lies.
func (b *Backend) RowsAt(x, idx engine.Tensor) engine.Tensor {
	tx, ti := as(x), as(idx)
	B, M := tx.shape[0], tx.shape[2]
	return b.op(engine.F32, []int{B, 1, M}, []*tensor{tx, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		i := C.ggml_reshape_2d(ctx, contig(ctx, ti.t), 1, C.int64_t(B))
		return C.ggml_get_rows(ctx, tx.t, i) // ne (M, 1, B)
	})
}

var _ engine.RowGatherer = (*Backend)(nil)

// PicksBlocks reports whether a step's indexer picks blocks for a pool's
// attention to mask itself (engine.BlockPicker): with sparseDecode.
func (b *Backend) PicksBlocks() bool { return sparseDecode && !b.cpu }

// PickBlocks is the k highest of each row's blocks wholly in its past
// (engine.BlockPicker): ggml_top_k over the scores, those of the blocks
// not yet done -Inf, and those scores, [B, nb], by which ggml_top_k_mask
// takes a pick of a block not done as none. One radix select where
// IndexMask sorts every row and makes a mask of every token: ~45 kernels a
// layer at 32k tokens.
func (b *Backend) PickBlocks(s engine.Tensor, positions []int, r, k int) (engine.Tensor, engine.Tensor) {
	ts := as(s)
	L, nb := ts.shape[0], ts.shape[1]
	k = min(k, nb)
	td := as(b.StepRowFloats(positions, func(ps []int) []float32 {
		out := make([]float32, len(ps))
		for l, p := range ps {
			out[l] = float32((p + 1) / r)
		}
		return out
	}, L, 1))
	sv := as(b.op(engine.F32, []int{L, nb}, []*tensor{ts, td}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		v := contig(ctx, f32(ctx, ts)) // ne (nb, L)
		n := C.ggml_reshape_2d(ctx, C.ggml_arange(ctx, 0, C.float(nb), 1), C.int64_t(nb), 1)
		valid := C.ggml_step(ctx, C.ggml_sub(ctx, C.ggml_repeat(ctx, td.t, v), C.ggml_repeat(ctx, n, v)))
		return C.ggml_add(ctx, v, C.ggml_log(ctx, valid)) // -Inf where not done
	}))
	picks := b.op(engine.I32, []int{L, k}, []*tensor{sv}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_top_k(ctx, sv.t, C.int(k)) // ne (k, L)
	})
	return picks, sv
}

var _ engine.BlockPicker = (*Backend)(nil)

// StridedScores is q [B, H, D] against rows off, off+r, ... (n of them) of
// the first B rows of the pool keys x [rows, 1, room, D]
// (engine.StridedScorer): one matmul over a strided view of the pool, no
// copy of the rows. A step of Qwen4 at 32k tokens copied its 8,000 block
// keys three times at each indexed layer (a slice made whole, a cast, a
// transpose).
func (b *Backend) StridedScores(q, x engine.Tensor, r, off, n int) engine.Tensor {
	tq, tx := as(q), as(x)
	B, H, D := tq.shape[0], tq.shape[1], tq.shape[2]
	if tx.grp == nil || tx.grp.base == nil || tx.grp.vt {
		panic("ggml: strided scores of a tensor that is not a pool's keys")
	}
	return b.op(engine.F32, []int{B, H, n}, []*tensor{tq, tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		base := tx.grp.base // ne (D, room, 1, rows)
		rows := C.ggml_view_3d(ctx, base, C.int64_t(D), C.int64_t(n), C.int64_t(B), C.size_t(r)*base.nb[1], base.nb[3], C.size_t(off)*base.nb[1])
		C.ggml_backend_view_init(rows)
		qq := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tq)), C.int64_t(D), C.int64_t(H), C.int64_t(B))
		return C.ggml_mul_mat(ctx, rows, qq) // ne (n, H, B)
	})
}

var _ engine.StridedScorer = (*Backend)(nil)

// GatherSlots is slots idx [B, m] of the slots off, off+r, ... of the first
// B rows of the pool keys x [rows, 1, room, D] (engine.SlotGatherer): one
// batched get_rows over a strided view of the pool, [B, m, D] in f32.
func (b *Backend) GatherSlots(x engine.Tensor, r, off int, idx engine.Tensor) engine.Tensor {
	tx, ti := as(x), as(idx)
	B, m, D := ti.shape[0], ti.shape[1], tx.shape[3]
	if tx.grp == nil || tx.grp.base == nil || tx.grp.vt || tx.kv8() {
		panic("ggml: slots gathered from a tensor that is not a pool's f16 keys")
	}
	n := (tx.shape[2] - off + r - 1) / r
	return b.op(engine.F32, []int{B, m, D}, []*tensor{tx, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		base := tx.grp.base // ne (D, room, 1, rows)
		rows := C.ggml_view_3d(ctx, base, C.int64_t(D), C.int64_t(n), C.int64_t(B), C.size_t(r)*base.nb[1], base.nb[3], C.size_t(off)*base.nb[1])
		C.ggml_backend_view_init(rows)
		return C.ggml_get_rows(ctx, rows, C.ggml_reshape_2d(ctx, contig(ctx, ti.t), C.int64_t(m), C.int64_t(B))) // ne (D, m, B)
	})
}

// RoPEAtFreqs is RoPEAt with explicit frequencies (engine.SlotGatherer).
func (b *Backend) RoPEAtFreqs(x engine.Tensor, dims int, traditional bool, scale float32, pos, freqs engine.Tensor) engine.Tensor {
	return b.ropeAt(as(x), dims, traditional, 1, scale, as(pos), as(freqs))
}

var _ engine.SlotGatherer = (*Backend)(nil)

// promptPicks is MEMDOORLLM_GGML_PROMPT_PICKS=1: a prompt's chunk past the
// indexer's budget takes its mask from PickBlocks and PickedMask, as a
// decode step's attention does with sparseDecode, not from IndexMask.
var promptPicks = envvar.Getenv("MEMDOORLLM_GGML_PROMPT_PICKS") == "1"

// PicksPrompt reports promptPicks on a GPU (engine.BlockPicker).
func (b *Backend) PicksPrompt() bool { return promptPicks && !b.cpu }

// PickedMask is L queries' mask over T keys from their picks
// (engine.BlockPicker): ggml_top_k_mask over a row of zeros broadcast to
// every query, the picks' blocks' cells and each query's own unfinished
// block's cells up to itself (those past it out of range, skipped). One
// pass over the [L, T] mask where IndexMask made it in ~14 at the tokens'
// level after ~25 at the blocks': ~1.5 s of a 32k prompt's kernels on an
// RTX 3090 against llama.cpp's indexer and top-k's 0.35 s (2026-12-23).
func (b *Backend) PickedMask(picks, scores engine.Tensor, positions []int, T, r int) engine.Tensor {
	tp, ts := as(picks), as(scores)
	L, nb := ts.shape[0], ts.shape[1]
	own := as(b.StepRowInts(positions, func(ps []int) []int32 {
		v := make([]int32, 0, len(ps)*r)
		for _, p := range ps {
			done := (p + 1) / r
			for j := range r {
				c := done*r + j
				if c > p {
					c = -1
				}
				v = append(v, int32(c))
			}
		}
		return v
	}, L, r))
	m := as(b.op(engine.F32, []int{L, T}, []*tensor{tp, ts, own}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		zeros := C.ggml_reshape_2d(ctx, C.ggml_scale(ctx, C.ggml_arange(ctx, 0, C.float(T), 1), 0), C.int64_t(T), 1)
		cells := C.ggml_cast(ctx, C.ggml_reshape_2d(ctx, C.ggml_arange(ctx, 0, C.float(nb*r), 1), C.int64_t(r), C.int64_t(nb)), C.GGML_TYPE_I32)
		return C.ggml_top_k_mask(ctx, zeros, contig(ctx, tp.t), contig(ctx, ts.t), cells, contig(ctx, own.t)) // ne (T, L)
	}))
	m.picked = &pickedSrc{picks: tp, scores: ts, own: own, r: r, T: T}
	return m
}

// StepKeysHalf is the keys a step's rows attend over, as the pools hold
// them (engine.HalfSlotGatherer): slots idx [B, m] of the first B rows of
// the pool keys x [rows, 1, room, D], then, when more is given, slots picks
// [B, k] of the slots off, off+r, ... of the pool more: [B, m+k, D] in f16.
// ggml's get_rows gives f32 whatever it reads, so GatherSlots widened the
// keys and the step's flash attention cast them back, a layer: 0.8 ms of
// DeepSeek V4.1 Flash's step of 4 rows against llama.cpp's 0.1 (finding
// 494). A key's halves read as 32-bit words are gathered as they are.
// Nil for keys of an odd width.
func (b *Backend) StepKeysHalf(x, idx, more engine.Tensor, r, off int, picks engine.Tensor) engine.Tensor {
	tx, ti := as(x), as(idx)
	B, m, D := ti.shape[0], ti.shape[1], tx.shape[3]
	half := func(t *tensor) bool { return t.grp != nil && t.grp.base != nil && !t.grp.vt && !t.kv8() }
	if D%2 != 0 || !half(tx) {
		return nil
	}
	srcs, k := []*tensor{tx, ti}, 0
	var tm, tp *tensor
	if more != nil {
		tm, tp = as(more), as(picks)
		if !half(tm) || tm.shape[3] != D || tp.shape[0] != B {
			return nil
		}
		k = tp.shape[1]
		srcs = append(srcs, tm, tp)
	}
	return b.op(engine.F16, []int{B, m + k, D}, srcs, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		gather := func(t, idx *tensor, r, off, m int) *C.struct_ggml_tensor {
			base := t.grp.base // ne (D, room, 1, rows), f16
			n := (t.shape[2] - off + r - 1) / r
			rows := C.ggml_view_3d(ctx, base, C.int64_t(D), C.int64_t(n), C.int64_t(B), C.size_t(r)*base.nb[1], base.nb[3], C.size_t(off)*base.nb[1])
			C.memdoorllm_retype(rows, C.GGML_TYPE_I32)
			C.ggml_backend_view_init(rows)
			return C.ggml_get_rows(ctx, rows, C.ggml_reshape_2d(ctx, contig(ctx, idx.t), C.int64_t(m), C.int64_t(B))) // i32, ne (D/2, m, B)
		}
		g := gather(tx, ti, 1, 0, m)
		if tm != nil {
			g = C.ggml_concat(ctx, g, gather(tm, tp, r, off, k), 1)
		}
		out := C.ggml_view_3d(ctx, g, g.ne[0], g.ne[1], g.ne[2], g.nb[1], g.nb[2], 0)
		return C.memdoorllm_retype(out, C.GGML_TYPE_F16) // ne (D, m+k, B)
	})
}

var _ engine.HalfSlotGatherer = (*Backend)(nil)
