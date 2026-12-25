//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"fmt"
	"math"

	"github.com/guregodevo/memdoorllm/engine"
)

// cellStore is engine.CellStore: a pool of one row whose tokens are the
// table's cells, keys and values f16 and both tokens outermost, as
// ggml_flash_attn_ext_rows reads them.
type cellStore struct {
	b         *Backend
	table     *engine.CellTable
	k, v      *tensor
	hk, d, dv int
	on        []int
	in        *cellInputs
}

// cellInputs are the inputs of the step being recorded that depend on the
// conversations' cells alone: made, and filled at each replay, once for all
// the layers whose stores share the table. A list of the finished groups a
// layer took 11 ms a replayed step of ten layers at two conversations of
// 32,768 tokens where the pools took 2 (RTX 3090, 2026-12-25).
type cellInputs struct {
	rs   *recording
	made map[string]engine.Tensor
}

// once is f's tensor, the one the step being recorded has under name and at
// if a layer before made it.
func (s *cellStore) once(name string, at []int, f func() engine.Tensor) engine.Tensor {
	s.b.mu.Lock()
	rs := s.b.rec0
	s.b.mu.Unlock()
	if rs == nil || rs.offs == nil {
		return f()
	}
	if s.in.rs != rs {
		s.in.rs, s.in.made = rs, map[string]engine.Tensor{}
	}
	key := fmt.Sprint(name, at, s.on)
	t, ok := s.in.made[key]
	if !ok {
		t = f()
		s.in.made[key] = t
	}
	return t
}

// CellStore is an empty store (engine.CellPooler).
func (b *Backend) CellStore(t *engine.CellTable, hk, d, dv int) engine.CellStore {
	if b.cellIns == nil {
		b.cellIns = map[*engine.CellTable]*cellInputs{}
	}
	if b.cellIns[t] == nil {
		b.cellIns[t] = &cellInputs{}
	}
	s := &cellStore{b: b, table: t, hk: hk, d: d, dv: dv, in: b.cellIns[t]}
	s.k = b.poolBuffer([]int{1, hk, t.Cells(), d}, false, C.GGML_TYPE_F16)
	if dv > 0 {
		s.v = b.poolBuffer([]int{1, hk, t.Cells(), dv}, false, C.GGML_TYPE_F16)
	}
	return s
}

var _ engine.CellPooler = (*Backend)(nil)

func (s *cellStore) On(ids []int) { s.on = append(s.on[:0], ids...) }

func (s *cellStore) Tensors() []engine.Tensor {
	if s.v == nil {
		return []engine.Tensor{s.k}
	}
	return []engine.Tensor{s.k, s.v}
}

// Append writes a cell a row in one set_rows for the keys and one for the
// values. The token is given its cell here, before anything reads it.
func (s *cellStore) Append(k, v engine.Tensor, at []int) {
	b := s.b
	B := len(at)
	cells := s.ints("cell", at, func(o []int) []int32 {
		c := make([]int32, len(o))
		for j, n := range o {
			if !s.table.Extend(s.on[j], n+1) {
				panic("ggml: no block free for a token")
			}
			c[j] = s.table.Cell(s.on[j], n)
		}
		return c
	}, B)
	tk := as(k)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	ctx := b.rec
	idx := C.ggml_reshape_3d(ctx, contig(ctx, cells.t), C.int64_t(B), 1, 1)
	write := func(dst, x *tensor) {
		// ne (D, 1, Hk, B) to (D, B, Hk, 1): a row a cell
		src := C.ggml_cont(ctx, C.ggml_permute(ctx, contig(ctx, f32(ctx, x)), 0, 3, 2, 1))
		b.extra = append(b.extra, C.ggml_set_rows(ctx, dst.grp.base, src, idx))
		b.extraDeps = append(b.extraDeps, x, cells)
	}
	write(s.k, tk)
	if s.v != nil {
		write(s.v, as(v))
	}
}

// KeyGroups is poolKeyBody at the groups' cells, or its ops on a backend
// that compiles no kernels. The ops key an unfinished group too, in its last
// cell, which its own raw key takes when it comes and nothing reads before.
func (s *cellStore) KeyGroups(at []int, r int, w engine.Tensor, eps float32, ropeDims int, base float32) {
	b, B, D := s.b, len(at), s.d
	first := func(o []int) []int32 {
		c := make([]int32, len(o))
		for j, p := range o {
			c[j] = s.table.Cell(s.on[j], p/r*r)
		}
		return c
	}
	if s.hk != 1 {
		panic("ggml: group keys of a store of more than one head")
	}
	if b.keyBlocks(s.k, at, first, r, w, eps, ropeDims, base) {
		return
	}
	cells := as(b.StepRowInts(at, func(o []int) []int32 {
		out := make([]int32, 0, len(o)*r)
		for _, c := range first(o) {
			for i := 0; i < r; i++ {
				out = append(out, c+int32(i))
			}
		}
		return out
	}, B*r))
	last := as(b.StepRowInts(at, func(o []int) []int32 {
		c := first(o)
		for j := range c {
			c[j] += int32(r - 1)
		}
		return c
	}, B))
	pos := as(b.StepRowInts(at, func(o []int) []int32 {
		p := make([]int32, len(o))
		for j := range o {
			p[j] = int32(o[j] / r)
		}
		return p
	}, B))
	tw := b.keyWeight(w, D)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	ctx := b.rec
	i64 := func(v int) C.int64_t { return C.int64_t(v) }
	x := C.ggml_reshape_3d(ctx, C.ggml_get_rows(ctx, C.ggml_reshape_2d(ctx, s.k.grp.base, i64(D), i64(s.table.Cells())), contig(ctx, cells.t)), i64(D), i64(r), i64(B))
	x = C.ggml_mean(ctx, C.ggml_cont(ctx, C.ggml_permute(ctx, x, 1, 0, 2, 3))) // ne (1, D, B)
	x = C.ggml_mul(ctx, C.ggml_rms_norm(ctx, C.ggml_reshape_3d(ctx, x, i64(D), 1, i64(B)), C.float(eps)), contig(ctx, tw.t))
	x = C.ggml_rope_ext(ctx, x, contig(ctx, pos.t), nil, C.int(ropeDims), C.GGML_ROPE_TYPE_NEOX, 0, C.float(base), C.float(r), 1, 0, 0, 0)
	b.extra = append(b.extra, C.ggml_set_rows(ctx, s.k.grp.base, C.ggml_reshape_2d(ctx, x, i64(D), i64(B)), contig(ctx, last.t)))
	b.extraDeps = append(b.extraDeps, cells, last, pos, tw)
}

// Write copies a run of cells at a time.
func (s *cellStore) Write(id, from int, k, v engine.Tensor) {
	n := as(k).shape[2]
	if !s.table.Extend(id, from+n) {
		panic("ggml: no block free for a conversation")
	}
	b := s.b
	put := func(dst *tensor, x engine.Tensor) {
		at := 0 // the token the run begins at
		for _, r := range s.table.Runs(id, from+n) {
			lo := max(at, from)
			if hi := at + r[1]; hi > lo {
				part := as(b.Slice(x, 2, lo-from, hi-from))
				b.mu.Lock()
				if b.rec == nil {
					b.newRec()
				}
				b.writeCacheRowAt(dst.grp, part, 0, r[0]+lo-at)
				b.mu.Unlock()
			}
			at += r[1]
		}
	}
	put(s.k, k)
	if s.v != nil {
		put(s.v, v)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rowsHeld == 0 {
		b.flushLocked()
	}
}

func (s *cellStore) Read(id, n int) (engine.Tensor, engine.Tensor) {
	if n == 0 {
		return nil, nil
	}
	runs := s.table.Runs(id, n)
	k := s.b.poolRunsCache(s.k, 0, runs, 0, false)
	if s.v == nil {
		return k, nil
	}
	return k, s.b.poolRunsCache(s.v, 0, runs, 0, true)
}

// GroupScores scores the groups of the whole store in one matmul over a
// strided view of the keys: what is not a row's is masked by PickGroups.
func (s *cellStore) GroupScores(q engine.Tensor, r int) engine.Tensor {
	tq := as(q)
	B, H, D, nb := tq.shape[0], tq.shape[1], tq.shape[2], s.table.Cells()/r
	return s.b.op(engine.F32, []int{B, H, nb}, []*tensor{tq, s.k}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		base := s.k.grp.base // ne (D, cells, 1, 1)
		rows := C.ggml_view_2d(ctx, base, C.int64_t(D), C.int64_t(nb), C.size_t(r)*base.nb[1], C.size_t(r-1)*base.nb[1])
		C.ggml_backend_view_init(rows)
		qq := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tq)), C.int64_t(D), C.int64_t(H*B))
		return C.ggml_reshape_3d(ctx, C.ggml_mul_mat(ctx, rows, qq), C.int64_t(nb), C.int64_t(H), C.int64_t(B))
	})
}

func (s *cellStore) PickGroups(sc engine.Tensor, lens []int, r, k int) engine.GroupPicks {
	b, B, nb := s.b, len(lens), s.table.Cells()/r
	k = min(k, nb)
	ts := as(sc)
	done := s.floats(fmt.Sprint("done", r), ends(lens), func(o []int) []float32 {
		out := make([]float32, len(o)*nb)
		for j, p := range o {
			s.table.Done(s.on[j], p+1, r, out[j*nb:(j+1)*nb])
		}
		return out
	}, B, nb)
	sv := as(b.op(engine.F32, []int{B, nb}, []*tensor{ts, done}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_add(ctx, contig(ctx, f32(ctx, ts)), C.ggml_log(ctx, contig(ctx, done.t))) // -Inf where not the row's
	}))
	picks := b.op(engine.I32, []int{B, k}, []*tensor{sv}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		n := C.ggml_top_k(ctx, sv.t, C.int(k)) // ne (k, B)
		topKSelected(n)
		return n
	})
	return engine.GroupPicks{Groups: picks, Scores: sv, R: r, K: k}
}

func (s *cellStore) ints(name string, at []int, f func([]int) []int32, shape ...int) *tensor {
	return as(s.once(name, at, func() engine.Tensor { return s.b.StepRowInts(at, f, shape...) }))
}

func (s *cellStore) floats(name string, at []int, f func([]int) []float32, shape ...int) *tensor {
	return as(s.once(name, at, func() engine.Tensor { return s.b.StepRowFloats(at, f, shape...) }))
}

// ends are the offsets of rows of lens tokens: a step's inputs are made of
// its rows' offsets.
func ends(lens []int) []int {
	o := make([]int, len(lens))
	for j, n := range lens {
		o[j] = n - 1
	}
	return o
}

// Attend reads each row's own list of cells (ggml_flash_attn_ext_rows): its
// picks' groups, masked where a pick is not live, then its unfinished group.
// The list is as long at every step, so a recorded step holds for a reply's
// whole length.
func (s *cellStore) Attend(q engine.Tensor, lens []int, scale float32, p engine.GroupPicks) engine.Tensor {
	b, r, k := s.b, p.R, p.K
	tq, tp, ts := as(q), as(p.Groups), as(p.Scores)
	B, H, nb := tq.shape[0], tq.shape[1], s.table.Cells()/r
	n := (k*r + r + 255) / 256 * 256 // the kernel's key tile (FATTN_KQ_STRIDE)
	rest := n - k*r
	own := func(o []int, f func(j, i int, in bool)) {
		for j, p := range o {
			first := (p + 1) / r * r
			for i := 0; i < rest; i++ {
				f(j, i, i < r && first+i <= p)
			}
		}
	}
	tail := s.floats(fmt.Sprint("tail", r, rest), ends(lens), func(o []int) []float32 {
		out := make([]float32, len(o)*rest)
		own(o, func(j, i int, in bool) {
			if in {
				out[j*rest+i] = float32(s.table.Cell(s.on[j], (o[j]+1)/r*r+i))
			}
		})
		return out
	}, B, rest)
	tailMask := s.floats(fmt.Sprint("tailmask", r, rest), ends(lens), func(o []int) []float32 {
		out := make([]float32, len(o)*rest)
		own(o, func(j, i int, in bool) {
			if !in {
				out[j*rest+i] = float32(math.Inf(-1))
			}
		})
		return out
	}, B, rest)
	if s.v == nil {
		panic("ggml: attention over a store of keys alone")
	}
	i64 := func(v int) C.int64_t { return C.int64_t(v) }
	return b.op(engine.F32, []int{B, H, 1, s.dv}, []*tensor{tq, s.k, s.v, tp, ts, tail, tailMask}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		pk := contig(ctx, tp.t) // ne (k, B)
		// Group g's cells are g*r and the r-1 after it, exact in f32.
		groups := C.ggml_reshape_2d(ctx, C.ggml_arange(ctx, 0, C.float(nb*r), 1), i64(r), i64(nb))
		cells := C.ggml_reshape_2d(ctx, C.ggml_get_rows(ctx, groups, C.ggml_reshape_1d(ctx, pk, i64(k*B))), i64(k*r), i64(B))
		list := C.ggml_cast(ctx, C.ggml_concat(ctx, cells, contig(ctx, tail.t), 0), C.GGML_TYPE_I32) // ne (n, B)
		// A live pick's score is 0 or more: 0, and -Inf for the others.
		live := C.ggml_get_rows(ctx, C.ggml_reshape_3d(ctx, contig(ctx, ts.t), 1, i64(nb), i64(B)), pk) // ne (1, k, B)
		live = C.ggml_log(ctx, C.ggml_step(ctx, C.ggml_scale_bias(ctx, live, 1, 1)))
		live = C.ggml_reshape_2d(ctx, C.ggml_repeat_4d(ctx, live, i64(r), i64(k), i64(B), 1), i64(k*r), i64(B))
		mask := C.ggml_concat(ctx, live, contig(ctx, tailMask.t), 0)
		mask = C.ggml_cast(ctx, C.ggml_reshape_4d(ctx, mask, i64(n), 1, 1, i64(B)), C.GGML_TYPE_F16)
		return s.attend(ctx, tq, mask, list, B, H, scale)
	})
}

// AttendAll gives the kernel each row's own cells, as many of them masked as
// n tokens rounded up to its tile leave past the row's.
func (s *cellStore) AttendAll(q engine.Tensor, lens []int, scale float32, n int) engine.Tensor {
	if s.v == nil {
		panic("ggml: attention over a store of keys alone")
	}
	b, tq := s.b, as(q)
	B, H := tq.shape[0], tq.shape[1]
	n = (n + 255) / 256 * 256
	list := s.ints(fmt.Sprint("all", n), ends(lens), func(o []int) []int32 {
		out := make([]int32, 0, len(o)*n)
		for j, p := range o {
			for _, r := range s.table.Runs(s.on[j], p+1) {
				for i := 0; i < r[1]; i++ {
					out = append(out, int32(r[0]+i))
				}
			}
			out = out[:(j+1)*n]
		}
		return out
	}, B, n)
	mask := s.floats(fmt.Sprint("allmask", n), ends(lens), func(o []int) []float32 {
		out := make([]float32, len(o)*n)
		for j, p := range o {
			for i := p + 1; i < n; i++ {
				out[j*n+i] = float32(math.Inf(-1))
			}
		}
		return out
	}, B, n)
	i64 := func(v int) C.int64_t { return C.int64_t(v) }
	return b.op(engine.F32, []int{B, H, 1, s.dv}, []*tensor{tq, s.k, s.v, list, mask}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		m := C.ggml_cast(ctx, C.ggml_reshape_4d(ctx, contig(ctx, mask.t), i64(n), 1, 1, i64(B)), C.GGML_TYPE_F16)
		l := C.ggml_reshape_2d(ctx, contig(ctx, list.t), i64(n), i64(B))
		return s.attend(ctx, tq, m, l, B, H, scale)
	})
}

// attend is each row's attention over its list of cells, ne (n, B).
func (s *cellStore) attend(ctx *C.struct_ggml_context, tq *tensor, mask, list *C.struct_ggml_tensor, B, H int, scale float32) *C.struct_ggml_tensor {
	qq := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), C.int64_t(s.d), 1, C.int64_t(H), C.int64_t(B))
	o := C.ggml_flash_attn_ext_rows(ctx, qq, s.k.grp.base, s.v.grp.base, mask, list, C.float(scale), 0, 0)
	C.ggml_prec_set_acc(o, C.GGML_PREC_F32)
	return C.ggml_reshape_4d(ctx, o, C.int64_t(s.dv), 1, C.int64_t(H), C.int64_t(B))
}

func (s *cellStore) String() string {
	used, total := s.table.Blocks()
	return fmt.Sprintf("%d of %d blocks", used, total)
}
