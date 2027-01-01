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
	"slices"
	"strings"
	"unsafe"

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

// cellInputsOf names the stores that share their inputs: those of one
// table on one device.
type cellInputsOf struct {
	table *engine.CellTable
	dev   int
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
		b.cellIns = map[cellInputsOf]*cellInputs{}
	}
	of := cellInputsOf{t, b.cur} // a device's layers share theirs
	if b.cellIns[of] == nil {
		b.cellIns[of] = &cellInputs{}
	}
	s := &cellStore{b: b, table: t, hk: hk, d: d, dv: dv, in: b.cellIns[of]}
	s.k = b.poolBuffer([]int{1, hk, t.Cells(), d}, false, C.GGML_TYPE_F16)
	if dv > 0 {
		s.v = b.poolBuffer([]int{1, hk, t.Cells(), dv}, false, C.GGML_TYPE_F16)
	}
	return s
}

// ReadsCells asks the device for the attention's kernel, on tensors of no
// memory: ggml-cuda compiles it for some widths of a head and not others.
func (b *Backend) ReadsCells(h, hk, d int) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	ctx := newCtx(64 * C.ggml_tensor_overhead())
	defer C.ggml_free(ctx)
	const n = replayBucket
	i64 := func(v int) C.int64_t { return C.int64_t(v) }
	q := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F32, i64(d), 1, i64(h), 1)
	k := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F16, i64(d), n, i64(hk), 1)
	v := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F16, i64(d), n, i64(hk), 1)
	mask := C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F16, n, 1, 1, 1)
	list := C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_I32, n, 1)
	o := C.ggml_flash_attn_ext_rows(ctx, q, k, v, mask, list, 1, 0, 0)
	C.ggml_prec_set_acc(o, C.GGML_PREC_F32)
	return bool(C.ggml_backend_supports_op(b.be, o))
}

var _ engine.CellPooler = (*Backend)(nil)

func (s *cellStore) On(ids []int) { s.on = append(s.on[:0], ids...) }

func (s *cellStore) Tensors() []engine.Tensor {
	if s.v == nil {
		return []engine.Tensor{s.k}
	}
	return []engine.Tensor{s.k, s.v}
}

// cap is the cells of the buffers: the table's, or more where a larger store
// was not wholly made (Resize).
func (s *cellStore) cap() int { return int(s.k.grp.base.ne[1]) }

// failPools is how many of a shrinking store's new buffers find no room
// beside the old one: for tests.
var failPools int

// Resize copies the blocks into new buffers, the keys' old one freed before
// the values' new one is made: no more than one of them is held twice. A
// store made shorter on a device with no room for that copy goes by way of
// host memory (viaHost), its old buffer freed first: it is made shorter
// because the device is full. It panicked there, with some layers shorter
// than the table, and every request after it failed the same way (Muse
// Glimmer 30B, RTX 3090, #552).
func (s *cellStore) Resize(cells int, from []int32) {
	const c = engine.CellBlock
	b := s.b
	still := true // every block stays where it is
	n := 0        // the blocks to copy, up to the last one held
	for i, f := range from {
		if f >= 0 {
			still, n = still && int(f) == i, i+1
		}
	}
	copied := func(old *tensor, d int) (out *tensor) {
		done := false
		defer func() {
			if !done && out != nil {
				out.pin = false
				out.free()
			}
		}()
		base := old.grp.base // ne (d, cells, hk, 1)
		was := int(base.ne[1])
		if failPools > 0 && cells <= was {
			failPools--
			panic("ggml: no room on the device for a key and value pool")
		}
		out = b.poolBuffer([]int{1, s.hk, cells, d}, false, C.GGML_TYPE_F16)
		if n > 0 {
			// A block as a row of 32-bit words, as in Tokens.
			words := func(ctx *C.struct_ggml_context, t *C.struct_ggml_tensor, room, h int) *C.struct_ggml_tensor {
				w := C.ggml_view_2d(ctx, t, C.int64_t(d), C.int64_t(n), c*t.nb[1], C.size_t(h*room)*t.nb[1])
				w._type = C.GGML_TYPE_I32
				w.ne[0] = C.int64_t(d * c / 2)
				w.nb[0] = 4
				return w
			}
			var list *tensor
			if !still {
				l := make([]int32, 0, s.hk*n)
				for h := 0; h < s.hk; h++ {
					for _, f := range from[:n] {
						l = append(l, int32(h*(was/c))+max(f, 0))
					}
				}
				list = as(b.FromInt32(l, s.hk, n))
			}
			b.mu.Lock()
			if b.rec == nil {
				b.newRec()
			}
			ctx := b.rec
			for h := 0; h < s.hk; h++ {
				var src *C.struct_ggml_tensor
				if still {
					src = words(ctx, base, was, h)
					C.ggml_backend_view_init(src)
				} else {
					all := C.ggml_view_2d(ctx, base, C.int64_t(d), C.int64_t(s.hk*(was/c)), c*base.nb[1], 0)
					all._type = C.GGML_TYPE_I32
					all.ne[0] = C.int64_t(d * c / 2)
					all.nb[0] = 4
					C.ggml_backend_view_init(all)
					lt := contig(ctx, list.t) // ne (n, hk)
					src = C.ggml_get_rows(ctx, all, C.ggml_view_1d(ctx, lt, C.int64_t(n), C.size_t(4*h*n)))
				}
				dst := words(ctx, out.grp.base, cells, h)
				C.ggml_backend_view_init(dst)
				b.extra = append(b.extra, sited(C.ggml_cpy(ctx, src, dst)))
			}
			b.extraDeps = append(b.extraDeps, old, out)
			if list != nil {
				b.extraDeps = append(b.extraDeps, list)
			}
			b.flushHeld()
			b.mu.Unlock()
		}
		done = true
		old.pin = false
		old.free()
		return out
	}
	again := func(old *tensor, d int) (out *tensor) {
		if old.grp != nil && cells > int(old.grp.base.ne[1]) {
			return copied(old, d) // no room to grow: the caller's to know
		}
		if n == 0 || old.grp == nil {
			// Nothing to keep: the old one makes the room. It has no buffer
			// where the last resize lost it.
			old.pin = false
			old.free()
			return b.poolBuffer([]int{1, s.hk, cells, d}, false, C.GGML_TYPE_F16)
		}
		defer func() {
			if r := recover(); r != nil {
				if msg, ok := r.(string); !ok || !strings.HasPrefix(msg, "ggml: no room on the device") {
					panic(r)
				}
				out = s.viaHost(old, d, cells, from[:n])
			}
		}()
		return copied(old, d)
	}
	b.mu.Lock()
	b.flushHeld() // what was written, before it is copied
	b.mu.Unlock()
	s.k = again(s.k, s.d)
	if s.v != nil {
		s.v = again(s.v, s.dv)
	}
}

// viaHost is the blocks from of old in a new buffer of cells tokens, held in
// host memory while the old one is freed and the new one made.
func (s *cellStore) viaHost(old *tensor, d, cells int, from []int32) *tensor {
	const c = engine.CellBlock
	settle() // no graph still computing reads or writes it
	block, was := 2*d*c, int(old.grp.base.ne[1])/c
	// each calls f for every run of blocks that follow one another in both
	// buffers, in each head: its place in the host's copy, its bytes, and its
	// offsets in the old buffer and the new.
	each := func(f func(host unsafe.Pointer, size, src, dst C.size_t), host []byte) {
		for h := 0; h < s.hk; h++ {
			for i := 0; i < len(from); {
				run := 1
				if from[i] >= 0 {
					for i+run < len(from) && from[i+run] == from[i]+int32(run) {
						run++
					}
					f(unsafe.Pointer(&host[(h*len(from)+i)*block]), C.size_t(run*block),
						C.size_t((h*was+int(from[i]))*block), C.size_t((h*(cells/c)+i)*block))
				}
				i += run
			}
		}
	}
	host := make([]byte, s.hk*len(from)*block)
	each(func(p unsafe.Pointer, size, src, _ C.size_t) {
		C.ggml_backend_tensor_get(old.grp.base, p, src, size)
	}, host)
	old.pin = false
	old.free()
	out := s.b.poolBuffer([]int{1, s.hk, cells, d}, false, C.GGML_TYPE_F16)
	each(func(p unsafe.Pointer, size, _, dst C.size_t) {
		C.ggml_backend_tensor_set(out.grp.base, p, dst, size)
	}, host)
	return out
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
				panic("ggml: no room on the device for a token in the store of cells")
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
		b.extra = append(b.extra, sited(C.ggml_set_rows(ctx, dst.grp.base, src, idx)))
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
	x := C.ggml_reshape_3d(ctx, C.ggml_get_rows(ctx, C.ggml_reshape_2d(ctx, s.k.grp.base, i64(D), i64(s.cap())), contig(ctx, cells.t)), i64(D), i64(r), i64(B))
	x = C.ggml_mean(ctx, C.ggml_cont(ctx, C.ggml_permute(ctx, x, 1, 0, 2, 3))) // ne (1, D, B)
	x = C.ggml_mul(ctx, C.ggml_rms_norm(ctx, C.ggml_reshape_3d(ctx, x, i64(D), 1, i64(B)), C.float(eps)), contig(ctx, tw.t))
	x = C.ggml_rope_ext(ctx, x, contig(ctx, pos.t), nil, C.int(ropeDims), C.GGML_ROPE_TYPE_NEOX, 0, C.float(base), C.float(r), 1, 0, 0, 0)
	b.extra = append(b.extra, sited(C.ggml_set_rows(ctx, s.k.grp.base, C.ggml_reshape_2d(ctx, x, i64(D), i64(B)), contig(ctx, last.t))))
	b.extraDeps = append(b.extraDeps, cells, last, pos, tw)
}

// Write copies a run of cells at a time.
func (s *cellStore) Write(id, from int, k, v engine.Tensor) {
	n := as(k).shape[2]
	if !s.table.Extend(id, from+n) {
		panic("ggml: no room on the device for a conversation in the store of cells")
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
}

func (s *cellStore) Read(id, n int) (engine.Tensor, engine.Tensor) {
	if n == 0 {
		return nil, nil
	}
	s.b.mu.Lock()
	s.b.flushLocked() // what was written, before it is copied
	s.b.mu.Unlock()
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
	masked := func(name string, f func(j, whole int, out []float32), scores func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor, in ...*tensor) *tensor {
		live := s.floats(fmt.Sprint(name, r), ends(lens), func(o []int) []float32 {
			out := make([]float32, len(o)*nb)
			for j, p := range o {
				f(j, (p+1)/r, out[j*nb:(j+1)*nb])
			}
			return out
		}, B, nb)
		return as(b.op(engine.F32, []int{B, nb}, append(in, live), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			return C.ggml_add(ctx, scores(ctx), C.ggml_log(ctx, contig(ctx, live.t))) // -Inf where not the row's
		}))
	}
	var sv *tensor
	listed := s.listsPicks(r)
	if listed { // by place in the store: the list puts them in order
		sv = masked("done", func(j, whole int, out []float32) {
			g := make([]int32, whole)
			s.table.Groups(s.on[j], whole*r, r, g)
			for _, i := range g {
				out[i] = 1
			}
		}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor { return contig(ctx, f32(ctx, ts)) }, ts)
	} else {
		order := s.order(lens, r)
		sv = masked("live", func(_, whole int, out []float32) {
			for i := range out[:whole] {
				out[i] = 1
			}
		}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			return eachAt(ctx, f32(ctx, ts), order.t, nb, nb, B)
		}, ts, order)
	}
	picks := b.op(engine.I32, []int{B, k}, []*tensor{sv}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		n := C.ggml_top_k(ctx, sv.t, C.int(k)) // ne (k, B)
		if listed {
			topKSelected(n) // in any order, which the list does not keep
		}
		return n
	})
	return engine.GroupPicks{Groups: picks, Scores: sv, R: r, K: k}
}

// order is each row's groups of r cells of the store in the order of its
// tokens, past them past: [B, cells/r].
func (s *cellStore) order(lens []int, r int) *tensor { return s.orderOr(lens, r, 0) }

func (s *cellStore) orderOr(lens []int, r int, past int32) *tensor {
	nb := s.table.Cells() / r
	return s.ints(fmt.Sprint("order", r, past), ends(lens), func(o []int) []int32 {
		out := make([]int32, len(o)*nb)
		for j, p := range o {
			row := out[j*nb : (j+1)*nb]
			for i := s.table.Groups(s.on[j], p+1, r, row); past != 0 && i < nb; i++ {
				row[i] = past
			}
		}
		return out
	}, len(lens), nb)
}

// listsPicks is whether a kernel lists a row's picks in the order of its
// tokens (cellListBody). Without it they are sorted by score: the radix
// select gives them in an order that changes from run to run, the attention
// adds them up in it, and a Qwen4-35B-A3B reply past 2,048 tokens did not
// repeat (RTX 3090, 2026-12-25).
func (s *cellStore) listsPicks(r int) bool {
	return s.b.cellListKernel(r, 0) != nil && s.b.cellListKernel(r, 1) != nil
}

// eachAt is, for each of B rows, x's (ne (n, B)) values at i's (ne (m, B)).
func eachAt(ctx *C.struct_ggml_context, x, i *C.struct_ggml_tensor, n, m, B int) *C.struct_ggml_tensor {
	i64 := func(v int) C.int64_t { return C.int64_t(v) }
	v := C.ggml_get_rows(ctx, C.ggml_reshape_3d(ctx, contig(ctx, x), 1, i64(n), i64(B)), C.ggml_reshape_2d(ctx, contig(ctx, i), i64(m), i64(B)))
	return C.ggml_reshape_2d(ctx, v, i64(m), i64(B))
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
	if s.v == nil {
		panic("ggml: attention over a store of keys alone")
	}
	if s.listsPicks(r) {
		ownCells := s.ints(fmt.Sprint("own", r), ends(lens), func(o []int) []int32 {
			out := make([]int32, len(o)*r)
			for i := range out {
				out[i] = -1
			}
			own(o, func(j, i int, in bool) {
				if in {
					out[j*r+i] = s.table.Cell(s.on[j], (o[j]+1)/r*r+i)
				}
			})
			return out
		}, B, r)
		inOrder := s.orderOr(lens, r, -1)
		launch := JITLaunch{Grid: [3]int{B, 1, 1}, Block: [2]int{256, 1}, Params: [6]int32{int32(n), int32(nb), int32(k)}}
		return b.op(engine.F32, []int{B, H, 1, s.dv}, []*tensor{tq, s.k, s.v, tp, ts, ownCells, inOrder}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			list := jitNode(ctx, b.cellListKernel(r, 0), launch, C.GGML_TYPE_I32, [4]int64{int64(n), int64(B), 1, 1},
				[]*C.struct_ggml_tensor{contig(ctx, tp.t), contig(ctx, ts.t), contig(ctx, ownCells.t), contig(ctx, inOrder.t)})
			mask := jitNode(ctx, b.cellListKernel(r, 1), launch, C.GGML_TYPE_F16, [4]int64{int64(n), 1, 1, int64(B)}, []*C.struct_ggml_tensor{list})
			return s.attend(ctx, tq, mask, list, B, H, scale)
		})
	}
	order := s.order(lens, r)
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
	i64 := func(v int) C.int64_t { return C.int64_t(v) }
	return b.op(engine.F32, []int{B, H, 1, s.dv}, []*tensor{tq, s.k, s.v, tp, ts, order, tail, tailMask}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		pk := contig(ctx, tp.t) // ne (k, B)
		// Group g's cells are g*r and the r-1 after it, exact in f32.
		groups := C.ggml_reshape_2d(ctx, C.ggml_arange(ctx, 0, C.float(nb*r), 1), i64(r), i64(nb))
		cells := C.ggml_reshape_2d(ctx, C.ggml_get_rows(ctx, groups, C.ggml_reshape_1d(ctx, eachAt(ctx, order.t, pk, nb, k, B), i64(k*B))), i64(k*r), i64(B))
		list := C.ggml_cast(ctx, C.ggml_concat(ctx, cells, contig(ctx, tail.t), 0), C.GGML_TYPE_I32) // ne (n, B)
		// A live pick's score is 0 or more: 0, and -Inf for the others.
		live := C.ggml_reshape_3d(ctx, eachAt(ctx, ts.t, pk, nb, k, B), 1, i64(k), i64(B))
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

// AttendLast lists each row's own cells, its last w (engine.CellStore). A
// layer with a window reads a list as long as the window whatever the reply's
// length, where a pool masks what lies before it.
func (s *cellStore) AttendLast(q engine.Tensor, lens []int, w int, scale float32) engine.Tensor {
	if s.v == nil {
		panic("ggml: attention over a store of keys alone")
	}
	b, tq := s.b, as(q)
	B, H := tq.shape[0], tq.shape[1]
	const tile = replayBucket // the kernel's key tile too (FATTN_KQ_STRIDE)
	up := func(n int) int { return (n + tile - 1) / tile * tile }
	longest := slices.Max(lens)
	n := up(longest)
	b.mu.Lock()
	rs := b.rec0
	recorded := rs != nil && rs.offs != nil && len(rs.offs) == B
	if recorded {
		n = up(longest + replayAhead)
	} else if rs != nil {
		rs.spoil("attention over a store of cells outside a batched step")
	}
	if w > 0 && n >= up(w) {
		n = up(w)
	} else if recorded {
		for j := range rs.limits {
			rs.limits[j] = min(rs.limits[j], n)
			rs.soft[j] = min(rs.soft[j], n-replayAhead)
		}
	}
	b.mu.Unlock()
	from := func(p int) int { // the first token row j reads, its last being p
		if w > 0 {
			return max(0, p+1-w)
		}
		return 0
	}
	list := s.ints(fmt.Sprint("last", n, w), ends(lens), func(o []int) []int32 {
		out := make([]int32, 0, len(o)*n)
		for j, p := range o {
			at, lo := 0, from(p)
			for _, r := range s.table.Runs(s.on[j], p+1) {
				for i := max(0, lo-at); i < r[1]; i++ {
					out = append(out, int32(r[0]+i))
				}
				at += r[1]
			}
			out = out[:(j+1)*n]
		}
		return out
	}, B, n)
	mask := s.floats(fmt.Sprint("lastmask", n, w), ends(lens), func(o []int) []float32 {
		out := make([]float32, len(o)*n)
		for j, p := range o {
			for i := p + 1 - from(p); i < n; i++ {
				out[j*n+i] = float32(math.Inf(-1))
			}
		}
		return out
	}, B, n)
	in := withSinks([]*tensor{tq, s.k, s.v, list, mask}, b.sinks)
	sinks, softcap := b.sinks, b.softcap
	i64 := func(v int) C.int64_t { return C.int64_t(v) }
	return b.op(engine.F32, []int{B, H, 1, s.dv}, in, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		m := C.ggml_cast(ctx, C.ggml_reshape_4d(ctx, contig(ctx, mask.t), i64(n), 1, 1, i64(B)), C.GGML_TYPE_F16)
		l := C.ggml_reshape_2d(ctx, contig(ctx, list.t), i64(n), i64(B))
		return s.attendCapped(ctx, tq, m, l, B, H, scale, softcap, sinks)
	})
}

// attend is each row's attention over its list of cells, ne (n, B).
func (s *cellStore) attend(ctx *C.struct_ggml_context, tq *tensor, mask, list *C.struct_ggml_tensor, B, H int, scale float32) *C.struct_ggml_tensor {
	return s.attendCapped(ctx, tq, mask, list, B, H, scale, 0, nil)
}

// attendCapped is attend with the scores capped at softcap, 0 for no cap, and
// a sink a head, nil for none.
func (s *cellStore) attendCapped(ctx *C.struct_ggml_context, tq *tensor, mask, list *C.struct_ggml_tensor, B, H int, scale, softcap float32, sinks *tensor) *C.struct_ggml_tensor {
	qq := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), C.int64_t(s.d), 1, C.int64_t(H), C.int64_t(B))
	o := C.ggml_flash_attn_ext_rows(ctx, qq, s.k.grp.base, s.v.grp.base, mask, list, C.float(scale), 0, C.float(softcap))
	C.ggml_prec_set_acc(o, C.GGML_PREC_F32)
	if sinks != nil {
		C.ggml_flash_attn_ext_set_sinks(o, sinks.t)
	}
	return C.ggml_reshape_4d(ctx, o, C.int64_t(s.dv), 1, C.int64_t(H), C.int64_t(B))
}

func (s *cellStore) String() string {
	used, total := s.table.Blocks()
	return fmt.Sprintf("%d of %d blocks", used, total)
}

// Tokens gathers the blocks in one op over their list, in the graph that
// uses it: 0.6 ms a layer at 32,768 tokens wherever the blocks lie, where a
// copy a run (Read) took 4.4 in 2 runs and 19.6 in 256 (RTX 3090).
func (s *cellStore) Tokens(id, from, to int) (k, v engine.Tensor) {
	const c = engine.CellBlock
	skip := from % c
	lo, n := from/c, to-from
	if n <= 0 {
		return nil, nil
	}
	runs := s.table.Runs(id, to)
	nb := (to+c-1)/c - lo
	blocks := make([]int32, 0, s.hk*nb)
	for h := 0; h < s.hk; h++ {
		at := 0
		for _, r := range runs {
			for i := 0; i < r[1]; i += c {
				if at++; at > lo {
					blocks = append(blocks, int32(h*(s.cap()/c)+(r[0]+i)/c))
				}
			}
		}
	}
	list := as(s.b.FromInt32(blocks, len(blocks)))
	read := func(x *tensor, d int) engine.Tensor {
		return s.b.op(engine.F16, []int{1, s.hk, n, d}, []*tensor{x, list}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			// A block of f16 as a row of 32-bit words: ggml_get_rows gives
			// f16 back as f32, and i32 as it is.
			base := x.grp.base // ne (d, cells, hk, 1)
			words := C.ggml_view_2d(ctx, base, C.int64_t(d), C.int64_t(s.hk*(s.cap()/c)), c*base.nb[1], 0)
			words._type = C.GGML_TYPE_I32
			words.ne[0] = C.int64_t(d * c / 2)
			words.nb[0] = 4
			C.ggml_backend_view_init(words)
			rows := C.ggml_get_rows(ctx, words, contig(ctx, list.t)) // ne (d*c/2, hk*nb)
			t := C.ggml_view_3d(ctx, rows, C.int64_t(d/2), C.int64_t(n), C.int64_t(s.hk), C.size_t(2*d), C.size_t(2*d*c*nb), C.size_t(2*d*skip))
			t._type = C.GGML_TYPE_F16
			t.ne[0] = C.int64_t(d)
			t.nb[0] = 2
			return t
		})
	}
	if s.v != nil {
		v = read(s.v, s.dv)
	}
	return read(s.k, s.d), v
}
