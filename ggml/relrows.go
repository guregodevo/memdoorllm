//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"

	"github.com/guregodevo/memdoorllm/engine"
)

// A batched Inkling 2 step read each conversation's own caches: per layer
// visit and per conversation, the cache appends, the bias gather, the
// scores, the softmax and the product with the values, about forty
// kernels a conversation a visit, every one recorded and launched (a step
// of 16 rows of the published model, 48 visits, was 165 ms at 26% GPU
// busy on an RTX 5090, 2026-11-28). A pool keeps the B rows of a visit in
// one buffer with every row's next token at the same slot: a row's keys
// end where the others' do, its first slots empty when it is shorter. The
// distance from the query to a slot is then the same in every row, and
// one gather of the bias, one k·q, one softmax with a [B, n] mask and one
// v·scores read every row.

// RelPool makes a pool of B rows of room slots (engine.RelRows): the keys
// as a cache of their type (Q8_0 under MEMDOORLLM_KV=q8_0), the values f16 and
// kept tokens innermost, as RelAttendPool multiplies by them.
func (b *Backend) RelPool(ks, vs []engine.Tensor, at, room int) (engine.Tensor, engine.Tensor) {
	B := len(ks)
	var G, D int
	for _, k := range ks {
		if k != nil {
			s := as(k).shape
			G, D = s[1], s[3]
			break
		}
	}
	if G == 0 {
		panic("ggml: a pool of rows that hold nothing")
	}
	shape := []int{B, G, room, D}
	kp := b.poolBuffer(shape, false, b.cacheType(shape, false))
	// Under flash attention the values are kept as the keys, a row of D a
	// token, so that its kernel reads them in place (RelAttendPool).
	vp := b.poolBuffer(shape, !b.relFlashPool(D, kp.grp.base._type), C.GGML_TYPE_F16)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec0 != nil {
		b.rec0.spoil("a pool made while a step is recorded")
	}
	if b.rec == nil {
		b.newRec()
	}
	for j := range ks {
		if ks[j] == nil {
			continue
		}
		n := as(ks[j]).shape[2]
		b.writeCacheRowAt(kp.grp, as(ks[j]), j, at-n)
		b.writeCacheRowAt(vp.grp, as(vs[j]), j, at-n)
	}
	return kp, vp
}

// RelPoolWrite writes k, v [1, B, G, D] at the slot of every row
// (engine.RelRows): one set_rows for the keys, one for the values.
func (b *Backend) RelPoolWrite(kp, vp, k, v, slot, cols engine.Tensor) {
	tkp, tvp, tk, tv, ts, tc := as(kp), as(vp), as(k), as(v), as(slot), as(cols)
	B, G, D := tk.shape[1], tk.shape[2], tk.shape[3]
	b.mu.Lock()
	defer b.mu.Unlock()
	// On the pool's device, the slot and the columns (a step's inputs, made
	// once for every device) brought there: sent in a step recorded over
	// several, copied otherwise. Read as they were, set_rows on one card
	// read the other's memory (two RTX PRO 6000, 2027-01-01).
	b.toDeviceOf(tkp)
	if b.rec == nil {
		b.newRec()
	}
	ts, tc = b.hereLocked(ts), b.hereLocked(tc)
	ctx := b.rec
	cD, cG, cB := C.int64_t(D), C.int64_t(G), C.int64_t(B)
	var src *C.struct_ggml_tensor
	if tkp.kv8() {
		src = C.ggml_cont(ctx, q8Source(ctx, tk))
	} else {
		src = C.ggml_cont(ctx, f32(ctx, tk))
	}
	src = C.ggml_reshape_4d(ctx, src, cD, 1, cG, cB) // ne (D, 1, G, B): a row a slot
	kb := tkp.grp.base
	if int(kb.ne[3]) > B {
		// The pool's first B rows: a step over a batch's first rows.
		kb = C.ggml_view_4d(ctx, kb, kb.ne[0], kb.ne[1], kb.ne[2], cB, kb.nb[1], kb.nb[2], kb.nb[3], 0)
		C.ggml_backend_view_init(kb)
	}
	b.extra = append(b.extra, C.ggml_set_rows(ctx, kb, src, C.ggml_reshape_3d(ctx, ts.t, 1, 1, 1)))
	if !tvp.grp.vt {
		// Values kept as the keys: one set_rows at the slot as well.
		vb := tvp.grp.base
		if int(vb.ne[3]) > B {
			vb = C.ggml_view_4d(ctx, vb, vb.ne[0], vb.ne[1], vb.ne[2], cB, vb.nb[1], vb.nb[2], vb.nb[3], 0)
			C.ggml_backend_view_init(vb)
		}
		vsrc := C.ggml_reshape_4d(ctx, C.ggml_cont(ctx, f32(ctx, tv)), cD, 1, cG, cB)
		b.extra = append(b.extra, C.ggml_set_rows(ctx, vb, vsrc, C.ggml_reshape_3d(ctx, ts.t, 1, 1, 1)))
		b.extraDeps = append(b.extraDeps, tk, tv, ts, tc, tkp, tvp)
		return
	}
	// Values, tokens innermost: element (slot, d, g, j) is
	// slot + room*(d + D*(g + G*j)), the i-th of v's in order at slot + room*i.
	base := tvp.grp.base
	dst := C.ggml_view_2d(ctx, base, 1, C.int64_t(numel(shapeOf(base))), base.nb[0], 0)
	C.ggml_backend_view_init(dst)
	vs := C.ggml_reshape_2d(ctx, C.ggml_cont(ctx, f32(ctx, tv)), 1, cD*cG*cB)
	b.extra = append(b.extra, C.ggml_set_rows(ctx, dst, vs, tc.t))
	b.extraDeps = append(b.extraDeps, tk, tv, ts, tc, tkp, tvp)
}

// relProjT is the relative projection transposed and scaled, made once:
// nil where the backend keeps no such copy, and the graph makes it at each
// run (a transpose and a scale a read).
func (b *Backend) relProjT(tp *tensor, relScale float32) *tensor {
	dr, R1 := tp.shape[0], tp.shape[1]
	return b.madeOf(tp, fmt.Sprintf("T*%g", relScale), func(v []float32) ([]float32, []int) {
		out := make([]float32, len(v))
		for k := 0; k < dr; k++ {
			for n := 0; n < R1; n++ {
				out[n*dr+k] = v[k*R1+n] * relScale
			}
		}
		return out, []int{R1, dr}
	})
}

// relProjTSink is relProjT with one more column of -1s, ne (dr+1, R1),
// made once: against a row's relative query with its sink logit as one more
// value, the product is the bias less the sink (relSinkRow), with no pass of
// its own over the bias.
func (b *Backend) relProjTSink(tp *tensor, relScale float32) *tensor {
	dr, R1 := tp.shape[0], tp.shape[1]
	return b.madeOf(tp, fmt.Sprintf("T*%g,-1", relScale), func(v []float32) ([]float32, []int) {
		out := make([]float32, R1*(dr+1))
		for n := 0; n < R1; n++ {
			for k := 0; k < dr; k++ {
				out[n*(dr+1)+k] = v[k*R1+n] * relScale
			}
			out[n*(dr+1)+dr] = -1
		}
		return out, []int{R1, dr + 1}
	})
}

// sinkBias is each row's bias at each distance less its sink logit, ne
// (R1, HB), from rel ne (dr, HB) and sinks ne (1, HB): one product with
// projS (relProjTSink), else the product with pT and a subtraction. The
// sink in the product, the bias is written once, and at a K of 17 cuBLAS
// does not split the sum (finding 297).
func sinkBias(ctx *C.struct_ggml_context, pT, projS *C.struct_ggml_tensor, tr, tsk *tensor, dr int, HB C.int64_t) *C.struct_ggml_tensor {
	rel := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(dr), HB)
	sinks := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), 1, HB)
	if projS != nil {
		return C.ggml_mul_mat(ctx, projS, C.ggml_concat(ctx, rel, sinks, 0))
	}
	return C.ggml_sub(ctx, C.ggml_mul_mat(ctx, pT, rel), sinks)
}

// relProjTSinkFor is relProjTSink when relSinkRow, else nil.
func (b *Backend) relProjTSinkFor(tp *tensor, relScale float32) *tensor {
	if !relSinkRow() {
		return nil
	}
	return b.relProjTSink(tp, relScale)
}

// madeT is t's ggml tensor, nil for no tensor.
func madeT(t *tensor) *C.struct_ggml_tensor {
	if t == nil {
		return nil
	}
	return t.t
}

// RelAttendPool is RelAttend for the B rows of a pool (engine.RelRows):
// the bias of each head at each distance for every row in one matmul, one
// gather by the slots' distances (the same in every row), then one k·q,
// one softmax with each row's mask and the sink, and one v·scores.
func (b *Backend) RelAttendPool(q, kp, vp, rel, relProj, sinks, idx, hidden engine.Tensor, from, to int, scale, relScale float32) engine.Tensor {
	tq, tkp, tvp, tr, tsk, ti, th := as(q), as(kp), as(vp), as(rel), as(sinks), as(idx), as(hidden)
	tp := as(relProj)
	dr, R1 := tp.shape[0], tp.shape[1]
	proj := b.relProjT(tp, relScale)
	B, H, D := tq.shape[0], tq.shape[1], tq.shape[3]
	G := tkp.shape[1]
	per := H / G
	n := to - from
	zero := b.zeroSinks(H)
	f32read := envvar.Getenv("MEMDOORLLM_GGML_REL_F32") == "1"
	if !tvp.grp.vt {
		return b.relFlashPoolAttend(tq, tkp, tvp, tr, tp, proj, tsk, ti, th, zero, from, n, scale, relScale)
	}
	return b.op(engine.F32, []int{B, H, 1, D}, []*tensor{tq, tkp, tvp, tr, tp, proj, tsk, ti, th, zero}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cn, cH, cG, cper, cD, cB := C.int64_t(n), C.int64_t(H), C.int64_t(G), C.int64_t(per), C.int64_t(D), C.int64_t(B)
		// The slots from.. of every row: the keys ne (D, n, G, B), the
		// values tokens innermost ne (n, D, G, B).
		kb, vb := tkp.grp.base, tvp.grp.base
		kk := C.ggml_view_4d(ctx, kb, cD, cn, cG, cB, kb.nb[1], kb.nb[2], kb.nb[3], C.size_t(from)*C.size_t(kb.nb[1]))
		C.ggml_backend_view_init(kk)
		vT := C.ggml_view_4d(ctx, vb, cn, cD, cG, cB, vb.nb[1], vb.nb[2], vb.nb[3], C.size_t(from)*C.size_t(vb.nb[0]))
		C.ggml_backend_view_init(vT)
		if f32read {
			// For tests, as RelAttend: the query is not rounded to f16.
			if tkp.kv8() {
				kk = C.ggml_cast(ctx, kk, C.GGML_TYPE_F32)
			} else {
				kk = C.ggml_cast(ctx, C.ggml_cont(ctx, kk), C.GGML_TYPE_F32)
			}
			vT = C.ggml_cast(ctx, C.ggml_cont(ctx, vT), C.GGML_TYPE_F32)
		}
		var pT *C.struct_ggml_tensor
		if proj != nil {
			pT = proj.t
		} else {
			pT = C.ggml_scale(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tp))), C.float(relScale))
		}
		// The bias of each row's heads at each distance, ne (H*B, extent+1),
		// less each row's sink logit (RelAttend), then each slot's: rows of
		// that table by the slot's distance, ne (H*B, n), turned to
		// (n, 1, H, B).
		rows := C.ggml_mul_mat(ctx, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(dr), cH*cB), pT)
		rows = C.ggml_sub(ctx, rows, C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tsk)), cH*cB, 1))
		bias := C.ggml_get_rows(ctx, C.ggml_reshape_3d(ctx, rows, cH*cB, C.int64_t(R1), 1), C.ggml_reshape_2d(ctx, ti.t, cn, 1))
		bias = C.ggml_reshape_4d(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, C.ggml_reshape_2d(ctx, bias, cH*cB, cn))), cn, 1, cH, cB)
		qq := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), cD, cper, cG, cB)
		kq := C.ggml_reshape_4d(ctx, C.ggml_mul_mat(ctx, kk, qq), cn, 1, cH, cB) // ne (n, per, G, B) -> (n, 1, H, B)
		scores := C.ggml_add(ctx, C.ggml_scale(ctx, kq, C.float(scale)), bias)
		p := C.ggml_soft_max_ext(ctx, scores, th.t, 1, 0) // th ne (n, 1, 1, B)
		C.ggml_soft_max_add_sinks(p, zero.t)
		out := C.ggml_mul_mat(ctx, vT, C.ggml_reshape_4d(ctx, p, cn, cper, cG, cB)) // ne (D, per, G, B)
		return C.ggml_reshape_4d(ctx, out, cD, 1, cH, cB)
	})
}

// RelPoolRow is row j's slots from..to-1 of a pool as a key and a value
// cache of their own (engine.RelRows), whose first token is at position
// first. A slot past the pool's room is in it at its place mod room (a
// ring). The buffers have no room past the tokens: a row is taken back
// to be pooled again, or by a conversation that has ended; the 50% that
// appendCache gives a growing cache was a third of every ended
// conversation's caches (cache f16 [1 8 3264 128] for 2,176 tokens on an
// RTX 5090, 2026-11-28). The first append moves it to a buffer with room.
func (b *Backend) RelPoolRow(kp, vp engine.Tensor, j, from, to, first int) (engine.Tensor, engine.Tensor) {
	n := to - from
	if n <= 0 {
		return nil, nil
	}
	return b.poolRowCache(as(kp), j, from, n, first, false), b.poolRowCache(as(vp), j, from, n, first, true)
}

func (b *Backend) poolRowCache(p *tensor, j, from, n, first int, vt bool) *tensor {
	room := p.shape[2]
	if n > room {
		panic(fmt.Sprintf("ggml: %d slots of a row of %d", n, room))
	}
	return b.poolRunsCache(p, j, ringRuns(from, n, room), first, vt)
}

// poolRunsCache is the runs of slots of row j of a pool, one after the
// other, as a cache of their own whose first token is at position first.
func (b *Backend) poolRunsCache(p *tensor, j int, runs [][2]int, first int, vt bool) *tensor {
	G, D := p.shape[1], p.shape[3]
	n := 0
	for _, r := range runs {
		n += r[1]
	}
	piece := func(from, n int) *tensor {
		return b.kv8Op(p, []int{1, G, n, D}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			base := p.grp.base
			off := C.size_t(j) * C.size_t(base.nb[3])
			if p.grp.vt {
				v := C.ggml_view_4d(ctx, base, C.int64_t(n), C.int64_t(D), C.int64_t(G), 1, base.nb[1], base.nb[2], base.nb[3], off+C.size_t(from)*C.size_t(base.nb[0]))
				return C.ggml_cont(ctx, C.ggml_permute(ctx, v, 1, 0, 2, 3))
			}
			v := C.ggml_view_4d(ctx, base, C.int64_t(D), C.int64_t(n), C.int64_t(G), 1, base.nb[1], base.nb[2], base.nb[3], off+C.size_t(from)*C.size_t(base.nb[1]))
			if p.kv8() {
				return contQ8(ctx, v)
			}
			return C.ggml_cont(ctx, v)
		})
	}
	var pieces []*tensor
	for _, r := range runs {
		pieces = append(pieces, piece(r[0], r[1]))
	}
	shape := []int{1, G, n, D}
	b.mu.Lock()
	defer b.mu.Unlock()
	grp := b.newCacheBufferSpare(shape, 2, vt, first, 0)
	done := 0
	for i, pc := range pieces {
		b.writeCache(grp, pc, done)
		done += runs[i][1]
	}
	out := &tensor{shape: shape, dt: engine.F16, grp: grp, cacheLen: n}
	memMu.Lock()
	grp.refs++
	memMu.Unlock()
	out.t = b.cacheView(grp, shape)
	b.mu.Unlock()
	b.track(out)
	b.mu.Lock()
	return out
}

// ringRuns are the n slots from.. of a ring of room as they lie in its
// buffer, each run its first place and its length: one run, or two in a
// ring that went round. A slot before 0 is at its place mod room too.
func ringRuns(from, n, room int) [][2]int {
	at := (from%room + room) % room
	runs := [][2]int{{at, min(n, room-at)}}
	if rest := n - runs[0][1]; rest > 0 {
		runs = append(runs, [2]int{0, rest})
	}
	return runs
}

// RelPoolSetRow writes k and v [1, G, n, D] into row j of a pool at the
// slots end-n..end-1, each at its place mod room, now (engine.RelRows): a
// conversation joining a batch's row while the other rows stay. The other
// slots of the row keep what they held; its mask hides them.
func (b *Backend) RelPoolSetRow(kp, vp, k, v engine.Tensor, j, end int) {
	if k == nil {
		return
	}
	n, room := k.Shape()[2], kp.Shape()[2]
	if n > room {
		panic(fmt.Sprintf("ggml: a row of %d tokens joins a pool of %d slots", n, room))
	}
	runs := ringRuns(end-n, n, room)
	type piece struct {
		k, v *tensor
		at   int
	}
	var pieces []piece
	if len(runs) == 1 {
		pieces = append(pieces, piece{as(k), as(v), runs[0][0]})
	} else {
		done := 0
		for _, r := range runs {
			pieces = append(pieces, piece{as(b.Slice(k, 2, done, done+r[1])), as(b.Slice(v, 2, done, done+r[1])), r[0]})
			done += r[1]
		}
	}
	tkp, tvp := as(kp), as(vp)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	for _, p := range pieces {
		b.writeCacheRowAt(tkp.grp, p.k, j, p.at)
		b.writeCacheRowAt(tvp.grp, p.v, j, p.at)
	}
	if b.rowsHeld == 0 {
		b.flushLocked()
	}
}

// PadRows is padDecode (engine.RelRows): on where steps are recorded.
func (b *Backend) PadRows() bool { return b.padDecode() }

// StepRowInts is f(offsets) as an I32 tensor of shape (engine.RelRows):
// in a batched step being recorded, an input filled with f of each run's
// offsets.
func (b *Backend) StepRowInts(offsets []int, f func([]int) []int32, shape ...int) engine.Tensor {
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	if rs == nil || rs.offs == nil {
		return b.FromInt32(f(offsets), shape...)
	}
	t := b.replayInput(engine.I32, shape...)
	setInt32(t, f(rs.offs))
	b.mu.Lock()
	rs.rowIns = append(rs.rowIns, rowInput{t: t, ints: f})
	b.mu.Unlock()
	return t
}

// StepRowFloats is StepRowInts for F32 (engine.RelRows).
func (b *Backend) StepRowFloats(offsets []int, f func([]int) []float32, shape ...int) engine.Tensor {
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	if rs == nil || rs.offs == nil {
		return b.FromFloats(f(offsets), shape...)
	}
	t := b.replayInput(engine.F32, shape...)
	setFloat32(t, f(rs.offs))
	b.mu.Lock()
	rs.rowIns = append(rs.rowIns, rowInput{t: t, floats: f})
	b.mu.Unlock()
	return t
}

// rowInput is a batched step's input made of the rows' offsets.
type rowInput struct {
	t      *tensor
	ints   func([]int) []int32
	floats func([]int) []float32
}

func (in rowInput) fill(rs *recording, offs []int) {
	if in.ints != nil {
		rs.setI(in.t, in.ints(offs))
	} else {
		rs.setF(in.t, in.floats(offs))
	}
}

var _ engine.RelRows = (*Backend)(nil)

// relFlashPool is MEMDOORLLM_GGML_REL_FA_POOL=1 (a default on CUDA from two
// streams on, defaults.go; 0 turns it off) for heads of D: a pool's
// values are kept a row of D a token and its rows' attention is ggml's
// flash attention over the pool in place, one query a row, with the bias
// indexed by each slot's distance (RelAttendPool). On CUDA heads of 64 or
// 128, the sizes its kernels with a bias are built for; f16 keys (not
// MEMDOORLLM_KV=q8_0), and not under MEMDOORLLM_GGML_REL_F32.
func (b *Backend) relFlashPool(D int, keys C.enum_ggml_type) bool {
	return envvar.Getenv("MEMDOORLLM_GGML_REL_FA_POOL") == "1" && keys == C.GGML_TYPE_F16 &&
		envvar.Getenv("MEMDOORLLM_GGML_REL_F32") != "1" && (b.cpu || D == 64 || D == 128)
}

// fattnLiveOp in op_params[fattnLiveParam] of a FLASH_ATTN_EXT node has
// ggml-cuda read each sequence's keys and values up to its last column the
// mask leaves visible (MEMDOORLLM_FATTN_LIVE in
// scripts/ggml-patches/fattn-live.py). A ggml without the patch ignores it.
const (
	fattnLiveOp    = 0x4c495645
	fattnLiveParam = 15
)

// faLive is MEMDOORLLM_GGML_FA_LIVE=1: a pool's flash attention
// (relFlashPoolAttend) reads each row's slots up to the last one its mask
// leaves visible, not the whole pool or ring. The slots left out are
// masked with -inf and add nothing: the result's bits are unchanged.
// From two rows a step: one row's 48 scans of its masks cost what they
// save (one stream of 1,100 in, 155.9 → 153.6 tok/s, RTX 5090, 2026-12-11).
func faLive() bool { return envvar.Getenv("MEMDOORLLM_GGML_FA_LIVE") == "1" }

// relFlashPoolAttend is RelAttendPool by flash attention: the queries ne
// (D, 1, H, B), the pool's keys and values ne (D, n, G, B) read where they
// lie, each row's bias of each head at each distance ne (extent+1, H, B)
// less its sink logit, indexed by the slots' distances (the same in every
// row, taken B times by a gather on the device) and each row's mask.
func (b *Backend) relFlashPoolAttend(tq, tkp, tvp, tr, tp, proj, tsk, ti, th, zero *tensor, from, n int, scale, relScale float32) engine.Tensor {
	B, H, D := tq.shape[0], tq.shape[1], tq.shape[3]
	G := tkp.shape[1]
	dr, R1 := tp.shape[0], tp.shape[1]
	rowsOf := b.zeroRows(B)
	projS := b.relProjTSinkFor(tp, relScale)
	return b.op(engine.F32, []int{B, H, 1, D}, []*tensor{tq, tkp, tvp, tr, tp, proj, projS, tsk, ti, th, zero, rowsOf}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		cn, cH, cG, cD, cB := C.int64_t(n), C.int64_t(H), C.int64_t(G), C.int64_t(D), C.int64_t(B)
		kb, vb := tkp.grp.base, tvp.grp.base
		kk := C.ggml_view_4d(ctx, kb, cD, cn, cG, cB, kb.nb[1], kb.nb[2], kb.nb[3], C.size_t(from)*C.size_t(kb.nb[1]))
		C.ggml_backend_view_init(kk)
		vv := C.ggml_view_4d(ctx, vb, cD, cn, cG, cB, vb.nb[1], vb.nb[2], vb.nb[3], C.size_t(from)*C.size_t(vb.nb[1]))
		C.ggml_backend_view_init(vv)
		var pT *C.struct_ggml_tensor
		if proj != nil {
			pT = proj.t
		} else {
			pT = C.ggml_scale(ctx, C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tp))), C.float(relScale))
		}
		bias := sinkBias(ctx, pT, madeT(projS), tr, tsk, dr, cH*cB) // ne (extent+1, H*B)
		bias = C.ggml_reshape_3d(ctx, bias, C.int64_t(R1), cH, cB)
		bins := C.ggml_get_rows(ctx, C.ggml_reshape_2d(ctx, ti.t, cn, 1), rowsOf.t) // ne (n, B)
		mask := C.ggml_cast(ctx, C.ggml_reshape_4d(ctx, th.t, cn, 1, 1, cB), C.GGML_TYPE_F16)
		q := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), cD, 1, cH, cB)
		r := C.ggml_flash_attn_ext(ctx, q, kk, vv, mask, C.float(scale), 0, 0) // ne (D, H, 1, B)
		C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
		C.ggml_flash_attn_ext_set_sinks(r, zero.t)
		C.ggml_flash_attn_ext_set_bias(r, bias, bins)
		if faLive() && B >= 2 {
			r.op_params[fattnLiveParam] = C.int32_t(fattnLiveOp)
		}
		return C.ggml_reshape_4d(ctx, r, cD, 1, cH, cB)
	})
}
