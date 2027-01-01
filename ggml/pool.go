//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"fmt"

	"github.com/guregodevo/memdoorllm/envvar"

	"github.com/guregodevo/memdoorllm/engine"
)

// A batched decode step's attention read each conversation's own cache:
// about nine kernels a conversation in every attention layer, 1.9 ms a
// conversation a step on the 27B at 32 (2026-11-22). A pool keeps the B
// conversations' keys and values of one layer in one cache buffer, B rows
// of room tokens, as llama.cpp keeps its sequences' streams: one
// set_rows writes every row's new key, one the values, and one k·q, one
// softmax with a [B, L] mask and one v·scores read every row.

// kvPool is one attention layer's keys and values for B conversations.
type kvPool struct {
	b          *Backend
	k, v       *tensor // views of the whole buffers, [B, Hk, room, D]; they hold the buffers
	rows, room int
	hk, d, dv  int
}

// PoolKV copies conversation j's keys ks[j] and values vs[j] [1, Hk, Lj, D]
// (nil for a conversation with none yet) into a new pool of room tokens a
// row (engine.KVPooler).
func (b *Backend) PoolKV(ks, vs []engine.Tensor, hk, d, dv, room int) engine.Pool {
	B := len(ks)
	if len(b.devs) > 1 {
		// The pool lies with the caches it is made of (a layer's device).
		b.mu.Lock()
		b.toDeviceLocked(b.firstDevice(ks))
		b.mu.Unlock()
	}
	room = b.poolRoom(room)
	p := &kvPool{b: b, rows: B, room: room, hk: hk, d: d, dv: dv}
	// Attend reads the values with v·scores, which takes them transposed:
	// a pool's values stay f16 under MEMDOORLLM_KV=q8_0, its keys need not.
	kShape := []int{B, hk, room, d}
	p.k = b.poolBuffer(kShape, false, b.cacheType(kShape, false))
	if dv > 0 { // none for a pool of keys alone
		p.v = b.poolBuffer([]int{B, hk, room, dv}, !b.flash && !sparseDecode, C.GGML_TYPE_F16)
	}
	b.mu.Lock()
	if b.rec0 != nil {
		// The copies would be nodes of the recorded step, run again at
		// every replay from a pool freed after it.
		b.rec0.spoil("a pool made while a step is recorded")
	}
	if b.rec == nil {
		b.newRec()
	}
	for j := range ks {
		if ks[j] == nil {
			continue
		}
		b.writeCacheRow(p.k.grp, as(ks[j]), j)
		if p.v != nil {
			b.writeCacheRow(p.v.grp, as(vs[j]), j)
		}
	}
	b.mu.Unlock()
	return p
}

// writeCacheRow copies x [1, H, L, D] into row j of a pool buffer, at its
// first token. Called with b.mu held.
func (b *Backend) writeCacheRow(grp *batch, x *tensor, j int) { b.writeCacheRowAt(grp, x, j, 0) }

// writeCacheRowAt is writeCacheRow at token off of the row. Called with
// b.mu held.
func (b *Backend) writeCacheRowAt(grp *batch, x *tensor, j, off int) {
	if len(b.devs) > 1 {
		d := b.devOf(&tensor{grp: grp})
		b.toDeviceLocked(d)
		if b.rec == nil {
			b.newRec()
		}
		x = b.sourceOn(x, d)
	}
	b.holdGrp(grp)
	m := ne(x.shape)
	base := grp.base
	if base._type == C.GGML_TYPE_Q8_0 {
		b.writeQ8(base, j, x, off)
		return
	}
	var dst *C.struct_ggml_tensor
	if grp.vt {
		d := C.ggml_view_4d(b.rec, base, m[1], m[0], m[2], m[3], base.nb[1], base.nb[2], base.nb[3], C.size_t(j)*C.size_t(base.nb[3])+C.size_t(off)*C.size_t(base.nb[0]))
		C.ggml_backend_view_init(d)
		dst = C.ggml_permute(b.rec, d, 1, 0, 2, 3)
	} else {
		dst = C.ggml_view_4d(b.rec, base, m[0], m[1], m[2], m[3], base.nb[1], base.nb[2], base.nb[3], C.size_t(j)*C.size_t(base.nb[3])+C.size_t(off)*C.size_t(base.nb[1]))
	}
	C.ggml_backend_view_init(dst)
	b.extra = append(b.extra, sited(C.ggml_cpy(b.rec, cacheSource(b.rec, x), dst)))
	b.extraDeps = append(b.extraDeps, x)
}

func (p *kvPool) Rows() int { return p.rows }
func (p *kvPool) Room() int { return p.room }

// Tensors are what holds the pool, for pinning.
func (p *kvPool) Tensors() []engine.Tensor {
	if p.v == nil {
		return []engine.Tensor{p.k}
	}
	return []engine.Tensor{p.k, p.v}
}

// Append writes k, v [B, Hk, 1, D] at row j's token at[j].
func (p *kvPool) Append(k, v engine.Tensor, at []int) {
	b := p.b
	tk := as(k)
	var tv *tensor
	if p.v != nil {
		tv = as(v)
	}
	B := len(at) // the pool's first rows, when fewer than it holds (engine.RowPrefix)
	b.mu.Lock()
	b.toDeviceOf(p.k)
	rs := b.rec0
	b.mu.Unlock()
	recorded := rs != nil && rs.offs != nil && len(rs.offs) == B
	if rs != nil && !recorded {
		rs.spoil("a pool append outside a batched step")
	}
	// Keys: one row a conversation, at its token.
	var kIdx *tensor
	if recorded {
		kIdx = b.here(rs.posB)
	} else {
		pos := make([]int32, B)
		for j, a := range at {
			pos[j] = int32(a)
		}
		kIdx = as(b.FromInt32(pos, B))
	}
	// Values, tokens innermost: element (t, d, h, j) is
	// t + room*(d + Dv*(h + Hk*j)); a token's elements in order are its
	// Dv*Hk values of each row.
	m := p.dv * p.hk
	var vIdx *tensor
	if p.v != nil && p.v.grp.vt {
		if recorded {
			vIdx = b.here(b.replayPoolCols(p.room, m))
		} else {
			vIdx = as(b.FromInt32(poolColsAt(at, p.room, m), B*m))
		}
	}
	b.mu.Lock()
	if b.rec == nil {
		b.newRec()
	}
	// A step's slots are its inputs, made once for every device. here
	// sends them while a step is recorded over several; in a step that is
	// not recorded they are copied to this one (sourceOn). Read as they
	// were, set_rows on one card read the other's memory (two RTX PRO
	// 6000, 2027-01-01: "an illegal memory access").
	kIdx = b.hereLocked(kIdx)
	if vIdx != nil {
		vIdx = b.hereLocked(vIdx)
	}
	ctx := b.rec
	// The rows as they lie when they are contiguous (a step's keys rotated
	// where the projection left them): set_rows reads them there.
	src := contig(ctx, f32(ctx, tk)) // ne (D, 1, Hk, B)
	if p.k.kv8() {
		src = C.ggml_cont(ctx, q8Source(ctx, tk))
	}
	idx := C.ggml_reshape_3d(ctx, kIdx.t, 1, 1, C.int64_t(B))
	firstRows := func(base *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		if B == p.rows {
			return base
		}
		v := C.ggml_view_4d(ctx, base, base.ne[0], base.ne[1], base.ne[2], C.int64_t(B), base.nb[1], base.nb[2], base.nb[3], 0)
		C.ggml_backend_view_init(v)
		return v
	}
	b.extra = append(b.extra, sited(C.ggml_set_rows(ctx, firstRows(p.k.grp.base), src, idx)))
	b.extraDeps = append(b.extraDeps, tk, kIdx)
	if p.v == nil {
		b.mu.Unlock()
		return
	}
	vs := contig(ctx, f32(ctx, tv)) // ne (Dv, 1, Hk, B)
	if p.v.grp.vt {
		base := p.v.grp.base
		dst := C.ggml_view_2d(ctx, base, 1, C.int64_t(numel(shapeOf(base))), base.nb[0], 0)
		C.ggml_backend_view_init(dst)
		b.extra = append(b.extra, sited(C.ggml_set_rows(ctx, dst, C.ggml_reshape_2d(ctx, vs, 1, C.int64_t(B*m)), vIdx.t)))
		b.extraDeps = append(b.extraDeps, tv, vIdx)
	} else {
		b.extra = append(b.extra, sited(C.ggml_set_rows(ctx, firstRows(p.v.grp.base), vs, idx)))
		b.extraDeps = append(b.extraDeps, tv)
	}
	b.mu.Unlock()
}

// WriteAt writes k [B, Hk, 1, D] at row j's slot idx[j] of the keys
// (engine.PoolWriter), a node after the writes before it.
func (p *kvPool) WriteAt(k, idx engine.Tensor) {
	b := p.b
	tk, ti := as(k), as(idx)
	B := tk.shape[0]
	b.mu.Lock()
	defer b.mu.Unlock()
	// The write runs on the pool's device, as Append's. The slots are a
	// step's input, made once for every layer: on another device they are
	// sent there (a step recorded over several) or copied. Read as they
	// were, set_rows on one card read the other's memory (two RTX PRO
	// 6000, 2027-01-01: "an illegal memory access").
	b.toDeviceOf(p.k)
	if b.rec == nil {
		b.newRec()
	}
	ti = b.hereLocked(ti)
	ctx := b.rec
	src := C.ggml_cont(ctx, f32(ctx, tk))
	if p.k.kv8() {
		src = C.ggml_cont(ctx, q8Source(ctx, tk))
	}
	base := p.k.grp.base
	if B != p.rows {
		base = C.ggml_view_4d(ctx, base, base.ne[0], base.ne[1], base.ne[2], C.int64_t(B), base.nb[1], base.nb[2], base.nb[3], 0)
		C.ggml_backend_view_init(base)
	}
	i := C.ggml_reshape_3d(ctx, contig(ctx, ti.t), 1, 1, C.int64_t(B))
	b.extra = append(b.extra, sited(C.ggml_set_rows(ctx, base, src, i)))
	b.extraDeps = append(b.extraDeps, tk, ti)
}

var _ engine.PoolWriter = (*kvPool)(nil)

// pickedMask is the pool mask lm [B, 1, 1, L] of rows lens with every cell
// but those of each row's live picks' blocks and its own unfinished block
// -Inf (kvPool.AttendPicked), by ggml_top_k_mask in one pass; a pick is
// live while its block's score, of pick.scores [B, nb], is not -Inf.
func (b *Backend) pickedMask(lm *tensor, lens []int, L int, pick *pickArgs) *tensor {
	B, r := len(lens), pick.r
	if L%r != 0 {
		panic(fmt.Sprintf("ggml: picked attention over %d keys, not whole blocks of %d", L, r))
	}
	offs := make([]int, B)
	for j, n := range lens {
		offs[j] = n - 1
	}
	// Each row's own unfinished block: its cells past the row are the
	// pool mask's -Inf already.
	own := as(b.StepRowInts(offs, func(o []int) []int32 {
		v := make([]int32, 0, len(o)*r)
		for _, q := range o {
			for j := range r {
				v = append(v, int32((q+1)/r*r+j))
			}
		}
		return v
	}, B, r))
	return as(b.op(engine.F32, []int{B, 1, 1, L}, []*tensor{lm, pick.picks, pick.scores, own}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		base := C.ggml_reshape_2d(ctx, contig(ctx, lm.t), C.int64_t(L), C.int64_t(B))
		// Block n's cells n*r.. for each of the scores' blocks; those past
		// L are out of the mask's range, which ggml_top_k_mask skips.
		nb := pick.scores.shape[1]
		cells := C.ggml_cast(ctx, C.ggml_reshape_2d(ctx, C.ggml_arange(ctx, 0, C.float(nb*r), 1), C.int64_t(r), C.int64_t(nb)), C.GGML_TYPE_I32)
		res := C.ggml_top_k_mask(ctx, base, contig(ctx, pick.picks.t), contig(ctx, pick.scores.t), cells, contig(ctx, own.t)) // ne (L, B)
		return C.ggml_reshape_4d(ctx, res, C.int64_t(L), 1, 1, C.int64_t(B))
	}))
}

// poolColsAt is the elements of each row's token at[j] in a transposed
// value pool of room tokens, m elements a token a row.
func poolColsAt(at []int, room, m int) []int32 {
	v := make([]int32, len(at)*m)
	for j, a := range at {
		for i := 0; i < m; i++ {
			v[j*m+i] = int32(a + room*(i+m*j))
		}
	}
	return v
}

// Attend is attention for q [B, H, 1, D], row j over its first lens[j]
// keys -> [B, H, 1, Dv]. The rows read the pool padded to one length, the
// keys past each row's masked.
func (p *kvPool) Attend(q engine.Tensor, lens []int, scale float32) engine.Tensor {
	return p.attend(q, lens, scale, 0)
}

// AttendWindow is Attend, row j over its last w of its first lens[j] keys
// (a sliding window; engine.WindowPool).
func (p *kvPool) AttendWindow(q engine.Tensor, lens []int, w int, scale float32) engine.Tensor {
	return p.attend(q, lens, scale, w)
}

// AttendMasked is Attend with extra [B, n] added to row j's mask over its
// first keys, n at least the keys read (engine.MaskedPool): an indexer's
// pick of the keys each row reads.
func (p *kvPool) AttendMasked(q engine.Tensor, lens []int, scale float32, extra engine.Tensor) engine.Tensor {
	return p.attendExtra(q, lens, scale, 0, as(extra), 0, nil)
}

// AttendKept is AttendMasked told keep (engine.KeptPool): a pool whose
// values lie as flash attention reads them (sparseDecode) is read by
// flash attention told it, which on CUDA gathers the keys each row's mask
// leaves when that pays (fattn.cu) and reads only those.
func (p *kvPool) AttendKept(q engine.Tensor, lens []int, scale float32, extra engine.Tensor, keep int) engine.Tensor {
	return p.attendExtra(q, lens, scale, 0, as(extra), keep, nil)
}

// pickArgs are a step's block picks for AttendPicked.
type pickArgs struct {
	picks, scores *tensor
	r             int
}

// AttendPicked is attention over each row's keys its picks leave
// (engine.PickedPool): the mask is the pool's own with every cell but
// those of the live picks' blocks and of the row's own unfinished block
// -Inf, made by ggml_top_k_mask in one pass.
func (p *kvPool) AttendPicked(q engine.Tensor, lens []int, scale float32, picks, scores engine.Tensor, r, keep int) engine.Tensor {
	return p.attendExtra(q, lens, scale, 0, nil, keep, &pickArgs{as(picks), as(scores), r})
}

var _ engine.PickedPool = (*kvPool)(nil)

func (p *kvPool) attend(q engine.Tensor, lens []int, scale float32, w int) engine.Tensor {
	return p.attendExtra(q, lens, scale, w, nil, 0, nil)
}

// poolRoom is a pool's room for room tokens: whole tiles of keys of
// ggml-cuda's flash kernel (256, FATTN_KQ_STRIDE) with sparseDecode on a
// GPU, else of kvPad. The kernel reads only the kept keys when the keys it
// is given are whole tiles: a step past its last bucket reads the whole
// room, and a room of 32s made 640 of 2,338 attention calls of a 32k
// conversation's decode read every key, 0.75 ms each against 15 us, 19%
// of its kernels on an RTX 3090 (2026-12-23).
func (b *Backend) poolRoom(room int) int {
	pad := b.poolPad()
	return (room + pad - 1) / pad * pad
}

// poolPad is the multiple of tokens a pool's room and an unrecorded step's
// keys are read in (poolRoom).
func (b *Backend) poolPad() int {
	if sparseDecode && !b.cpu {
		return 256
	}
	return kvPad
}

// sparseDecode is MEMDOORLLM_GGML_SPARSE_DECODE=1: pools keep their values
// as flash attention reads them, tokens outermost, and a step's masked
// attention over one is flash attention told the most keys a row keeps
// (kvPool.AttendKept). A 32k conversation of Qwen4-35B-A3B on an RTX 3090
// read all of it at each of 10 layers: ~1.9 ms of a 13.1 ms step
// (2026-12-22).
var sparseDecode = envvar.Getenv("MEMDOORLLM_GGML_SPARSE_DECODE") == "1"

func (p *kvPool) attendExtra(q engine.Tensor, lens []int, scale float32, w int, extra *tensor, keep int, pick *pickArgs) engine.Tensor {
	b := p.b
	tq := as(q)
	B, H := tq.shape[0], tq.shape[1]
	longest := 0
	for _, n := range lens {
		longest = max(longest, n)
	}
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	recorded := rs != nil && rs.offs != nil && len(rs.offs) == B
	var L int
	var mask *tensor
	if recorded {
		// A recorded step reads a bucket, recorded again when a row fills it.
		L = min(p.room, (longest-1+replayAhead+replayBucket)/replayBucket*replayBucket)
		soft := L
		if L < p.room {
			soft = L - replayAhead
		}
		for j := range rs.limits {
			rs.limits[j] = min(rs.limits[j], L)
			rs.soft[j] = min(rs.soft[j], soft)
		}
		mask = b.here(b.replayPoolMask(L, w))
	} else {
		if rs != nil {
			rs.spoil("pool attention outside a batched step")
		}
		pad := b.poolPad()
		L = min(p.room, (longest+pad-1)/pad*pad)
		if p.b.padDecode() {
			// Read as a recorded step reads: padded to its bucket, masked.
			L = min(p.room, (longest-1+replayBucket)/replayBucket*replayBucket)
		}
		mask = as(b.FromFloats(poolMaskAt(lens, L, w), B, 1, 1, L))
	}
	if pick != nil {
		mask = b.pickedMask(mask, lens, L, pick)
	}
	if extra != nil {
		lm := mask
		mask = as(b.op(engine.F32, []int{B, 1, 1, L}, []*tensor{lm, extra}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			e := C.ggml_view_2d(ctx, extra.t, C.int64_t(L), C.int64_t(B), extra.t.nb[1], 0)
			e = C.ggml_reshape_4d(ctx, C.ggml_cont(ctx, e), C.int64_t(L), 1, 1, C.int64_t(B))
			return C.ggml_add(ctx, lm.t, e)
		}))
	}
	kShape, vShape := []int{B, p.hk, L, p.d}, []int{B, p.hk, L, p.dv}
	sk := b.sinks
	if sparseDecode && !p.v.grp.vt && sk == nil && b.softcap == 0 {
		// Flash attention over the pool, read where it lies.
		return b.op(engine.F32, []int{B, H, 1, p.dv}, []*tensor{tq, p.k, p.v, mask}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			kk := cachePrefix(ctx, p.k.grp, kShape) // ne (D, L, Hk, B)
			vv := cachePrefix(ctx, p.v.grp, vShape) // ne (Dv, L, Hk, B)
			m := C.ggml_cast(ctx, C.ggml_reshape_4d(ctx, contig(ctx, mask.t), C.int64_t(L), 1, 1, C.int64_t(B)), C.GGML_TYPE_F16)
			qq := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), C.int64_t(p.d), 1, C.int64_t(H), C.int64_t(B))
			r := C.ggml_flash_attn_ext(ctx, qq, kk, vv, m, C.float(scale), 0, 0) // ne (Dv, H, 1, B)
			C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
			if !bool(C.ggml_backend_supports_op(b.be, r)) {
				// No flash kernel for these heads on this backend (ggml-cuda
				// has none for a head of 16): the masked attention.
				kq := b.scores(C.ggml_mul_mat(ctx, kk, f32(ctx, tq))) // ne (L, 1, H, B)
				pr := b.softmax(ctx, kq, mask.t, scale, nil)
				return C.ggml_mul_mat(ctx, valuesT(ctx, vv, p.v.kv8()), pr) // ne (Dv, 1, H, B)
			}
			if keep > 0 && keep < L {
				C.ggml_flash_attn_ext_set_n_kv_max(r, C.int32_t(keep))
			}
			return C.ggml_reshape_4d(ctx, r, C.int64_t(p.dv), 1, C.int64_t(H), C.int64_t(B))
		})
	}
	if rep := H / p.hk; gqaRows && rep > 1 && H%p.hk == 0 {
		// The rep query heads that share a key head are the rows of one
		// matmul against it (MEMDOORLLM_GGML_GQA_ROWS=1), so each key and value
		// is read once: broadcast to every query head, the 27B's keys
		// were read six times, 3.6 ms of a 25 ms step at 20 rows (RTX 5090).
		return b.op(engine.F32, []int{B, H, 1, p.dv}, withSinks([]*tensor{tq, p.k, p.v, mask}, sk), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			kk := cachePrefix(ctx, p.k.grp, kShape) // ne (D, L, Hk, B)
			vv := cachePrefix(ctx, p.v.grp, vShape) // ne (Dv, L, Hk, B)
			q := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tq)), C.int64_t(p.d), C.int64_t(rep), C.int64_t(p.hk), C.int64_t(B))
			kq := b.scores(C.ggml_mul_mat(ctx, kk, q)) // ne (L, rep, Hk, B)
			m := C.ggml_repeat_4d(ctx, mask.t, C.int64_t(L), C.int64_t(rep), 1, C.int64_t(B))
			pr := b.softmax(ctx, kq, m, scale, sk)
			out := C.ggml_mul_mat(ctx, valuesT(ctx, vv, p.v.kv8()), pr) // ne (Dv, rep, Hk, B)
			return C.ggml_reshape_4d(ctx, out, C.int64_t(p.dv), 1, C.int64_t(H), C.int64_t(B))
		})
	}
	return b.op(engine.F32, []int{B, H, 1, p.dv}, withSinks([]*tensor{tq, p.k, p.v, mask}, sk), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		kk := cachePrefix(ctx, p.k.grp, kShape)               // ne (D, L, Hk, B)
		vv := cachePrefix(ctx, p.v.grp, vShape)               // ne (Dv, L, Hk, B)
		kq := b.scores(C.ggml_mul_mat(ctx, kk, f32(ctx, tq))) // ne (L, 1, H, B)
		pr := b.softmax(ctx, kq, mask.t, scale, sk)
		return C.ggml_mul_mat(ctx, valuesT(ctx, vv, p.v.kv8()), pr) // ne (Dv, 1, H, B)
	})
}

// gqaRows is MEMDOORLLM_GGML_GQA_ROWS=1 (kvPool.Attend).
var gqaRows = envvar.Getenv("MEMDOORLLM_GGML_GQA_ROWS") == "1"

// poolMaskAt is the [B, n] mask: row j 0 for its first lens[j] keys
// (their last w when w is not 0), -inf elsewhere.
func poolMaskAt(lens []int, n, w int) []float32 {
	v := make([]float32, 0, len(lens)*n)
	for _, l := range lens {
		v = append(v, maskAt(l-1, n, w)...)
	}
	return v
}

// Row is conversation j's keys and values at n tokens [1, Hk, n, D], as
// caches of their own: a later append to them must not write into the
// pool, where another row may be.
func (p *kvPool) Row(j, n int) (engine.Tensor, engine.Tensor) {
	b := p.b
	row := func(t *tensor, D int) engine.Tensor {
		shape := []int{1, p.hk, n, D}
		return b.kv8Op(t, shape, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			// The row is viewed on the buffer's own layout: a view takes its
			// innermost stride to be the element size, which a value cache
			// kept transposed (tokens innermost) only has before it is
			// permuted back.
			base := t.grp.base
			off := C.size_t(j) * C.size_t(base.nb[3])
			if t.grp.vt {
				v := C.ggml_view_4d(ctx, base, C.int64_t(n), C.int64_t(D), C.int64_t(p.hk), 1, base.nb[1], base.nb[2], base.nb[3], off)
				return C.ggml_cont(ctx, C.ggml_permute(ctx, v, 1, 0, 2, 3))
			}
			v := C.ggml_view_4d(ctx, base, C.int64_t(D), C.int64_t(n), C.int64_t(p.hk), 1, base.nb[1], base.nb[2], base.nb[3], off)
			if t.kv8() {
				return contQ8(ctx, v)
			}
			return C.ggml_cont(ctx, v)
		})
	}
	if n == 0 {
		return nil, nil
	}
	if p.v == nil {
		return row(p.k, p.d), nil
	}
	return row(p.k, p.d), row(p.v, p.dv)
}

// Grow gives every row room tokens (engine.PoolGrower): new buffers, the
// rows copied over in one flush, the old buffers freed.
func (p *kvPool) Grow(room int) {
	b := p.b
	room = p.b.poolRoom(room)
	if room <= p.room {
		return
	}
	if len(b.devs) > 1 {
		b.mu.Lock()
		b.toDeviceOf(p.k)
		b.mu.Unlock()
	}
	oldK, oldV, oldRoom := p.k, p.v, p.room
	kShape := []int{p.rows, p.hk, room, p.d}
	nk := b.poolBuffer(kShape, false, b.cacheType(kShape, false))
	var nv *tensor
	if oldV != nil {
		nv = b.poolBuffer([]int{p.rows, p.hk, room, p.dv}, oldV.grp.vt, C.GGML_TYPE_F16)
	}
	// A row at a time: the row's copy out of the old buffers is freed as
	// soon as it is written, not left to the collector (20 rows of 16
	// layers of the 27B would be 5 GB of copies waiting for it).
	for j := 0; j < p.rows; j++ {
		k, v := p.Row(j, oldRoom)
		b.mu.Lock()
		if b.rec == nil {
			b.newRec()
		}
		b.writeCacheRow(nk.grp, as(k), j)
		if nv != nil {
			b.writeCacheRow(nv.grp, as(v), j)
		}
		b.mu.Unlock()
		b.flush()
		as(k).free()
		if nv != nil {
			as(v).free()
		}
	}
	p.k, p.v, p.room = nk, nv, room
	oldK.pin = false
	oldK.free()
	if oldV != nil {
		oldV.pin = false
		oldV.free()
	}
}

// SetRow copies k, v [1, Hk, L, D] into row j from its first token, now
// (engine.PoolRowWriter): a conversation joining the pool at its row. The
// tokens past L keep what they held; nothing reads them.
func (p *kvPool) SetRow(j int, k, v engine.Tensor) {
	if k == nil {
		return
	}
	b := p.b
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	b.writeCacheRow(p.k.grp, as(k), j)
	if p.v != nil {
		b.writeCacheRow(p.v.grp, as(v), j)
	}
	if b.rowsHeld == 0 {
		b.flushLocked()
	}
}

// WriteRow copies src [1, ...] into row j of dst [B, ...], now
// (engine.RowWriter): a recurrent state joining a batch's stack at its row.
func (b *Backend) WriteRow(dst engine.Tensor, j int, src engine.Tensor) {
	d, s := as(dst), as(src)
	b.own(d)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	m := ne(s.shape)
	g := len(d.shape) - 1
	row := C.ggml_view_4d(b.rec, d.t, m[0], m[1], m[2], m[3], d.t.nb[1], d.t.nb[2], d.t.nb[3], C.size_t(j)*C.size_t(d.t.nb[g]))
	C.ggml_backend_view_init(row)
	b.extra = append(b.extra, sited(C.ggml_cpy(b.rec, s.t, row)))
	b.extraDeps = append(b.extraDeps, s, d)
	if b.rowsHeld == 0 {
		b.flushLocked()
	}
}

// WriteRowsTogether runs f with the row writes it makes (WriteRow, a
// pool's SetRow, RelPoolSetRow) left to one flush after it, in the order f
// made them, the copies to host memory it asks for made after that flush,
// and the tensors it frees freed after them
// (engine.RowBatcher): a conversation joining a batch wrote ~110 rows, a
// flush each.
func (b *Backend) WriteRowsTogether(f func()) {
	b.mu.Lock()
	b.rowsHeld++
	b.mu.Unlock()
	defer func() {
		var freed []*tensor
		var toHost []hostAfterRows
		func() {
			// The flush panics when the device has no room for it: the lock
			// goes back all the same, or the reset that follows waits for it
			// for ever.
			b.mu.Lock()
			defer b.mu.Unlock()
			b.rowsHeld--
			if b.rowsHeld == 0 {
				freed, b.rowsFreed = b.rowsFreed, nil
				toHost, b.rowsToHost = b.rowsToHost, nil
				b.flushLocked()
			}
		}()
		for _, c := range toHost {
			b.fillHost(c.h, c.x)
		}
		for _, t := range freed {
			t.free()
		}
	}()
	f()
}

// freeAfterRows keeps ts to be freed after the flush of the
// WriteRowsTogether open, if one is (Free): the writes it holds may read
// them, and a flush of its own for each Free was two blocking computes a
// layer of a conversation joining Inkling 2's fixed rows (finding 192).
func (b *Backend) freeAfterRows(ts []engine.Tensor) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rowsHeld == 0 {
		return false
	}
	for _, t := range ts {
		if t != nil {
			b.rowsFreed = append(b.rowsFreed, as(t))
		}
	}
	return true
}
