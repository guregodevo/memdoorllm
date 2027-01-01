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
	"strings"

	"github.com/guregodevo/memdoorllm/engine"
)

// MEMDOORLLM_KV=q8_0 keeps the key and value caches in ggml's Q8_0: 32 values
// a block, one f16 scale and 32 int8, 34 bytes where f16 takes 64. A
// decode step reads every cached token of every layer, so a cache of
// about half the bytes is about half that read, and a device holds about
// twice the conversations. It is what llama.cpp's -ctk q8_0 -ctv q8_0 do.
// Off by default (f16): it is not yet measured on a model's replies.
//
// A cache is Q8_0 where its read accepts it and its blocks lie along the
// head dimension:
//   - keys: every cache, pool and read (flash attention, the k·q matmul,
//     RelAttend's), when the head dimension is a multiple of 32;
//   - values: only under flash attention, which reads them as they are.
//     Without it the value cache is kept transposed, tokens innermost
//     (AppendValues, AppendValuesT): a Q8_0 block there would span 32
//     tokens, and a step writes one token. Those caches stay f16, as do
//     the value pools, which a batched step reads with v·scores.
//
// The logical dtype of a Q8_0 cache stays engine.F16: the models cast to
// f16 for the cache and compare with it. What reads its memory raw
// (Bytes) gets f16; a copy of it goes through f32 (contQ8, writeQ8),
// the one conversion of a quantized tensor every ggml device has.

const kvEnv = "MEMDOORLLM_KV"

// kvSetting is whether MEMDOORLLM_KV asks for Q8_0 caches. Any value other
// than f16, q8_0 or none is a mistake the backend does not start with.
func kvSetting() bool {
	switch v := envvar.Getenv(kvEnv); strings.ToLower(v) {
	case "", "f16":
		return false
	case "q8_0":
		return true
	default:
		panic(fmt.Sprintf("ggml: %s=%q: the cache types are f16 (the default) and q8_0", kvEnv, v))
	}
}

// cacheType is the ggml type of a cache buffer of shape [B, H, T, D]: Q8_0
// under MEMDOORLLM_KV=q8_0 for a cache kept tokens outermost whose D is whole
// blocks, else f16.
func (b *Backend) cacheType(shape []int, vt bool) C.enum_ggml_type {
	if b.kvQ8 && !vt && shape[len(shape)-1]%int(C.ggml_blck_size(C.GGML_TYPE_Q8_0)) == 0 {
		return C.GGML_TYPE_Q8_0
	}
	return C.GGML_TYPE_F16
}

// kv8 is whether x is a Q8_0 cache or a copy of one (Slice, Reshape,
// TrimFront, a pool's Row), whose dtype says f16. A weight repacked to
// Q8_0 (q8_0) is not one.
func (x *tensor) kv8() bool {
	return x.q8 || (x.grp != nil && x.grp.base != nil && x.grp.base._type == C.GGML_TYPE_Q8_0)
}

// kv8Op is op for what fn makes of the cache x (a slice, a reshape, a
// row), of x's dtype, marked a copy of a Q8_0 cache when it is one.
func (b *Backend) kv8Op(x *tensor, shape []int, fn func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor) *tensor {
	out := b.op(x.dt, shape, []*tensor{x}, fn)
	out.q8 = out.t._type == C.GGML_TYPE_Q8_0
	return out
}

// contQ8 is ggml_cont of a view of a Q8_0 cache, through f32 and
// quantized again, which gives the same blocks back: CUDA copies Q8_0 to
// Q8_0 only where both are contiguous. The view's blocks lie along ne0,
// as a cache's do; a cache to be transposed is dequantized first
// (Transpose, valuesT).
func contQ8(ctx *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	return C.ggml_cast(ctx, C.ggml_cast(ctx, t, C.GGML_TYPE_F32), C.GGML_TYPE_Q8_0)
}

// writeQ8 records the write of x [B, H, L, D] into the Q8_0 cache buffer
// base, or into its row j when j >= 0, at tokens off..off+L-1, to run
// first in the next flush. It is set_rows from f32 at those positions: a
// copy into a Q8_0 view must be to contiguous memory on the CPU, and
// set_rows is how llama.cpp writes a quantized cache on every device.
// Called with b.mu held.
func (b *Backend) writeQ8(base *C.struct_ggml_tensor, j int, x *tensor, off int) {
	b.mu.Unlock()
	idx := b.positionsFor(off, x.shape[len(x.shape)-2])
	b.mu.Lock()
	if b.rec == nil {
		b.newRec()
	}
	dst := base
	if j >= 0 {
		dst = C.ggml_view_4d(b.rec, base, base.ne[0], base.ne[1], base.ne[2], 1, base.nb[1], base.nb[2], base.nb[3], C.size_t(j)*C.size_t(base.nb[3]))
		C.ggml_backend_view_init(dst)
	}
	b.extra = append(b.extra, sited(C.ggml_set_rows(b.rec, dst, contig(b.rec, q8Source(b.rec, x)), idx.t)))
	b.extraDeps = append(b.extraDeps, x, idx)
}

// q8Source is x in f32 as a write into a Q8_0 cache reads it: the values
// an f16 cache would hold, so that a token's blocks are the same whichever
// path writes it. A step alone hands its keys over cast to f16
// (qwen.KVCache.Update); a batched step's pool append and a recorded
// step's write have them in f32, and quantized from those the blocks
// differed (a logit 0.5 apart on Qwen3.5-0.8B at the first batched step).
// A Q8_0 cache's own values are read as they are: quantized again they
// give the same blocks.
func q8Source(ctx *C.struct_ggml_context, x *tensor) *C.struct_ggml_tensor {
	if x.kv8() || x.dt == engine.F16 {
		return f32(ctx, x)
	}
	return C.ggml_cast(ctx, C.ggml_cast(ctx, x.t, C.GGML_TYPE_F16), C.GGML_TYPE_F32)
}

// cacheSource is x as a copy into an f16 cache buffer reads it: cast to
// f16 when it is another dtype, as before; a Q8_0 cache (moving into an
// f16 pool) in f32, which ggml dequantizes to on every device.
func cacheSource(ctx *C.struct_ggml_context, x *tensor) *C.struct_ggml_tensor {
	if !x.kv8() {
		if x.dt != engine.F16 {
			return C.ggml_cast(ctx, x.t, C.GGML_TYPE_F16)
		}
		return x.t
	}
	return f32(ctx, x)
}

// valuesT is the values vv ne (Dv, L, Hk, B) transposed for v·scores:
// read in place when the cache is kept transposed, else copied, from f32
// for a Q8_0 cache (q8).
func valuesT(ctx *C.struct_ggml_context, vv *C.struct_ggml_tensor, q8 bool) *C.struct_ggml_tensor {
	if q8 {
		vv = C.ggml_cast(ctx, vv, C.GGML_TYPE_F32)
	}
	vT := C.ggml_transpose(ctx, vv)
	if !C.ggml_is_transposed(vv) {
		vT = C.ggml_cont(ctx, vT)
	}
	return vT
}

func typeName(t C.enum_ggml_type) string { return C.GoString(C.ggml_type_name(t)) }

// cacheLayout is the type of the buffer a cache view lives in and the
// bytes a token takes there, for tests and the allocation log; "" for a
// tensor that is not a cache view.
func (x *tensor) cacheLayout() (typ string, perToken int) {
	if x.grp == nil || x.grp.base == nil {
		return "", 0
	}
	return typeName(x.grp.base._type), int(C.ggml_nbytes(x.grp.base)) / x.grp.cap
}
