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
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// isWeight reports whether t holds values that stay: pinned and computed,
// in a buffer nothing writes again. A cache is appended to in place, and a
// recorded step writes its inputs and the states it carries before and
// during each run; a state that is replaced, not written, counts.
func isWeight(t *tensor) bool {
	return t != nil && t.pin && !t.input && !t.replay && (t.grp == nil || t.grp.base == nil) && t.t != nil && t.t.data != nil &&
		bool(C.ggml_is_contiguous(t.t))
}

// weightFloats reads a float weight from the device without a flush (a
// flush ends a step being recorded). Nil for a dtype it does not read.
func weightFloats(w *tensor) []float32 {
	n := numel(w.shape)
	out := make([]float32, n)
	switch w.dt {
	case engine.F32:
		settle()
		C.ggml_backend_tensor_get(w.t, unsafe.Pointer(&out[0]), 0, C.size_t(n*4))
	case engine.BF16:
		raw := make([]uint16, n)
		settle()
		C.ggml_backend_tensor_get(w.t, unsafe.Pointer(&raw[0]), 0, C.size_t(n*2))
		for i, h := range raw {
			out[i] = math.Float32frombits(uint32(h) << 16)
		}
	case engine.F16:
		raw := make([]uint16, n)
		settle()
		C.ggml_backend_tensor_get(w.t, unsafe.Pointer(&raw[0]), 0, C.size_t(n*2))
		C.ggml_fp16_to_fp32_row((*C.ggml_fp16_t)(unsafe.Pointer(&raw[0])), (*C.float)(unsafe.Pointer(&out[0])), C.int64_t(n))
	default:
		return nil
	}
	return out
}

// madeOf is what build makes of weight w under key, made once and kept
// with the weight. Nil when w is not a weight or build gives nothing.
func (b *Backend) madeOf(w *tensor, key string, build func(vals []float32) ([]float32, []int)) *tensor {
	if !isWeight(w) {
		return nil
	}
	b.mu.Lock()
	t := w.made[key]
	b.mu.Unlock()
	if t != nil {
		return t
	}
	vals := weightFloats(w)
	if vals == nil {
		return nil
	}
	out, shape := build(vals)
	if out == nil {
		return nil
	}
	t = b.kept(b.newFrom(engine.F32, shape, unsafe.Pointer(&out[0]), len(out)*4))
	b.mu.Lock()
	if w.made == nil {
		w.made = map[string]*tensor{}
	}
	w.made[key] = t
	b.mu.Unlock()
	return t
}

// weightsOnce (MEMDOORLLM_GGML_WEIGHTS_ONCE=0 turns it off): what a forward
// made of a weight each time is made once or read in place. A prompt's
// graph of Qwen4-35B-A3B (40 layers) ran 332 kernels of ~2,900 on its
// weights alone: each layer's router weight cast to f32 twice, copied to
// its transpose and back for the matmul, and four small weights of the
// hyper-connections copied in a new shape and cast (finding 423).
var weightsOnce = envvar.Getenv("MEMDOORLLM_GGML_WEIGHTS_ONCE") != "0"

// castWeightMax is the most values of a weight whose f32 copy castWeight
// keeps: 4 MB (a router of 256 experts by 2,048 is 524,288).
const castWeightMax = 1 << 20

// reshapedWeight is float weight w read in shape: a tensor over w's own
// memory, made once and kept with it, where Reshape copied a leaf every
// forward. Nil where it does not apply.
func (b *Backend) reshapedWeight(w *tensor, shape []int) *tensor {
	if !weightsOnce || len(shape) > 4 || numel(shape) != numel(w.shape) || !isWeight(w) || w.t.op != C.GGML_OP_NONE ||
		w.t.view_src != nil || w.t.buffer == nil || w.dropped || (w.dt != engine.F32 && w.dt != engine.F16 && w.dt != engine.BF16) {
		return nil
	}
	key := fmt.Sprint("reshape", shape)
	b.mu.Lock()
	t := w.made[key]
	b.mu.Unlock()
	if t != nil {
		return t
	}
	ctx := newCtx(ctxMem)
	m := ne(shape)
	a := C.ggml_new_tensor_4d(ctx, w.t._type, C.int64_t(m[0]), C.int64_t(m[1]), C.int64_t(m[2]), C.int64_t(m[3]))
	if C.ggml_nbytes(a) != C.ggml_nbytes(w.t) || C.ggml_backend_tensor_alloc(w.t.buffer, a, w.t.data) != C.GGML_STATUS_SUCCESS {
		C.ggml_free(ctx)
		return nil
	}
	t = &tensor{t: a, ctx: ctx, shape: append([]int(nil), shape...), dt: w.dt, pin: true, aliasOf: w, loaded: w.loaded || w.ofLoaded}
	b.mu.Lock()
	if w.made == nil {
		w.made = map[string]*tensor{}
	}
	w.made[key] = t
	b.mu.Unlock()
	b.track(t)
	return t
}

// castWeight is weight w cast to dt: its f32 copy, made once and kept with
// it (f32Weight's, or madeOf's), where Cast copied it every forward. Nil
// where it does not apply.
func (b *Backend) castWeight(w *tensor, dt engine.DType) *tensor {
	if !weightsOnce || dt != engine.F32 || (w.dt != engine.BF16 && w.dt != engine.F16) || !isWeight(w) {
		return nil
	}
	if w.f32w != nil {
		return w.f32w
	}
	if numel(w.shape) > castWeightMax {
		return nil
	}
	shape := append([]int(nil), w.shape...)
	return b.madeOf(w, "f32", func(v []float32) ([]float32, []int) { return v, shape })
}

// transposedWeight is a matrix weight [K, N] as [N, K] in float32, the
// first operand ggml_mul_mat takes: MatMul made that copy on every call.
func (b *Backend) transposedWeight(w *tensor) *tensor {
	if len(w.shape) != 2 {
		return nil
	}
	K, N := w.shape[0], w.shape[1]
	return b.madeOf(w, "T", func(v []float32) ([]float32, []int) {
		out := make([]float32, len(v))
		for k := 0; k < K; k++ {
			for n := 0; n < N; n++ {
				out[n*K+k] = v[k*N+n]
			}
		}
		return out, []int{N, K}
	})
}

// kept pins a leaf for the backend's life. A leaf made while a step is
// recorded is the step's, unpinned when the step is closed: this one is
// taken out of the step's.
func (b *Backend) kept(t *tensor) *tensor {
	t.pin, t.loaded = true, true // the same for the backend's life
	b.mu.Lock()
	if rs := b.rec0; rs != nil {
		for i, l := range rs.leaves {
			if l == t {
				rs.leaves = append(rs.leaves[:i], rs.leaves[i+1:]...)
				break
			}
		}
	}
	b.mu.Unlock()
	return t
}
