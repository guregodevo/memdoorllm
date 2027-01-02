//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/guregodevo/memdoorllm/engine"
)

// The operations of engine.LoopOps (Inkling 2), on the nodes llama.cpp's
// own graph of the model uses: argsort for the router's top k, batched
// get_rows for a gather along an axis, mul_mat_id over NVFP4 experts.

func (b *Backend) Sqrt(x engine.Tensor) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_sqrt(c, t)
	})
}

func (b *Backend) Div(x, y engine.Tensor) engine.Tensor {
	return b.binary(x, y, func(ctx *C.struct_ggml_context, p, q *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_div(ctx, p, q)
	}, false)
}

// Minimum is x - relu(x - y): this ggml has no elementwise minimum.
func (b *Backend) Minimum(x, y engine.Tensor) engine.Tensor {
	return b.binary(x, y, func(ctx *C.struct_ggml_context, p, q *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_sub(ctx, p, C.ggml_relu(ctx, C.ggml_sub(ctx, p, q)))
	}, false)
}

// TopK is a descending argsort of each row cut at k, as llama.cpp picks a
// MoE layer's experts.
// topKWarp is MEMDOORLLM_GGML_TOPK_WARP=1: on a GPU, rows of at most 1,024
// values take TOP_K with op_params[1] 2, one warp a row
// (scripts/ggml-patches/topk-warp.py): the k largest, largest first, ties
// to the lowest index, as the argsort's first k. Without the patch, ggml's
// TOP_K: the same set, in an order it does not promise.
func topKWarp() bool { return envvar.Getenv("MEMDOORLLM_GGML_TOPK_WARP") == "1" }

func (b *Backend) TopK(x engine.Tensor, k int) engine.Tensor {
	tx := as(x)
	shape := append([]int(nil), tx.shape...)
	shape[len(shape)-1] = k
	warp := topKWarp() && !b.cpu && tx.shape[len(tx.shape)-1] <= 1024
	return b.op(engine.I32, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		if warp {
			n := C.ggml_top_k(ctx, contig(ctx, f32(ctx, tx)), C.int(k))
			n.op_params[1] = 2
			m := ne(shape)
			return C.ggml_reshape_4d(ctx, n, m[0], m[1], m[2], m[3])
		}
		top := C.ggml_argsort_top_k(ctx, contig(ctx, f32(ctx, tx)), C.int(k))
		if C.ggml_is_contiguous(top) { // one row: its first k lie together
			m := ne(shape)
			return C.ggml_reshape_4d(ctx, top, m[0], m[1], m[2], m[3])
		}
		return C.ggml_cont(ctx, top)
	})
}

// TakeAlong gathers along the last axis with ggml's batched get_rows: the
// axes the indices have are the batch, the axes they broadcast over (size
// 1 in indices) are the row that is taken whole.
func (b *Backend) TakeAlong(a, indices engine.Tensor, axis int) engine.Tensor {
	ta, ti := as(a), as(indices)
	nd := len(ta.shape)
	if axis < 0 {
		axis += nd
	}
	if axis != nd-1 || len(ti.shape) != nd {
		panic(fmt.Sprintf("ggml: TakeAlong of %v by %v along axis %d: only the last axis, at the same rank", ta.shape, ti.shape, axis))
	}
	var batch, wide []int
	T, W := 1, 1
	for d := 0; d < nd-1; d++ {
		switch {
		case ti.shape[d] == ta.shape[d]:
			batch = append(batch, d)
			T *= ta.shape[d]
		case ti.shape[d] == 1:
			wide = append(wide, d)
			W *= ta.shape[d]
		default:
			panic(fmt.Sprintf("ggml: TakeAlong of %v by %v: the indices are wider than the values", ta.shape, ti.shape))
		}
	}
	N, K := ta.shape[nd-1], ti.shape[nd-1]
	order := append(append(append([]int(nil), batch...), nd-1), wide...)
	src := a
	if len(wide) > 0 {
		src = b.Transpose(a, order...)
	}
	ts := as(src)
	moved := make([]int, nd) // the result's shape in the order of src
	for i, d := range order {
		moved[i] = ta.shape[d]
	}
	moved[len(batch)] = K
	got := b.op(engine.F32, moved, []*tensor{ts, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		rows := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, ts)), C.int64_t(W), C.int64_t(N), C.int64_t(T))
		ids := C.ggml_reshape_2d(ctx, contig(ctx, ti.t), C.int64_t(K), C.int64_t(T))
		m := ne(moved)
		return C.ggml_reshape_4d(ctx, C.ggml_get_rows(ctx, rows, ids), m[0], m[1], m[2], m[3])
	})
	if len(wide) == 0 {
		return got
	}
	inv := make([]int, nd)
	for i, d := range order {
		inv[d] = i
	}
	return b.Transpose(got, inv...)
}

// e2m1 is a 4-bit float: sign, two bits of exponent, one of mantissa.
var e2m1 = [16]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}

// e4m3 is an 8-bit float: sign, four bits of exponent, three of mantissa.
func e4m3(x byte) float32 {
	exp, man := int(x>>3)&0xF, float64(x&7)
	var v float64
	if exp == 0 {
		v = math.Ldexp(man, -9)
	} else {
		v = math.Ldexp(1+man/8, exp-7)
	}
	if x&0x80 != 0 {
		v = -v
	}
	return float32(v)
}

// modeStack is a stack of experts in a floating-point format, ready for
// mul_mat_id: ne (in, out, E). nvfp4 rows of whole 64-value blocks become
// ggml's NVFP4, the same numbers in another byte order (4 scale bytes then
// 32 bytes of nibbles a block; value j of a group of 16 in the low nibble of
// byte j for j < 8, the high nibble of byte j-8 after). mxfp8 becomes Q8_0
// with MEMDOORLLM_GGML_MXFP8=q8_0 (mxfp8AsQ8). Anything else is decoded to f16.
// Built once per stack and pinned; the words and the scales go.
func (b *Backend) modeStack(tw, ts *tensor, groupSize, bits int, mode string) *tensor {
	if tw.q4 != nil {
		return tw.q4
	}
	words, scales := b.Bytes(tw), b.Bytes(ts)
	P := tw.shape[len(tw.shape)-1]
	in := P * 32 / bits
	rows := numel(tw.shape) / P
	G := in / groupSize
	shape := append([]int(nil), tw.shape...)
	shape[len(shape)-1] = in
	// from is the stack's row that is written as row r: itself, or with
	// PairRows each expert's even rows first, then its odd ones.
	out := tw.shape[1]
	from := func(r int) int {
		if !tw.pairRows {
			return r
		}
		e, o := r/out, r%out
		if o < out/2 {
			return e*out + 2*o
		}
		return e*out + 2*(o-out/2) + 1
	}
	var typ C.enum_ggml_type
	var raw []byte
	var row func(r int)
	if mode == "nvfp4" && in%64 == 0 && envvar.Getenv("MEMDOORLLM_GGML_DENSE_EXPERTS") != "1" {
		typ = C.GGML_TYPE_NVFP4
		raw = make([]byte, rows*(in/64)*36)
		row = func(r int) {
			wr, sr := words[from(r)*P*4:], scales[from(r)*G:]
			for blk := 0; blk < in/64; blk++ {
				o := (r*(in/64) + blk) * 36
				copy(raw[o:o+4], sr[blk*4:blk*4+4])
				for s := 0; s < 4; s++ {
					m := wr[(blk*4+s)*8:]
					for j := 0; j < 8; j++ {
						lo := m[j/2] >> (4 * uint(j%2)) & 0xF
						hi := m[4+j/2] >> (4 * uint(j%2)) & 0xF
						raw[o+4+s*8+j] = lo | hi<<4
					}
				}
			}
		}
	} else if mode == "mxfp4" && groupSize == 32 && envvar.Getenv("MEMDOORLLM_GGML_DENSE_EXPERTS") != "1" {
		// ggml's MXFP4 is the same numbers: a block's E8M0 scale byte, then
		// 16 bytes, value j in the low nibble of byte j and value j+16 in
		// its high nibble (MLX packs value i in byte i/2, the low nibble
		// first). ggml's codes are twice e2m1's and its scale half.
		typ = C.GGML_TYPE_MXFP4
		const blk = 17
		raw = make([]byte, rows*G*blk)
		row = func(r int) {
			src := from(r)
			for g := 0; g < G; g++ {
				o := (r*G + g) * blk
				raw[o] = scales[src*G+g]
				m := words[src*P*4+g*16:]
				for j := 0; j < 16; j++ {
					lo := m[j/2] >> (4 * uint(j%2)) & 0xF
					hi := m[(j+16)/2] >> (4 * uint(j%2)) & 0xF
					raw[o+1+j] = lo | hi<<4
				}
			}
		}
	} else if mode == "mxfp8" && groupSize == 32 && mxfp8AsQ8() {
		// A group of 32 is a Q8_0 block: d = the group's largest value / 127,
		// each value rounded to a multiple of d.
		typ = C.GGML_TYPE_Q8_0
		const blk = 34 // sizeof(block_q8_0): f16 d, 32 int8
		raw = make([]byte, rows*G*blk)
		row = func(r int) {
			src := from(r)
			var vals [32]float32
			for g := 0; g < G; g++ {
				d := float32(math.Ldexp(1, int(scales[src*G+g])-127))
				amax := float32(0)
				for j := range vals {
					vals[j] = e4m3(words[src*P*4+g*32+j]) * d
					amax = max(amax, float32(math.Abs(float64(vals[j]))))
				}
				q := amax / 127
				o := (r*G + g) * blk
				binary.LittleEndian.PutUint16(raw[o:], f32tof16(q))
				for j, v := range vals {
					c := 0
					if q > 0 {
						c = int(math.Round(float64(v / q)))
					}
					raw[o+2+j] = byte(int8(max(-127, min(127, c))))
				}
			}
		}
	} else {
		typ = C.GGML_TYPE_F16
		raw = make([]byte, rows*in*2)
		var codes [256]float32 // a weight's code as a number
		for c := range codes {
			if bits == 4 {
				codes[c] = e2m1[c&0xF]
			} else {
				codes[c] = e4m3(byte(c))
			}
		}
		row = func(r int) {
			src := from(r)
			for g := 0; g < G; g++ {
				sb := scales[src*G+g]
				var d float32
				if mode == "nvfp4" {
					d = e4m3(sb & 0x7F)
				} else {
					d = float32(math.Ldexp(1, int(sb)-127))
				}
				for j := 0; j < groupSize; j++ {
					i := g*groupSize + j
					var c byte
					if bits == 4 {
						c = words[src*P*4+i/2] >> (4 * uint(i%2))
					} else {
						c = words[src*P*4+i]
					}
					h := f16bits(codes[c] * d)
					raw[(r*in+i)*2], raw[(r*in+i)*2+1] = byte(h), byte(h>>8)
				}
			}
		}
	}
	var wg sync.WaitGroup
	workers := runtime.NumCPU()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for r := w; r < rows; r += workers {
				row(r)
			}
		}(w)
	}
	wg.Wait()
	q := b.newWeight(typ, shape, raw, mode+" experts")
	tw.q4 = q
	q.loaded = q.loaded || tw.loaded || tw.ofLoaded // made of the weight, as it is
	b.dropPacked(tw, ts)
	return q
}

// mxfp8AsQ8 is MEMDOORLLM_GGML_MXFP8=q8_0: 8-bit float experts kept as Q8_0
// (8.5 bits a weight) instead of f16 (16). ggml has no 8-bit float type,
// and f16 is the narrowest that holds every mxfp8 value as it is: the 4
// such layers of Inkling 2 Mini take 7,776 MiB as f16 against 3,888 in
// the file (2026-11-28 log of an RTX 5090), 4,131 as Q8_0. Q8_0 rounds
// each value to 1/127 of its group's largest, so a conversation's logits
// change: off until measured on a GPU, as every change of the numbers.
func mxfp8AsQ8() bool { return envvar.Getenv("MEMDOORLLM_GGML_MXFP8") == "q8_0" }

// f16bits is v as IEEE half precision, rounded to nearest even; past the
// largest half it is that half, as a clipped weight.
func f16bits(v float32) uint16 {
	x := math.Float32bits(v)
	sign := uint16(x>>16) & 0x8000
	exp := int(x>>23&0xFF) - 127 + 15
	man := x & 0x7FFFFF
	switch {
	case exp >= 31:
		return sign | 0x7BFF
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		man |= 0x800000
		shift := uint(14 - exp)
		h := man >> shift
		if rem, half := man&(1<<shift-1), uint32(1)<<(shift-1); rem > half || rem == half && h&1 == 1 {
			h++
		}
		return sign | uint16(h)
	}
	h := uint32(exp)<<10 | man>>13
	if rem := man & 0x1FFF; rem > 0x1000 || rem == 0x1000 && h&1 == 1 {
		h++
	}
	return sign | uint16(h)
}

// GatherModeMatmul is GatherQuantMatmul for experts with no zero points.
func (b *Backend) GatherModeMatmul(x, w, scales, rhsIndices engine.Tensor, groupSize, bits int, mode string) engine.Tensor {
	return b.gatherMode(x, w, scales, nil, rhsIndices, groupSize, bits, mode)
}

// GatherModeMatmulScaled is GatherModeMatmul with each expert's scale given
// to the matmul, which applies it in its epilogue: no pass of its own over
// the product, and none multiplying the product by 1. Nil for a format ggml
// does not scale (anything but NVFP4), and unless MEMDOORLLM_GGML_EXPERT_SCALE=1,
// which the server sets for Inkling 2 on CUDA (defaults.go).
func (b *Backend) GatherModeMatmulScaled(x, w, scales, expertScale, rhsIndices engine.Tensor, groupSize, bits int, mode string) engine.Tensor {
	if envvar.Getenv("MEMDOORLLM_GGML_EXPERT_SCALE") != "1" {
		return nil
	}
	if q := b.modeStack(as(w), as(scales), groupSize, bits, mode); !bool(C.ggml_needs_scale(q.t._type)) {
		return nil
	}
	return b.gatherMode(x, w, scales, as(expertScale), rhsIndices, groupSize, bits, mode)
}

var _ engine.ScaledExperts = (*Backend)(nil)

// gatherMode is the expert matmul; expertScale, float32 [E], or nil.
func (b *Backend) gatherMode(x, w, scales engine.Tensor, expertScale *tensor, rhsIndices engine.Tensor, groupSize, bits int, mode string) engine.Tensor {
	return b.gatherStack(x, b.modeStack(as(w), as(scales), groupSize, bits, mode), as(w), expertScale, rhsIndices)
}

// gatherStack is MUL_MAT_ID over a stack q [E, out, in] of a ggml type: each
// token's rows of x times the experts its ids name. held is what q was made
// of, kept while the node is pending (q itself for a weight loaded as it is).
// gluFuse is MEMDOORLLM_GGML_GLU_FUSE=1: an MoE layer's gate and up
// products and their gated product are built as llama.cpp builds them
// (GatherWeightGated). Opt-in until a GPU run: it changes the kernel the
// experts run on a card.
var gluFuse = envvar.Getenv("MEMDOORLLM_GGML_GLU_FUSE") == "1"

// SetGLUFuse turns gluFuse on or off, for tests, and returns what it was.
func SetGLUFuse(on bool) bool { old := gluFuse; gluFuse = on; return old }

// GatherWeightGated is engine.NativeGated: the gate's and the up's
// mul_mat_id read one input node and one ids node and feed ggml's
// gated-linear op directly, the three one after the other in the graph.
// ggml-cuda then runs them as one kernel (fusion.cu, MUL_MAT_ID,
// MUL_MAT_ID, GLU: mul_mat_vec_q_moe with has_fusion), as it does for
// llama.cpp: DeepSeek V4.1 Flash's experts were 121 kernels a step of 4
// rows against llama.cpp's 81, 6.93 ms against 6.42 (finding 494). Each
// product had a reshape of the input of its own and a reshape after it, so
// nothing matched. The CPU runs the three ops as before: the same values.
func (b *Backend) GatherWeightGated(x, gate, up, ids engine.Tensor, clamp float32) engine.Tensor {
	tx, ti, qg, qu := as(x), as(ids), as(gate), as(up)
	if !gluFuse || clamp < 0 || qg.t._type != qu.t._type || !slices.Equal(qg.shape, qu.shape) ||
		bool(C.ggml_needs_scale(qg.t._type)) {
		return nil
	}
	xs, rs := tx.shape, ti.shape
	in, A := xs[len(xs)-1], xs[len(xs)-3]
	K := rs[len(rs)-1]
	nTok := numel(rs) / K
	shape := append(append([]int(nil), rs...), 1, qg.shape[1])
	return b.op(engine.F32, shape, []*tensor{tx, ti, qg, qu}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xb := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(in), C.int64_t(A), C.int64_t(nTok))
		id2 := C.ggml_reshape_2d(ctx, contig(ctx, ti.t), C.int64_t(K), C.int64_t(nTok))
		g := C.ggml_mul_mat_id(ctx, qg.t, xb, id2) // ne (out, K, nTok)
		u := C.ggml_mul_mat_id(ctx, qu.t, xb, id2)
		var h *C.struct_ggml_tensor
		if clamp > 0 {
			h = C.ggml_swiglu_clamp(ctx, g, u, C.float(clamp))
		} else {
			h = C.ggml_swiglu_split(ctx, g, u)
		}
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, h, m[0], m[1], m[2], m[3])
	})
}

var _ engine.NativeGated = (*Backend)(nil)

func (b *Backend) gatherStack(x engine.Tensor, q, held, expertScale *tensor, rhsIndices engine.Tensor) engine.Tensor {
	tx, ti := as(x), as(rhsIndices)
	xs, rs := tx.shape, ti.shape
	in, A := xs[len(xs)-1], xs[len(xs)-3]
	K := rs[len(rs)-1]
	nTok := numel(rs) / K
	shape := append(append([]int(nil), rs...), 1, q.shape[1])
	srcs := []*tensor{tx, ti, q, held}
	var unit *tensor
	switch {
	case expertScale != nil:
		unit = expertScale
		srcs = append(srcs, unit)
	case bool(C.ggml_needs_scale(q.t._type)):
		unit = b.unitScale()
		srcs = append(srcs, unit)
	}
	return b.op(engine.F32, shape, srcs, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xb := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(in), C.int64_t(A), C.int64_t(nTok))
		ids := C.ggml_reshape_2d(ctx, contig(ctx, ti.t), C.int64_t(K), C.int64_t(nTok))
		var r *C.struct_ggml_tensor // ne (out, K, nTok)
		if unit != nil {
			sc := unit.t
			if expertScale != nil {
				sc = C.ggml_reshape_1d(ctx, contig(ctx, f32(ctx, expertScale)), C.int64_t(numel(expertScale.shape)))
			}
			r = C.ggml_mul_mat_id_ext(ctx, q.t, xb, ids, sc, nil)
		} else {
			r = C.ggml_mul_mat_id(ctx, q.t, xb, ids)
		}
		if b.fp4Q8 && (q.t._type == C.GGML_TYPE_MXFP4 || q.t._type == C.GGML_TYPE_NVFP4) {
			C.ggml_prec_set_src(r, C.GGML_PREC_Q8, 1) // fp4InputQ8
		}
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, r, m[0], m[1], m[2], m[3])
	})
}

var _ engine.LoopOps = (*Backend)(nil)

// ggmlHalf is ggml's own conversion, which f16bits is tested against.
func ggmlHalf(v float32) uint16 { return uint16(C.ggml_fp32_to_fp16(C.float(v))) }

// unitScale is a kept scale of 1, for the types ggml multiplies by a scale
// (NVFP4): the experts' own scales are applied after the matmul.
func (b *Backend) unitScale() *tensor {
	b.mu.Lock()
	u := b.unit
	b.mu.Unlock()
	if u == nil {
		u = b.kept(as(b.FromFloats([]float32{1}, 1)))
		b.mu.Lock()
		b.unit = u
		b.mu.Unlock()
	}
	return u
}
