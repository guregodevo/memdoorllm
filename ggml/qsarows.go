//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"sync"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// pickedSrc is what a mask PickedMask made was made from: L queries' picks
// [L, k] of blocks of r, the blocks' scores [L, nb] (-Inf: not done), and
// each query's own unfinished block's cells [L, r] (-1 past the query), over
// T keys.
type pickedSrc struct {
	picks, scores, own *tensor
	r, T               int
}

// pickRows is MEMDOORLLM_GGML_PICK_ROWS: a prompt's chunk whose mask came
// from picks (MEMDOORLLM_GGML_PROMPT_PICKS) reads each group of queries'
// picked keys only (sdpaPicked); =0 reads every key under the mask.
var pickRows = envvar.Getenv("MEMDOORLLM_GGML_PICK_ROWS") != "0"

// pickGroup is the queries that share one list of keys in sdpaPicked:
// ggml-cuda's flash kernel takes 8 queries in a tile, and the tile reads the
// union of its queries' keys (llama.cpp's sel_group for a prompt).
const pickGroup = 8

// qsaRowsBody lists, for each group of GROUP queries (a block each), the
// cells of the blocks any of them picked live, in block order, R cells a
// block, then each query's own extra cells, then padding (-1): MODE 0
// writes the list [n_res, G] (I32), MODE 1 each query's mask over its
// group's list [n_res, GROUP, 1, G] (F16, 0 and -Inf). llama.cpp's
// top_k_rows_grouped_kernel (ggml-cuda/top-k-mask.cu), its rows of each
// pick a byte of a shared word. p: n_kv, L, n_res, nb, n_top.
const qsaRowsBody = `
extern "C" __global__ void mdj_qsa_rows(const mdj_args a) {
	const int gi = blockIdx.x;
	const int n_kv = a.p[0], L = a.p[1], n_res = a.p[2], nb = a.p[3], n_top = a.p[4];
	const int * top = (const int *) a.src[0];
	const float * sc = (const float *) a.src[1];
	const int * own = (const int *) a.src[2];
	const mdj_i64 st1 = a.nb[0][1] / 4, ss1 = a.nb[1][1] / 4, so1 = a.nb[2][1] / 4;
	extern __shared__ unsigned int words[];
	__shared__ int warp_count[32];
	MDJ_WAIT();
	const int nw = (nb + 3) / 4;
	for (int i = threadIdx.x; i < nw; i += blockDim.x) words[i] = 0;
	__syncthreads();
	for (int k = threadIdx.x; k < GROUP * n_top; k += blockDim.x) {
		const int j = k / n_top, i1 = gi * GROUP + j;
		if (i1 >= L) break;
		const int p = top[(k % n_top) + i1 * st1];
		if (p < 0 || p >= nb) continue;
		if (!(sc[p + i1 * ss1] > -__int_as_float(0x7f800000))) continue;
		atomicOr(&words[p >> 2], (1u << j) << (8 * (p & 3)));
	}
	__syncthreads();
#if MODE == 0
	int * dl = (int *) a.dst + gi * (a.nb[MDJ_DST][1] / 4);
#define EMIT(e, c, rows) dl[(e)] = ((c) >= 0 && (c) < n_kv) ? (c) : -1
#else
	unsigned short * dm = (unsigned short *) a.dst + gi * (a.nb[MDJ_DST][3] / 2);
	const mdj_i64 dm1 = a.nb[MDJ_DST][1] / 2;
#define EMIT(e, c, rows) { const bool ok = (c) >= 0 && (c) < n_kv; for (int jj = 0; jj < GROUP; ++jj) dm[jj * dm1 + (e)] = ok && (((rows) >> jj) & 1) ? 0 : 0xFC00; }
#endif
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;
	int n_listed = 0;
	for (int p0 = 0; p0 < nb; p0 += blockDim.x) {
		const int p = p0 + threadIdx.x;
		const unsigned rows = p < nb ? (words[p >> 2] >> (8 * (p & 3))) & 0xffu : 0u;
		const unsigned ballot = __ballot_sync(0xffffffffu, rows != 0);
		if (lane == 0) warp_count[warp] = __popc(ballot);
		__syncthreads();
		int before = 0, total = 0;
		for (int w = 0; w < n_warps; ++w) {
			before += w < warp ? warp_count[w] : 0;
			total += warp_count[w];
		}
		__syncthreads();
		if (rows != 0) {
			const int e0 = (n_listed + before + __popc(ballot & ((1u << lane) - 1u))) * R;
			for (int i = 0; i < R; ++i) EMIT(e0 + i, p * R + i, rows);
		}
		n_listed += total;
	}
	const int e_extra = n_listed * R;
	for (int k = threadIdx.x; k < GROUP * R; k += blockDim.x) {
		const int j = k / R, i1 = gi * GROUP + j;
		const int c = i1 < L ? own[(k % R) + i1 * so1] : -1;
		EMIT(e_extra + k, c, 1u << j);
	}
	for (int e = e_extra + GROUP * R + threadIdx.x; e < n_res; e += blockDim.x) EMIT(e, -1, 0u);
	MDJ_LAUNCH_NEXT();
}
`

var qsaRowsKernels sync.Map // [2]int{r, mode} -> *JITKernel

func (b *Backend) qsaRowsKernel(r, mode int) *JITKernel {
	key := [2]int{r, mode}
	if k, ok := qsaRowsKernels.Load(key); ok {
		return k.(*JITKernel)
	}
	k, err := b.JIT(JITSource{Name: "mdj_qsa_rows", Body: qsaRowsBody, Defines: map[string]int{"GROUP": pickGroup, "R": r, "MODE": mode}})
	if err != nil {
		return nil
	}
	qsaRowsKernels.Store(key, k)
	return k
}

// sdpaPicked is SDPAMasked over each group of pickGroup queries' own list
// of keys, made from the picks by one kernel (qsaRowsBody), as llama.cpp
// reads Qwen4's prompts (ggml_flash_attn_ext_rows): the dense kernel read
// every key of the context under the mask, 1.5 s of a 32k prompt's
// kernels against llama.cpp's 0.63 s on an RTX 3090 (2026-12-23). nil
// when it does not apply. The lists made from the dense mask in the graph
// were slower (finding of 6fe5b0e: 12.9 -> 15.0 s).
func (b *Backend) sdpaPicked(q, k, v engine.Tensor, scale float32, ps *pickedSrc) engine.Tensor {
	tq, tk, tv := as(q), as(k), as(v)
	H, Lq, D, Dv, T := tq.shape[1], tq.shape[2], tq.shape[3], tv.shape[3], tk.shape[2]
	L, nb, nTop, r := ps.scores.shape[0], ps.scores.shape[1], ps.picks.shape[1], ps.r
	if !pickRows || L != Lq || T != ps.T || b.softcap != 0 || (nb+3)/4*4 > 48<<10 {
		return nil
	}
	kl, km := b.qsaRowsKernel(r, 0), b.qsaRowsKernel(r, 1)
	if kl == nil || km == nil {
		return nil
	}
	const g = pickGroup
	G := (Lq + g - 1) / g
	Lp := G * g
	nRes := (min(nb, g*nTop)*r + g*r + 255) / 256 * 256 // the kernel's key tile (FATTN_KQ_STRIDE)
	launch := JITLaunch{Grid: [3]int{G, 1, 1}, Block: [2]int{256, 1}, Shared: (nb + 3) / 4 * 4,
		Params: [6]int32{int32(T), int32(L), int32(nRes), int32(nb), int32(nTop)}}
	i64 := func(v int) C.int64_t { return C.int64_t(v) }
	return b.op(engine.F32, []int{1, H, Lq, Dv}, []*tensor{tq, tk, tv, ps.picks, ps.scores, ps.own}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		srcs := []*C.struct_ggml_tensor{contig(ctx, ps.picks.t), contig(ctx, ps.scores.t), contig(ctx, ps.own.t)}
		rows := jitNode(ctx, kl, launch, C.GGML_TYPE_I32, [4]int64{int64(nRes), int64(G), 1, 1}, srcs)
		m := jitNode(ctx, km, launch, C.GGML_TYPE_F16, [4]int64{int64(nRes), g, 1, int64(G)}, srcs)
		// Queries: ne (D, Lq, H) -> (D, g, H, G), padded to whole groups.
		qq := contig(ctx, f32(ctx, tq))
		if Lp > Lq {
			qq = C.ggml_pad(ctx, qq, 0, C.int(Lp-Lq), 0, 0)
		}
		qq = C.ggml_permute(ctx, C.ggml_reshape_4d(ctx, qq, i64(D), i64(g), i64(G), i64(H)), 0, 1, 3, 2)
		kk, vv := tk.t, tv.t
		if kk.nb[0] != C.size_t(C.ggml_type_size(kk._type)) || (kk._type != C.GGML_TYPE_F16 && !bool(C.ggml_is_contiguous(kk))) {
			kk = C.ggml_cont(ctx, kk)
		}
		if kk._type != C.GGML_TYPE_F16 {
			kk = C.ggml_cast(ctx, kk, C.GGML_TYPE_F16)
		}
		if vv.nb[0] != C.size_t(C.ggml_type_size(vv._type)) || (vv._type != C.GGML_TYPE_F16 && !bool(C.ggml_is_contiguous(vv))) {
			vv = C.ggml_cont(ctx, vv) // a value cache kept transposed, copied back
		}
		if vv._type != C.GGML_TYPE_F16 {
			vv = C.ggml_cast(ctx, vv, C.GGML_TYPE_F16)
		}
		out := C.ggml_flash_attn_ext_rows(ctx, qq, kk, vv, m, rows, C.float(scale), 0, 0) // ne (Dv, H, g, G)
		C.ggml_prec_set_acc(out, C.GGML_PREC_F32)
		out = C.ggml_permute(ctx, C.ggml_reshape_3d(ctx, out, i64(Dv), i64(H), i64(Lp)), 0, 2, 1, 3) // ne (Dv, Lp, H)
		return C.ggml_cont(ctx, C.ggml_view_3d(ctx, out, i64(Dv), i64(Lq), i64(H), out.nb[1], out.nb[2], 0))
	})
}
