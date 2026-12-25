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

// poolKey is MEMDOORLLM_GGML_POOL_KEY (on unless 0): a batched step's block
// keys (engine.BlockKeyer) in one kernel a layer, not the ~5 nodes of the
// gather, mean, norm, rotation and write and their 2 inputs: pooled keys at
// 4 streams of 1,100-token prompts of Qwen4-35B-A3B on an RTX 3090 added
// ~50 nodes a step, 0.14 ms of kernels and 1.4% of the rate where nothing
// reads the keys under the indexers' budget (2026-12-23).
var poolKey = envvar.Getenv("MEMDOORLLM_GGML_POOL_KEY") != "0"

// poolKeyBody: block j is row j of the pool (src0, ne (D, room, 1, rows),
// f16), its token src1[j] (I32); a thread a dimension. The ops it stands
// for: Mean over the block's R keys, RMSNorm by src2 (F32 [D]) and eps
// p[0], ggml_rope_ext NEOX over NROPE dimensions at the block's index with
// freq_base p[1] and freq_scale p[2], an f16 write over the block's last.
// With CELLS the pool is a store of cells (cellStore): block j begins at
// cell src3[j] (I32) of its one row.
const poolKeyBody = `
#include <cuda_fp16.h>
extern "C" __global__ void mdj_pool_key(const mdj_args a) {
	const int j = blockIdx.x, d = threadIdx.x;
	__shared__ float red[32];
	__shared__ float ys[DIM];
	MDJ_WAIT();
	const int p = ((const int *) a.src[1])[j];
	if (p % R != R - 1) {
		MDJ_LAUNCH_NEXT();
		return;
	}
	const int blk = p / R;
	const bool live = d < DIM; // the block is whole warps
	const mdj_i64 s1 = a.nb[0][1];
#if CELLS
	char * at = (char *) a.src[0] + (mdj_i64) ((const int *) a.src[3])[j] * s1; // the block's first cell
#else
	char * at = (char *) a.src[0] + (mdj_i64) j * a.nb[0][3] + (mdj_i64) (blk * R) * s1;
#endif
	float m = 0.0f;
	if (live) {
		for (int i = 0; i < R; ++i) m += __half2float(((const __half *) (at + (mdj_i64) i * s1))[d]);
		m = m / (float) R;
	}
	const int lane = d & 31, warp = d >> 5, nw = blockDim.x / 32;
	float v = mdj_warp_sum(m * m);
	if (lane == 0) red[warp] = v;
	__syncthreads();
	if (warp == 0) {
		v = lane < nw ? red[lane] : 0.0f;
		v = mdj_warp_sum(v);
		if (lane == 0) red[0] = v;
	}
	__syncthreads();
	const float y = live ? m * rsqrtf(red[0] / (float) DIM + mdj_pf(a, 0)) * ((const float *) a.src[2])[d] : 0.0f;
	if (live) ys[d] = y;
	__syncthreads();
	if (!live) {
		MDJ_LAUNCH_NEXT();
		return;
	}
	float out = y;
	if (d < NROPE) {
		const int half = NROPE / 2, i = d < half ? d : d - half;
		const float theta_scale = powf(mdj_pf(a, 1), -2.0f / (float) NROPE);
		const float theta = mdj_pf(a, 2) * ((float) blk * powf(theta_scale, (float) i));
		const float c = cosf(theta), s = sinf(theta);
		out = d < half ? ys[d] * c - ys[d + half] * s : ys[d - half] * s + ys[d] * c;
	}
	((__half *) (at + (mdj_i64) (R - 1) * s1))[d] = __float2half_rn(out);
	MDJ_LAUNCH_NEXT();
}
`

var poolKeyKernels sync.Map // [4]int{r, dim, nrope, cells} -> *JITKernel

// poolKeyWeights are the norms' weights as f32 leaves, made once.
var poolKeyWeights sync.Map // *tensor -> *tensor

// KeyBlocks is engine.BlockKeyer in one kernel (poolKeyBody): an f16 pool
// of one head of at most 1,024 dimensions, on a backend that compiles
// kernels.
func (p *kvPool) KeyBlocks(offsets []int, r int, w engine.Tensor, eps float32, ropeDims int, base float32) bool {
	if p.hk != 1 {
		return false
	}
	return p.b.keyBlocks(p.k, offsets, nil, r, w, eps, ropeDims, base)
}

// keyBlocks runs poolKeyBody over the keys k: block j in row j, or at cell
// first(offsets)[j] of a store of cells.
func (b *Backend) keyBlocks(keys *tensor, offsets []int, first func(offsets []int) []int32, r int, w engine.Tensor, eps float32, ropeDims int, base float32) bool {
	B, D := len(offsets), keys.shape[3]
	if !poolKey || !b.JITAvailable() || D > 1024 || ropeDims > D || ropeDims%2 != 0 ||
		keys.kv8() || keys.grp == nil || keys.grp.base == nil || keys.grp.base._type != C.GGML_TYPE_F16 {
		return false
	}
	key := [4]int{r, D, ropeDims, 0}
	if first != nil {
		key[3] = 1
	}
	var k *JITKernel
	if c, ok := poolKeyKernels.Load(key); ok {
		k = c.(*JITKernel)
	} else {
		var err error
		if k, err = b.JIT(JITSource{Name: "mdj_pool_key", Body: poolKeyBody, Defines: map[string]int{"R": r, "DIM": D, "NROPE": ropeDims, "CELLS": key[3]}}); err != nil {
			return false
		}
		poolKeyKernels.Store(key, k)
	}
	tw := b.keyWeight(w, D)
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	var pos *tensor
	if rs != nil && rs.offs != nil && len(rs.offs) == B {
		pos = b.here(rs.posB)
	} else {
		v := make([]int32, B)
		for j, o := range offsets {
			v[j] = int32(o)
		}
		pos = as(b.FromInt32(v, B))
	}
	in := []*tensor{pos, tw}
	if first != nil {
		in = append(in, as(b.StepRowInts(offsets, first, B)))
	}
	launch := JITLaunch{Grid: [3]int{B, 1, 1}, Block: [2]int{(D + 31) / 32 * 32, 1},
		Params: [6]int32{JITFloat(eps), JITFloat(base), JITFloat(float32(r))}}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	ctx := b.rec
	src := []*C.struct_ggml_tensor{keys.grp.base}
	for _, t := range in {
		src = append(src, contig(ctx, t.t))
	}
	nd := jitNode(ctx, k, launch, C.GGML_TYPE_I32, [4]int64{1, 1, 1, 1}, src)
	b.extra = append(b.extra, nd) // after the step's append (Append), before what reads the pool
	b.extraDeps = append(b.extraDeps, in...)
	return true
}

// keyWeight is the norm's weight w as an f32 leaf, made once.
func (b *Backend) keyWeight(w engine.Tensor, D int) *tensor {
	tw := as(w)
	if tw.dt == engine.F32 {
		return tw
	}
	if c, ok := poolKeyWeights.Load(tw); ok {
		return c.(*tensor)
	}
	f := as(b.FromFloats(b.Floats(w), D))
	f.pin = true
	poolKeyWeights.Store(tw, f)
	return f
}

var _ engine.BlockKeyer = (*kvPool)(nil)
