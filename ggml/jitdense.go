//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
)

// The dense JIT matmul: the expert kernel (jitMoEBody) compiled with DENSE,
// one expert every token chose, for a dense Q4_1 weight [out, in] and M
// tokens. Its blocks tile the rows and spread the tokens over the grid's z
// in chunks of PT, so a skinny weight (2,048 rows: 32 blocks of 64) still
// fills the card at 40 tokens; ggml's few-row MMQ gives such a weight a
// block a row tile and leaves most SMs idle (a 40-stream Qwen4 step: 254
// calls, 3.2 ms, 4x the bytes' time).
//
// On unless MEMDOORLLM_GGML_JIT_DENSE=0 (finding 389); the tuner's plan
// (jittune.go, a site per weight shape, whatever the model) keeps ggml's
// kernel at the token counts where it is faster.

func jitDenseOn() bool { return envvar.Getenv("MEMDOORLLM_GGML_JIT_DENSE") != "0" }

// jitDense is x [..., in] times the packed q [out, in] on the JIT kernel,
// or nil: off, not Q4_1, more than jitMoEMaxTok tokens, a shape the
// variants do not fit, or a bucket where the plan keeps ggml.
func (b *Backend) jitDense(tx, q *tensor, w, sc, bi engine.Tensor, groupSize, bits int) engine.Tensor {
	if !jitDenseOn() || jitBaseOnly || !b.JITAvailable() || jitSyms().arch < 80 || q.t._type != C.GGML_TYPE_Q4_1 || q.offCols > 0 || q.t.ne[2] != 1 {
		return nil
	}
	in, out := int(q.t.ne[0]), int(q.t.ne[1])
	nx := len(tx.shape)
	if tx.shape[nx-1] != in {
		return nil
	}
	M := numel(tx.shape) / in
	if M < 1 || M > jitMoEMaxTok {
		return nil
	}
	site := jitSite{In: in, Out: out, E: 1, K: 1, A1: true, Dense: true}
	v, base, planned := jitPlanned(site, M)
	if base {
		return nil
	}
	if !planned {
		if !jitTuningNow() {
			jitNoteSite(site, jitSiteWeight{w, sc, bi, groupSize, bits})
		}
		var ok bool
		if v, ok = jitMoEPick(M, 1, 1, in, out, false); !ok {
			return nil
		}
	} else if !v.fits(in, out) {
		return nil
	}
	k, err := b.JIT(JITSource{Name: "mdj_moe_q41", Body: jitMoEBody, Defines: map[string]int{
		"IN": in, "PT": v.PT, "WARPS": v.Warps, "UNROLL": v.Unroll, "PIPE": v.Pipe, "KSPLIT": max(1, v.KSplit), "CPASYNC": v.Async, "STAGES": max(2, v.Stages), "LATE_NEXT": jitLateNext, "A_ONE": 1, "GATED": 0, "DENSE": 1,
	}})
	if err != nil {
		jitMoEWarn(err)
		return nil
	}
	jitDenseNodes.Add(1)
	shape := append(append([]int(nil), tx.shape[:nx-1]...), out)
	return b.op(engine.F32, shape, []*tensor{tx, q, as(w)}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xb := contig(ctx, C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(in), 1, C.int64_t(M)))
		r := jitNode(ctx, k, JITLaunch{Grid: [3]int{out / v.rows(), 1, v.zs(M)}, Block: [2]int{v.Warps * 32, 1}},
			C.GGML_TYPE_F32, [4]int64{int64(out), 1, int64(M), 1}, []*C.struct_ggml_tensor{q.t, xb})
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, r, m[0], m[1], m[2], m[3])
	})
}
