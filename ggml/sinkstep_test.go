//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// A STEP'S SINK IN THE BIAS PRODUCT IS THE SINK'S OWN PASS: B rows of n
// slots read by flash attention from a pool (RelAttendPool) and from cells
// (RelAttendCells), the sink taken out of the bias in the product that makes
// it (MEMDOORLLM_GGML_REL_SINKROW, the default) or in a pass of its own; the
// two within 1e-3 of the largest output (finding 297).
//
//	MEMDOORLLM_GGML_DEVICE=gpu go test -tags ggml ./ggml -run SinkInTheBiasProduct -v
func TestAStepsSinkInTheBiasProductIsTheSinksOwnPass(t *testing.T) {
	const B, n, H, G, D, dr, R = 4, 96, 4, 2, 128, 4, 8
	t.Setenv("MEMDOORLLM_GGML_REL_FA_POOL", "1")
	idx := make([]int32, n)
	hidden := make([]float32, B*n)
	cells := make([]int32, B*n)
	for i := range idx {
		idx[i] = int32(i % (R + 1))
		for j := 0; j < B; j++ {
			cells[j*n+i] = int32(j*n + i)
			if i >= n-j%7 {
				hidden[j*n+i] = float32(math.Inf(-1))
			}
		}
	}
	run := func(sinkRow string) map[string][]float32 {
		t.Setenv("MEMDOORLLM_GGML_REL_SINKROW", sinkRow)
		g := New()
		defer g.Close()
		g.ReserveCache(512)
		pj := g.FromFloats(rnd(dr*(R+1), 70), dr, R+1)
		var ks, vs []engine.Tensor
		var kc, vc engine.Tensor
		for j := 0; j < B; j++ {
			k := g.Cast(g.FromFloats(rnd(G*n*D, int64(71+j)), 1, G, n, D), engine.F16)
			v := g.Cast(g.FromFloats(rnd(G*n*D, int64(181+j)), 1, G, n, D), engine.F16)
			ks, vs = append(ks, k), append(vs, v)
			if kc == nil {
				kc, vc = k, v
			} else {
				kc, vc = g.Concat(kc, k, 2), g.Concat(vc, v, 2)
			}
		}
		g.Eval(kc, vc)
		kp, vp := g.RelPool(ks, vs, n, n)
		q := g.FromFloats(rnd(B*H*D, 331), B, H, 1, D)
		rl := g.FromFloats(rnd(B*H*dr, 441), B, 1, H, dr)
		sk := g.FromFloats(rnd(B*H, 551), B, 1, H)
		ti, th, tc := g.FromInt32(idx, n), g.FromFloats(hidden, B, 1, 1, n), g.FromInt32(cells, B, n)
		return map[string][]float32{
			"pool":  g.Floats(g.RelAttendPool(q, kp, vp, rl, pj, sk, ti, th, 0, n, 0.2, 1)),
			"cells": g.Floats(g.RelAttendCells(q, kc, vc, rl, pj, sk, ti, th, tc, 0.2, 1)),
		}
	}
	pass, row := run("0"), run("1")
	for _, path := range []string{"pool", "cells"} {
		_, largest := maxAbs(pass[path])
		diffOK(t, fmt.Sprintf("%s: the sink in the product against its own pass", path), 1e-3*largest, row[path], pass[path])
	}
}
