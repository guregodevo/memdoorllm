//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
)

// MEMDOORLLM_KV takes f16 (the default) and q8_0, in either case; anything else
// stops the backend at its start, naming the setting.
func TestKVSetting(t *testing.T) {
	for v, want := range map[string]bool{"": false, "f16": false, "F16": false, "q8_0": true, "Q8_0": true} {
		t.Setenv(kvEnv, v)
		if got := kvSetting(); got != want {
			t.Errorf("MEMDOORLLM_KV=%q: q8_0 %v, want %v", v, got, want)
		}
	}
	for _, v := range []string{"q8", "q4_0", "bf16", "1"} {
		t.Setenv(kvEnv, v)
		func() {
			defer func() {
				r := recover()
				if r == nil || !strings.Contains(fmt.Sprint(r), "MEMDOORLLM_KV") {
					t.Errorf("MEMDOORLLM_KV=%q: recovered %v, want a panic naming MEMDOORLLM_KV", v, r)
				}
			}()
			New().Close()
		}()
	}
}

// kvCaches builds a key cache by Concat and a value cache by AppendValues
// on g from [1, Hk, total, D] keys and values, in appends of steps, the
// way qwen.KVCache does. The appends cross the reserved room, so the
// caches move to bigger buffers on the way.
func kvCaches(g *Backend, k, v []float32, Hk, D int, steps []int) (engine.Tensor, engine.Tensor) {
	total := 0
	for _, n := range steps {
		total += n
	}
	part := func(x []float32, from, n int) []float32 {
		out := make([]float32, 0, Hk*n*D)
		for h := 0; h < Hk; h++ {
			out = append(out, x[(h*total+from)*D:(h*total+from+n)*D]...)
		}
		return out
	}
	g.ReserveCache(100)
	var gk, gv engine.Tensor
	at := 0
	for _, n := range steps {
		kn := g.Cast(g.FromFloats(part(k, at, n), 1, Hk, n, D), engine.F16)
		vn := g.Cast(g.FromFloats(part(v, at, n), 1, Hk, n, D), engine.F16)
		if gk == nil {
			gk, gv = kn, vn
		} else {
			gk, gv = g.Concat(gk, kn, 2), g.AppendValues(gv, vn)
		}
		at += n
	}
	return gk, gv
}

// WITH MEMDOORLLM_KV=q8_0 THE CACHES THAT CAN BE ARE Q8_0, AND READ AS F16 ONES.
//
// Keys of a head dimension of whole blocks are Q8_0; values only under
// flash attention (without it they are kept transposed, and stay f16); a
// head dimension of 8 keeps both f16. Attention over them, a prompt chunk
// of 9 read padded, the values read back, a slice (a truncate) and the raw
// bytes a snapshot saves are held to the CPU backend over the same values
// in f32, and to the f16 cache: Q8_0 rounds each value to 1/254 of its
// block's largest, about 0.002 here.
func TestQ8CachesReadAsF16Caches(t *testing.T) {
	const H, Hk = 4, 2
	steps := []int{3, 300, 1, 2}
	total := 306
	for _, D := range []int{64, 8} {
		for _, flash := range []bool{false, true} {
			name := fmt.Sprintf("D %d, %s", D, map[bool]string{false: "transposed V", true: "flash"}[flash])
			k, v := rnd(Hk*total*D, 21), rnd(Hk*total*D, 22)
			c := cpu.New()
			ck, cv := c.FromFloats(k, 1, Hk, total, D), c.FromFloats(v, 1, Hk, total, D)
			q, q9 := rnd(H*2*D, 23), rnd(H*9*D, 24)
			scale := float32(1.0 / math.Sqrt(float64(D)))
			wantK, wantV := "f16", "f16"
			if D%32 == 0 {
				wantK = "q8_0"
				if flash {
					wantV = "q8_0"
				}
			}
			outs := map[string][][]float32{}
			for _, kv := range []string{"f16", "q8_0"} {
				t.Setenv(kvEnv, kv)
				g := New()
				if flash && !g.cpu {
					g.Close()
					continue // a GPU backend reads attention without flash (flashOnCPU)
				}
				g.flash = flash
				gk, gv := kvCaches(g, k, v, Hk, D, steps)
				kt, kb := as(gk).cacheLayout()
				vt, vb := as(gv).cacheLayout()
				if kv == "f16" && (kt != "f16" || vt != "f16") || kv == "q8_0" && (kt != wantK || vt != wantV) {
					t.Errorf("%s, MEMDOORLLM_KV=%s: keys %s, values %s; want %s and %s", name, kv, kt, vt, wantK, wantV)
				}
				t.Logf("%s, MEMDOORLLM_KV=%s: keys %s %d bytes a token, values %s %d", name, kv, kt, kb, vt, vb)
				tol := 5e-3
				if kv == "q8_0" {
					tol = 1e-2
				}
				got := [][]float32{
					g.Floats(g.SDPA(g.FromFloats(q, 1, H, 2, D), gk, gv, scale, true)),
					g.Floats(g.SDPA(g.FromFloats(q9, 1, H, 9, D), gk, gv, scale, true)),
					g.Floats(gv),
					g.Floats(g.Slice(gk, 2, 0, 5)),
				}
				outs[kv] = got
				diffOK(t, name+" "+kv+": SDPA", tol, got[0], c.Floats(c.SDPA(c.FromFloats(q, 1, H, 2, D), ck, cv, scale, true)))
				diffOK(t, name+" "+kv+": SDPA, 9 queries", tol, got[1], c.Floats(c.SDPA(c.FromFloats(q9, 1, H, 9, D), ck, cv, scale, true)))
				diffOK(t, name+" "+kv+": V read back", tol, got[2], c.Floats(cv))
				diffOK(t, name+" "+kv+": K sliced", tol, got[3], c.Floats(c.Slice(ck, 2, 0, 5)))
				// A snapshot (qwen.Session.Save) reads the cache's bytes by its
				// dtype: f16, two bytes a value, whatever the buffer holds.
				if dt, raw := g.DTypeOf(gk), g.Bytes(gk); dt != engine.F16 || len(raw) != 2*Hk*total*D {
					t.Errorf("%s, MEMDOORLLM_KV=%s: Bytes are %d of dtype %v, want %d of f16", name, kv, len(raw), dt, 2*Hk*total*D)
				} else {
					diffOK(t, name+" "+kv+": K bytes", tol, f16s(raw), k)
				}
				g.Close()
			}
			if wantK == "f16" && wantV == "f16" {
				for i := range outs["f16"] {
					if fmt.Sprint(outs["f16"][i]) != fmt.Sprint(outs["q8_0"][i]) {
						t.Errorf("%s: read %d differs under MEMDOORLLM_KV=q8_0, where every cache stays f16", name, i)
					}
				}
			}
		}
	}
}

func f16s(raw []byte) []float32 {
	out := make([]float32, len(raw)/2)
	for i := range out {
		out[i] = f16tof32(uint16(raw[2*i]) | uint16(raw[2*i+1])<<8)
	}
	return out
}

// A POOL OF Q8_0 KEYS (a batched step's) READS AS EACH CONVERSATION'S OWN.
//
// Three conversations of 40, 7 and 0 tokens join a pool; one token is
// appended to each and attention reads every row against the CPU backend
// over the same values. The pool's keys are Q8_0, its values f16 (v·scores
// reads them transposed). A row taken back out is the conversation's own
// cache.
func TestAQ8PoolReadsAsEachConversationsOwn(t *testing.T) {
	t.Setenv(kvEnv, "q8_0")
	const H, Hk, D, room = 4, 2, 64, 96
	lens := []int{40, 7, 0}
	scale := float32(1.0 / math.Sqrt(D))
	for _, flash := range []bool{false, true} {
		g := New()
		if flash && !g.cpu {
			g.Close()
			continue // a GPU backend reads attention without flash (flashOnCPU)
		}
		g.flash = flash
		c := cpu.New()
		var ks, vs []engine.Tensor
		var kAll, vAll [][]float32
		for j, n := range lens {
			k, v := rnd(Hk*(n+1)*D, int64(100+j)), rnd(Hk*(n+1)*D, int64(200+j))
			kAll, vAll = append(kAll, k), append(vAll, v)
			if n == 0 {
				ks, vs = append(ks, nil), append(vs, nil)
				continue
			}
			first := func(x []float32) []float32 { return headsPrefix(x, Hk, n+1, n, D) }
			gk, gv := kvCaches(g, first(k), first(v), Hk, D, []int{n - 1, 1})
			ks, vs = append(ks, gk), append(vs, gv)
		}
		pool := g.PoolKV(ks, vs, Hk, D, D, room).(*kvPool)
		if kt, _ := pool.k.cacheLayout(); kt != "q8_0" {
			t.Errorf("flash %v: the pool's keys are %s, want q8_0", flash, kt)
		}
		if vt, _ := pool.v.cacheLayout(); vt != "f16" {
			t.Errorf("flash %v: the pool's values are %s, want f16", flash, vt)
		}
		B := len(lens)
		kNew, vNew := make([]float32, 0, B*Hk*D), make([]float32, 0, B*Hk*D)
		for j, n := range lens {
			kNew = append(kNew, headsAt(kAll[j], Hk, n+1, n, D)...)
			vNew = append(vNew, headsAt(vAll[j], Hk, n+1, n, D)...)
		}
		pool.Append(g.Cast(g.FromFloats(kNew, B, Hk, 1, D), engine.F16), g.Cast(g.FromFloats(vNew, B, Hk, 1, D), engine.F16), lens)
		q := rnd(B*H*D, 300)
		after := make([]int, B)
		for j, n := range lens {
			after[j] = n + 1
		}
		got := g.Floats(pool.Attend(g.FromFloats(q, B, H, 1, D), after, scale))
		for j, n := range lens {
			want := c.Floats(c.SDPA(c.FromFloats(q[j*H*D:(j+1)*H*D], 1, H, 1, D),
				c.FromFloats(kAll[j], 1, Hk, n+1, D), c.FromFloats(vAll[j], 1, Hk, n+1, D), scale, false))
			diffOK(t, fmt.Sprintf("flash %v: pool row %d", flash, j), 2e-2, got[j*H*D:(j+1)*H*D], want)
		}
		rk, rv := pool.Row(0, lens[0]+1)
		diffOK(t, fmt.Sprintf("flash %v: row 0's keys taken back", flash), 2e-2, g.Floats(rk), kAll[0])
		diffOK(t, fmt.Sprintf("flash %v: row 0's values taken back", flash), 5e-3, g.Floats(rv), vAll[0])
		g.Close()
	}
}

// headsPrefix is the first n tokens of each head of x [1, Hk, total, D].
func headsPrefix(x []float32, Hk, total, n, D int) []float32 {
	out := make([]float32, 0, Hk*n*D)
	for h := 0; h < Hk; h++ {
		out = append(out, x[h*total*D:(h*total+n)*D]...)
	}
	return out
}

// headsAt is token i of each head of x [1, Hk, total, D].
func headsAt(x []float32, Hk, total, i, D int) []float32 {
	out := make([]float32, 0, Hk*D)
	for h := 0; h < Hk; h++ {
		out = append(out, x[(h*total+i)*D:(h*total+i+1)*D]...)
	}
	return out
}

// A RECORDED STEP WRITES AND READS Q8_0 KEYS (set_rows into the buffer).
func TestARecordedStepOverQ8Caches(t *testing.T) {
	t.Setenv(kvEnv, "q8_0")
	replayOnCPU, replayTest = true, true
	defer func() { replayOnCPU, replayTest = false, false }()
	for _, dims := range [][5]int{{16, 8, 128, 30, 330}, {16, 8, 128, 40, 330}, {4, 2, 64, 31, 64}} {
		for _, flash := range []bool{false, true} {
			recordedAttention(t, flash, dims[0], dims[1], dims[2], dims[3], dims[4])
		}
	}
}

// Under MEMDOORLLM_KV=q8_0 without flash attention a layer's keys are Q8_0 and
// its values f16: they still get the same room.
func TestALayersQ8KeysAndF16ValuesGetTheSameRoom(t *testing.T) {
	t.Setenv(kvEnv, "q8_0")
	TestALayersKeysAndValuesGetTheSameRoom(t)
}
