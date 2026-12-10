//go:build ggml

package ggml

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// tinyLM is a two-layer attention-only language model of random weights:
// RMSNorm, q, k and v projections, RoPE, the keys and values in
// qwen.KVCache (the caches of the Qwen models), SDPA, the output
// projection and the residual, then the head. 4 query heads and 2 key
// heads of 32: one Q8_0 block a head.
type tinyLM struct {
	b                *Backend
	emb, head, norm  engine.Tensor
	wq, wk, wv, wo   []engine.Tensor
	hidden, vocab    int
	heads, kvh, dim  int
	caches           []*qwen.KVCache
	cacheTypes       map[string]int
	keyBytes, vBytes int
}

func newTinyLM(b *Backend, seed int64) *tinyLM {
	const hidden, vocab, heads, kvh, dim, layers = 128, 64, 4, 2, 32, 2
	r := rand.New(rand.NewSource(seed))
	w := func(scale float64, shape ...int) engine.Tensor {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * scale)
		}
		t := b.FromFloats(v, shape...)
		as(t).pin = true
		return t
	}
	m := &tinyLM{b: b, hidden: hidden, vocab: vocab, heads: heads, kvh: kvh, dim: dim}
	m.emb = w(1, vocab, hidden)
	m.head = w(3/math.Sqrt(hidden), hidden, vocab)
	ones := make([]float32, hidden)
	for i := range ones {
		ones[i] = 1
	}
	m.norm = b.FromFloats(ones, hidden)
	as(m.norm).pin = true
	s := 1 / math.Sqrt(hidden)
	for l := 0; l < layers; l++ {
		m.wq = append(m.wq, w(s, hidden, heads*dim))
		m.wk = append(m.wk, w(s, hidden, kvh*dim))
		m.wv = append(m.wv, w(s, hidden, kvh*dim))
		m.wo = append(m.wo, w(1/math.Sqrt(heads*dim), heads*dim, hidden))
		m.caches = append(m.caches, &qwen.KVCache{})
	}
	return m
}

// forward reads ids at offset and returns the last token's logits.
func (m *tinyLM) forward(ids []int32, offset int) []float32 {
	b := m.b
	L := len(ids)
	x := b.Reshape(b.TakeAxis(m.emb, b.FromInt32(ids, L), 0), 1, L, m.hidden)
	heads := func(t engine.Tensor, h int) engine.Tensor {
		return b.Transpose(b.Reshape(t, 1, L, h, m.dim), 0, 2, 1, 3)
	}
	for l := range m.wq {
		xn := b.RMSNorm(x, m.norm, 1e-6)
		q := b.RoPE(heads(b.MatMul(xn, m.wq[l]), m.heads), m.dim, false, 10000, 1, offset)
		k := b.RoPE(heads(b.MatMul(xn, m.wk[l]), m.kvh), m.dim, false, 10000, 1, offset)
		v := heads(b.MatMul(xn, m.wv[l]), m.kvh)
		kc, vc := m.caches[l].Update(b, k, v)
		a := b.SDPA(q, kc, vc, float32(1/math.Sqrt(float64(m.dim))), L > 1)
		a = b.Reshape(b.Transpose(a, 0, 2, 1, 3), 1, L, m.heads*m.dim)
		x = b.Add(x, b.MatMul(a, m.wo[l]))
	}
	logits := b.MatMul(b.Slice(b.RMSNorm(x, m.norm, 1e-6), 1, L-1, L), m.head)
	out := b.Floats(logits)
	m.cacheTypes, m.keyBytes, m.vBytes = map[string]int{}, 0, 0
	for _, c := range m.caches {
		kt, kb := as(c.K).cacheLayout()
		vt, vb := as(c.V).cacheLayout()
		m.cacheTypes["K "+kt]++
		m.cacheTypes["V "+vt]++
		m.keyBytes += kb
		m.vBytes += vb
	}
	return out
}

func argmax(v []float32) int32 {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return int32(best)
}

// generate reads a prompt in one chunk and decodes n tokens greedily, or,
// with force, feeds force's tokens instead of its own (teacher forcing):
// the logits of every step, and the tokens.
func (m *tinyLM) generate(prompt []int32, n int, force []int32) ([][]float32, []int32) {
	var logits [][]float32
	var toks []int32
	l := m.forward(prompt, 0)
	pos := len(prompt)
	for i := 0; i < n; i++ {
		logits = append(logits, l)
		next := argmax(l)
		if force != nil {
			next = force[i]
		}
		toks = append(toks, next)
		l = m.forward([]int32{next}, pos)
		pos++
	}
	return logits, toks
}

// A TINY MODEL GENERATES THE SAME TOKENS OVER Q8_0 CACHES.
//
// A prompt of 40 tokens read in one chunk (the caches read padded, the
// mask past them), then 48 tokens decoded greedily. With MEMDOORLLM_KV=q8_0 the greedy tokens
// are those of the f16 caches, and the logits of every step, fed the f16
// run's tokens, are within 1% of the largest logit of the f16 run. With
// MEMDOORLLM_KV unset and with f16 the logits are bit for bit the same.
func TestATinyModelGeneratesTheSameTokensOverQ8Caches(t *testing.T) {
	const n = 48
	prompt := make([]int32, 40)
	r := rand.New(rand.NewSource(7))
	for i := range prompt {
		prompt[i] = int32(r.Intn(64))
	}
	probe := New()
	onCPU := probe.cpu
	probe.Close()
	for _, flash := range []bool{false, true} {
		if flash && !onCPU {
			continue // a GPU backend reads attention without flash (flashOnCPU)
		}
		name := map[bool]string{false: "transposed V", true: "flash"}[flash]
		run := func(kv string, force []int32) ([][]float32, []int32, *tinyLM) {
			t.Setenv(kvEnv, kv)
			b := New()
			t.Cleanup(b.Close)
			b.flash = flash
			b.ReserveCache(64)
			m := newTinyLM(b, 11)
			l, toks := m.generate(prompt, n, force)
			return l, toks, m
		}
		l16, t16, m16 := run("", nil)
		lf16, tf16, _ := run("f16", nil)
		if fmt.Sprint(l16) != fmt.Sprint(lf16) || fmt.Sprint(t16) != fmt.Sprint(tf16) {
			t.Errorf("%s: MEMDOORLLM_KV=f16 differs from MEMDOORLLM_KV unset", name)
		}
		_, t8, m8 := run("q8_0", nil)
		l8, _, _ := run("q8_0", t16)
		var worst, largest float64
		for i := range l16 {
			for j := range l16[i] {
				worst = max(worst, math.Abs(float64(l8[i][j]-l16[i][j])))
				largest = max(largest, math.Abs(float64(l16[i][j])))
			}
		}
		same := 0
		for same < n && t8[same] == t16[same] {
			same++
		}
		t.Logf("%s: f16 caches %v, %d+%d bytes a token; q8_0 %v, %d+%d bytes a token", name,
			m16.cacheTypes, m16.keyBytes, m16.vBytes, m8.cacheTypes, m8.keyBytes, m8.vBytes)
		t.Logf("%s: logits off by %.4g at most (largest %.3g, %.3f%%); greedy tokens the same for %d of %d",
			name, worst, largest, 100*worst/largest, same, n)
		if worst > 1e-2*largest || math.IsNaN(worst) {
			t.Errorf("%s: the logits over q8_0 caches are off by %.3g, more than 1%% of %.3g", name, worst, largest)
		}
		if same != n {
			t.Errorf("%s: greedy over q8_0 caches parts from f16 at token %d: %v, f16 %v", name, same, t8, t16)
		}
		if m8.cacheTypes["K q8_0"] != len(m8.caches) || (flash && m8.cacheTypes["V q8_0"] != len(m8.caches)) || (!flash && m8.cacheTypes["V f16"] != len(m8.caches)) {
			t.Errorf("%s: the caches under q8_0 are %v", name, m8.cacheTypes)
		}
	}
}

// RELATTEND (INKLING 2'S ATTENTION) READS Q8_0 KEYS IN PLACE.
//
// A key cache by Concat and a value cache by AppendValuesT, 2 key heads of
// 32 over 70 tokens, read by one query at the last position and by a
// chunk of 6 queries after it, full and sliding (a window of 16), with
// MEMDOORLLM_KV=q8_0 and without. The keys are Q8_0, the values (kept
// transposed) f16; the attention is within 1% of the largest output of
// the f16 caches'.
func TestRelAttendReadsQ8Keys(t *testing.T) {
	const H, G, D, T, dr, R = 4, 2, 32, 70, 4, 8
	k, v := rnd(G*(T+6)*D, 61), rnd(G*(T+6)*D, 62)
	q1, q6 := rnd(H*D, 63), rnd(H*6*D, 64)
	rel1, rel6 := rnd(H*dr, 65), rnd(6*H*dr, 66)
	proj := rnd(dr*(R+1), 67)
	sinks1, sinks6 := rnd(H, 68), rnd(6*H, 69)
	for _, window := range []int{0, 16} {
		outs := map[string][2][]float32{}
		for _, kv := range []string{"f16", "q8_0"} {
			t.Setenv(kvEnv, kv)
			g := New()
			g.ReserveCache(128)
			part := func(x []float32, from, n int) []float32 {
				out := make([]float32, 0, G*n*D)
				for h := 0; h < G; h++ {
					out = append(out, x[(h*(T+6)+from)*D:(h*(T+6)+from+n)*D]...)
				}
				return out
			}
			kc := g.Cast(g.FromFloats(part(k, 0, T-1), 1, G, T-1, D), engine.F16)
			vc := g.Cast(g.FromFloats(part(v, 0, T-1), 1, G, T-1, D), engine.F16)
			kc = g.Concat(kc, g.Cast(g.FromFloats(part(k, T-1, 1), 1, G, 1, D), engine.F16), 2)
			vc = g.AppendValuesT(vc, g.Cast(g.FromFloats(part(v, T-1, 1), 1, G, 1, D), engine.F16))
			if kt, _ := as(kc).cacheLayout(); kt != map[string]string{"f16": "f16", "q8_0": "q8_0"}[kv] {
				t.Errorf("MEMDOORLLM_KV=%s: the keys are %s", kv, kt)
			}
			if vt, _ := as(vc).cacheLayout(); vt != "f16" {
				t.Errorf("MEMDOORLLM_KV=%s: the values are %s, want f16", kv, vt)
			}
			pj := g.FromFloats(proj, dr, R+1)
			one := g.RelAttend(g.FromFloats(q1, 1, H, 1, D), kc, vc, g.FromFloats(rel1, 1, 1, H, dr), pj, g.FromFloats(sinks1, 1, 1, H), T-1, window, 0.2, 1)
			kc6 := g.Concat(kc, g.Cast(g.FromFloats(part(k, T, 6), 1, G, 6, D), engine.F16), 2)
			vc6 := g.AppendValuesT(vc, g.Cast(g.FromFloats(part(v, T, 6), 1, G, 6, D), engine.F16))
			six := g.RelAttend(g.FromFloats(q6, 1, H, 6, D), kc6, vc6, g.FromFloats(rel6, 1, 6, H, dr), pj, g.FromFloats(sinks6, 1, 6, H), T, window, 0.2, 1)
			if one == nil || six == nil {
				t.Fatalf("MEMDOORLLM_KV=%s, window %d: RelAttend read no caches in place (one %v, six %v)", kv, window, one != nil, six != nil)
			}
			outs[kv] = [2][]float32{g.Floats(one), g.Floats(six)}
			g.Close()
		}
		for i, what := range []string{"one query", "a chunk of 6"} {
			want := outs["f16"][i]
			_, largest := maxAbs(want)
			diffOK(t, fmt.Sprintf("window %d, %s: q8_0 keys against f16", window, what), 1e-2*largest, outs["q8_0"][i], want)
		}
	}
}

func maxAbs(v []float32) (int, float64) {
	at, m := 0, 0.0
	for i, x := range v {
		if a := math.Abs(float64(x)); a > m {
			at, m = i, a
		}
	}
	return at, m
}
