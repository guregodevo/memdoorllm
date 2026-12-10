//go:build ggml

package inkling2

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// THE GGML BACKEND FOLLOWS THE REFERENCE.
//
// The f32 tiny model on ggml (the CPU device here, CUDA on a GPU host).
// ggml rounds a quantized matmul's input to 8 bits, which the reference
// does not: the first four visits are within 5% of the reference's, and
// with random weights an expert choice flips after them, as it does for
// the bf16 model on MLX. The run goes on to the logits and a generation,
// which must be numbers.
func TestGGMLMatchesTheReference(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	check := func(name string, got engine.Tensor) {
		t.Helper()
		g, w := b.Floats(got), wantFloats(t, want, name)
		if len(g) != len(w) {
			t.Fatalf("%s: %d values, the reference has %d", name, len(g), len(w))
		}
		if d, s := maxDiff(g, w); d > 5e-2*s || math.IsNaN(d) {
			t.Errorf("%s: off by %.3g (largest value %.3g)", name, d, s)
		}
	}
	var visits []engine.Tensor
	h := m.hidden(b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches(), func(i int, h engine.Tensor) {
		if i < 0 {
			check("embed", h)
			return
		}
		visits = append(visits, h)
	})
	if len(visits) != m.Cfg.Visits() {
		t.Fatalf("%d visits, want %d", len(visits), m.Cfg.Visits())
	}
	for i, v := range visits[:4] {
		check(fmt.Sprintf("visit.%02d", i), v)
	}
	for _, v := range b.Floats(m.logits(h)) {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("a logit is %v", v)
		}
	}
	if got := m.NewSession().Generate(b, ids[:8], 8, qwen.SampleParams{}); len(got) != 8 {
		t.Errorf("generated %v, want 8 tokens", got)
	}
}

// ONE TOKEN AT A TIME FOLLOWS ONE PASS ON GGML.
//
// One token goes through the backend's own operations (the attention over
// caches read in place, the convolutions, the mixes, the gates); a chunk
// goes through the model's. Twelve tokens in two chunks, then one at a
// time past the sliding window of 8. The two round differently (a
// quantized matmul rounds its input by block), and the tiny model's random
// weights grow that from token to token: the first three single tokens are
// held to 3% of the largest logit. TestGGMLATokensOperationsAreTheModels
// holds each operation to the model's own.
func TestGGMLStepsFollowOnePass(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	vocab := m.Cfg.UnpaddedVocab
	full := b.Floats(m.logits(m.hidden(b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches(), nil)))
	_, scale := maxDiff(full, full)

	caches := m.newCaches()
	for pos := 0; pos < len(ids); {
		n, tol := 1, 3e-2
		if pos < 12 {
			n, tol = 6, 2e-3
		}
		got := b.Floats(m.logits(m.hidden(b.FromInt32(ids[pos:pos+n], n), n, pos, caches, nil)))
		d, _ := maxDiff(got, full[pos*vocab:(pos+n)*vocab])
		if math.IsNaN(d) || (pos < 15 && d > tol*scale) {
			t.Errorf("tokens %d..%d: off by %.3g from one pass (largest value %.3g)", pos, pos+n-1, d, scale)
		}
		pos += n
	}
	if got := caches[0].(*VisitCache).K.Shape()[2]; got != len(ids) {
		t.Errorf("a sliding layer keeps %d keys on ggml, want all %d", got, len(ids))
	}
}

// A PROMPT READ IN CHUNKS GIVES THE LOGITS OF ONE PASS ON GGML.
//
// The first chunk goes through the model's own attention, the ones after
// through the backend's (the caches read in place, the bias gathered for
// the whole chunk in one operation). Chunks of 6, 6, 6 and 2: the third
// starts past the sliding window of 8, so a sliding layer reads its caches
// from the middle. The backend takes a chunk's queries in pieces over a
// long context; here in pieces of 4.
func TestGGMLChunksGiveTheLogitsOfOnePass(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_GGML_REL_PIECE", "4") // a chunk's queries in two pieces
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	vocab := m.Cfg.UnpaddedVocab
	full := b.Floats(m.logits(m.hidden(b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches(), nil)))
	_, scale := maxDiff(full, full)
	caches := m.newCaches()
	for pos := 0; pos < len(ids); {
		n := min(6, len(ids)-pos)
		got := b.Floats(m.logits(m.hidden(b.FromInt32(ids[pos:pos+n], n), n, pos, caches, nil)))
		if d, _ := maxDiff(got, full[pos*vocab:(pos+n)*vocab]); d > 2e-3*scale || math.IsNaN(d) {
			t.Errorf("tokens %d..%d: off by %.3g from one pass (largest value %.3g)", pos, pos+n-1, d, scale)
		}
		pos += n
	}
}

// A PROMPT'S FIRST CHUNK THROUGH THE BACKEND'S ATTENTION GIVES THE MODEL'S OWN LOGITS.
//
// The first chunk's keys and values are made caches in buffers
// (StartCache) and its attention reads them in place, as the chunks after
// it do: the model's own operations wrote the scores, the bias and the
// weights of every query by every slot once each (Inkling 2 Mini, RTX
// 5090: 1,100 tokens read in 0.57 s for 0.66, 2,300 in 1.12 for 1.57).
// The whole prompt in one chunk, past the sliding window of 8, both ways:
// they agree to 0.2% of the largest value, and so do the chunks after it.
func TestGGMLAFirstChunkThroughTheBackendGivesTheModelsLogits(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	ids := wantTokens(t, want)
	vocab := m.Cfg.UnpaddedVocab
	read := func(on bool, first int) []float32 {
		old := firstChunkCache
		firstChunkCache = on
		defer func() { firstChunkCache = old }()
		caches := m.newCaches()
		var out []float32
		for pos := 0; pos < len(ids); {
			n := min(first, len(ids)-pos)
			if pos > 0 {
				n = min(6, len(ids)-pos)
			}
			out = append(out, b.Floats(m.logits(m.hidden(b.FromInt32(ids[pos:pos+n], n), n, pos, caches, nil)))...)
			pos += n
		}
		if len(out) != len(ids)*vocab {
			t.Fatalf("%d logits, want %d", len(out), len(ids)*vocab)
		}
		return out
	}
	for _, first := range []int{len(ids), 12} {
		own, fused := read(false, first), read(true, first)
		_, scale := maxDiff(own, own)
		if d, _ := maxDiff(fused, own); d > 2e-3*scale || math.IsNaN(d) {
			t.Errorf("a first chunk of %d tokens: off by %.3g from the model's own attention (largest value %.3g)", first, d, scale)
		}
	}
}

// A TOKEN'S OPERATIONS ON GGML ARE THE MODEL'S OWN.
//
// Each part of a layer that has no state, on one token: through the
// backend's fused operation and through the model's operations (the
// backend's set aside), on every layer of the tiny model. They agree to
// 0.2% of the largest value.
func TestGGMLATokensOperationsAreTheModels(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	c := m.c
	r := rand.New(rand.NewSource(3))
	rnd := func(shape ...int) engine.Tensor {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64())
		}
		return b.FromFloats(v, shape...)
	}
	both := func(name string, f func() engine.Tensor) {
		t.Helper()
		fused := b.Floats(f())
		rel := c.rel
		c.rel = nil
		own := b.Floats(f())
		c.rel = rel
		if d, s := maxDiff(fused, own); d > 2e-3*s || math.IsNaN(d) || len(fused) != len(own) {
			t.Errorf("%s: off by %.3g (largest value %.3g)", name, d, s)
		}
	}
	hidden := m.Cfg.Hidden
	for i, l := range m.Layers {
		x, msg := rnd(1, 1, hidden), rnd(1, 1, hidden)
		both(fmt.Sprintf("layer %d MLP", i), func() engine.Tensor { return l.MLP.Forward(c, x) })
		blocks := []engine.Tensor{rnd(1, 1, hidden), rnd(1, 1, hidden)}
		both(fmt.Sprintf("layer %d depth mix", i), func() engine.Tensor {
			c.stacks = nil
			return c.depthAttention(blocks, x, l.MLPQueryT)
		})
		// The same on a chunk of three tokens, and a mix of several queries.
		x3 := rnd(1, 3, hidden)
		both(fmt.Sprintf("layer %d MLP, three tokens", i), func() engine.Tensor { return l.MLP.Forward(c, x3) })
		blocks3 := []engine.Tensor{rnd(1, 3, hidden), rnd(1, 3, hidden)}
		for _, q := range []engine.Tensor{l.MLPQueryT, l.AttnQueryT} {
			if q == nil {
				continue
			}
			both(fmt.Sprintf("layer %d depth mix, three tokens", i), func() engine.Tensor {
				c.stacks = nil
				return c.depthAttention(blocks3, x3, q)
			})
		}
		if l.MLPGate != nil {
			both(fmt.Sprintf("layer %d message gate", i), func() engine.Tensor { return l.MLPGate.Forward(c, x, msg) })
			// The query, key and value gates as one batch against each alone,
			// on three inputs and on one shared by the three.
			gates := []*MessageGate{l.QGate, l.KGate, l.VGate}
			three, msgs := rnd(1, 1, 3, hidden), rnd(1, 1, 3, hidden)
			chunk, chunkMsgs, chunkOne := rnd(1, 3, 3, hidden), rnd(1, 3, 3, hidden), rnd(1, 3, hidden)
			both(fmt.Sprintf("layer %d message gate, three tokens", i), func() engine.Tensor {
				return l.MLPGate.Forward(c, chunkOne, c.pick(chunkMsgs, 0))
			})
			for n, in := range []engine.Tensor{three, x, chunk, chunkOne} {
				msgs := msgs
				if n >= 2 {
					msgs = chunkMsgs
				}
				both(fmt.Sprintf("layer %d gates in a batch", i), func() engine.Tensor {
					if c.rel != nil {
						var d, f, a []engine.Tensor
						for _, g := range gates {
							d, f, a = append(d, g.DownT), append(f, g.ForgetT), append(a, g.AdmitT)
						}
						return c.rel.GateMixRows(in, msgs, d, f, a, defaultEps)
					}
					var out engine.Tensor
					for j, g := range gates {
						h := in
						if len(in.Shape()) == 4 {
							h = c.pick(in, j)
						}
						row := c.ExpandDims(g.Forward(c, h, c.pick(msgs, j)), 2)
						if out == nil {
							out = row
						} else {
							out = c.Concat(out, row, 2)
						}
					}
					return out
				})
			}
		}
		both(fmt.Sprintf("layer %d clip", i), func() engine.Tensor {
			if c.rel != nil {
				return c.ScalarMul(c.l2unit(x, nil, 3), 3)
			}
			return c.l2clip(x, nil, 3)
		})
		// A convolution over a tail of three earlier inputs: the cache is
		// filled by the model's own path, then one token each way.
		prime := rnd(1, 3, hidden)
		conv := func() engine.Tensor {
			vc := &VisitCache{rel: c.rel}
			vc.begin(3)
			c.shortConv(prime, l.MLPConv, vc, 3)
			vc.begin(1)
			return c.shortConv(x, l.MLPConv, vc, 3)
		}
		both(fmt.Sprintf("layer %d convolution", i), conv)
	}
}

// A RECORDED STEP GENERATES WHAT A STEP BUILT EVERY TOKEN GENERATES.
//
// Greedy from the first 8 tokens: with the decode step recorded once and
// run again (MEMDOORLLM_GGML_REPLAY=cpu) and with it built every token, then a
// second reply on the same session from a prompt that keeps the first 6
// tokens, which cuts the caches back before decoding again.
func TestGGMLARecordedStepGeneratesTheSameTokens(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	run := func(replay string) [][]int32 {
		t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
		b := ggml.New()
		defer b.Close()
		m, want := loadTiny(t, b, "f32", false)
		b.PinAll()
		ids := wantTokens(t, want)
		s := m.NewSession()
		first := s.Generate(b, ids[:8], 12, qwen.SampleParams{})
		second := s.Generate(b, append(append([]int32(nil), ids[:6]...), ids[10:14]...), 12, qwen.SampleParams{})
		return [][]int32{first, second}
	}
	built, recorded := run("0"), run("cpu")
	if fmt.Sprint(built) != fmt.Sprint(recorded) {
		t.Errorf("recorded steps generated %v, steps built every token %v", recorded, built)
	}
	if len(recorded[0]) != 12 || len(recorded[1]) != 12 {
		t.Errorf("generated %d and %d tokens, want 12 and 12", len(recorded[0]), len(recorded[1]))
	}
}

// A SLIDING LAYER THAT DROPS WHAT ITS WINDOW NO LONGER REACHES GENERATES
// THE SAME TOKENS.
//
// The tiny model's window is 8. With a slack of 3 a sliding layer's keys
// are cut back to 7 whenever they pass 10, at a forward pass: every token
// when the step is built every token, every 256 (a recorded step's bucket,
// when it is recorded again) when it is replayed. The tokens generated are
// those of the same session keeping every key: 24 built every token, 270
// replayed, past the cut at 256. The replayed sessions part later by
// rounding (measured): the trimmed one reads 7 fewer masked slots, the sums
// round apart, and the random weights have a near tie there: at token 460
// on ggml b8640, at 284 on b13070's CPU on macOS (arm64), past 400 on
// Linux (x86-64). A check against one
// pass of the model's own operations is no use here: a replayed step on
// ggml's CPU rounds apart from one pass by token 84, trimmed or not. Then
// a prompt that shares only its first 4 tokens with the reply is read
// again, the same tokens either way.
func TestGGMLATrimmedSlidingLayerGeneratesTheSameTokens(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	for _, tc := range []struct {
		replay   string
		n, bound int // tokens generated, and the keys a sliding layer may hold after
	}{{"0", 24, 7 + 3 + 1}, {"cpu", 270, 7 + 3 + 1 + 256}} {
		t.Run("replay "+tc.replay, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_GGML_REPLAY", tc.replay)
			type result struct {
				first, again []int32
				held         int
			}
			run := func(slack int) result {
				old := trimSlack
				trimSlack = slack
				defer func() { trimSlack = old }()
				b := ggml.New()
				defer b.Close()
				m, want := loadTiny(t, b, "f32", false)
				b.PinAll()
				ids := wantTokens(t, want)
				s := m.NewSession()
				var r result
				r.first = s.Generate(b, ids[:8], tc.n, qwen.SampleParams{})
				r.held = s.Caches[0].(*VisitCache).K.Shape()[2]
				r.again = s.Generate(b, append(append([]int32(nil), ids[:4]...), ids[10:14]...), 8, qwen.SampleParams{})
				return r
			}
			whole, trimmed := run(1<<20), run(3)
			if fmt.Sprint(trimmed.first) != fmt.Sprint(whole.first) {
				t.Errorf("trimmed: %v\nevery key kept: %v", trimmed.first, whole.first)
			}
			if fmt.Sprint(trimmed.again) != fmt.Sprint(whole.again) {
				t.Errorf("after the cut, trimmed: %v, every key kept: %v", trimmed.again, whole.again)
			}
			if whole.held != 8+tc.n-1 || trimmed.held > tc.bound {
				t.Errorf("a sliding layer holds %d keys trimmed and %d whole, want at most %d and %d", trimmed.held, whole.held, tc.bound, 8+tc.n-1)
			}
		})
	}
}

// A CACHE GOES BACK ONLY TO WHAT IT STILL HOLDS.
//
// A sliding layer that dropped its keys before position 5 keeps its marks
// from 5 on: a mark at 6 is a place to go back to, one at 3 is not, and the
// session reads the prompt again instead.
func TestATrimmedCacheGoesBackOnlyToWhatItHolds(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	c := &VisitCache{rel: b, steps: 9, first: 5, marks: map[int]visitMark{3: {}, 6: {}}}
	for n, want := range map[int]bool{0: true, 3: false, 6: true, 9: true} {
		if got := c.CanTruncate(n); got != want {
			t.Errorf("back to %d: %v, want %v", n, got, want)
		}
	}
}

// A TRIM KEEPS THE MARK A NEXT PROMPT GOES BACK TO.
//
// A session marks a prompt one token short of its end (qwen.Session's
// endMark): a next prompt that repeats it and parts after goes back there.
// A sliding layer that drops its old keys while the reply is decoded
// (trimSlack 3) kept that mark with 2 of the 7 keys before it: the next
// prompt read on from it with a window short of 5, and its logits were
// off a fresh session's by 80% of the largest (main at 3f56556). The
// latest mark now keeps a copy of its window, and the logits are a fresh
// session's.
// MEMDOORLLM_INKLING_HOST_MARKS=1: the window a sliding layer keeps at a mark
// is in host memory, not on the device, and the next turn returning there
// reads it back: the logits of TestGGMLATrimKeepsTheNextTurnsMark.
func TestGGMLAMarkKeptInHostMemoryGivesTheNextTurnsLogits(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	oldSlack, oldHost := trimSlack, hostMarks
	trimSlack, hostMarks = 3, true
	defer func() { trimSlack, hostMarks = oldSlack, oldHost }()
	// The prompts part within markMinTokens (256): marked anyway (#173).
	defer qwen.SetMarkMinTokens(qwen.SetMarkMinTokens(0))
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	x := wantTokens(t, want)
	prompt := append(append([]int32{}, x[:4]...), 41, 42, 43, 44, 45, 46, 47)
	s := m.NewBatchSession()
	s.Generate(b, x[:6], 3, qwen.SampleParams{})
	s.Generate(b, prompt, 6, qwen.SampleParams{})
	host, device := 0, 0
	for _, c := range s.Caches {
		for _, mk := range c.(*VisitCache).marks {
			if mk.hk != nil {
				host++
			}
			if mk.k != nil {
				device++
			}
		}
	}
	if host == 0 || device != 0 {
		t.Fatalf("marks kept: %d in host memory, %d on the device; want them all in host memory", host, device)
	}
	again := append(append([]int32{}, prompt...), 90, 91)
	next := s.Prefill(b, again, nil)
	fresh := m.NewBatchSession().Prefill(b, again, nil)
	diff, scale := maxDiff(next, fresh)
	// 1.1% on Linux x86-64: the two tokens read from the mark and the
	// prompt read whole take matmul kernels that round apart (nearTie).
	if diff > nearTie*scale || math.IsNaN(diff) {
		t.Errorf("the next prompt's logits are off by %.3g from a fresh session's (largest %.3g)", diff, scale)
	}
	t.Logf("%d marks in host memory; the next prompt: off by %.3g of the largest logit from a fresh session", host, diff/scale)
}

func TestGGMLATrimKeepsTheNextTurnsMark(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	old := trimSlack
	trimSlack = 3
	defer func() { trimSlack = old }()
	// The prompts part within markMinTokens (256): marked anyway (#173).
	defer qwen.SetMarkMinTokens(qwen.SetMarkMinTokens(0))
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32", false)
	b.PinAll()
	x := wantTokens(t, want)
	prompt := append(append([]int32{}, x[:4]...), 41, 42, 43, 44, 45, 46, 47)
	s := m.NewBatchSession()
	s.Generate(b, x[:6], 3, qwen.SampleParams{})
	s.Generate(b, prompt, 6, qwen.SampleParams{})
	if first := s.Caches[0].(*VisitCache).first; first <= len(prompt)-1-7 {
		t.Fatalf("the sliding layer dropped %d keys, want more than the mark's window lets", first)
	}
	again := append(append([]int32{}, prompt...), 90, 91)
	next := s.Prefill(b, again, nil)
	fresh := m.NewBatchSession().Prefill(b, again, nil)
	diff, scale := maxDiff(next, fresh)
	// 1.1% on Linux x86-64: the two tokens read from the mark and the
	// prompt read whole take matmul kernels that round apart (nearTie).
	if diff > nearTie*scale || math.IsNaN(diff) {
		t.Errorf("the next prompt's logits are off by %.3g from a fresh session's (largest %.3g)", diff, scale)
	}
	t.Logf("the next prompt: off by %.3g of the largest logit from a fresh session", diff/scale)
}
