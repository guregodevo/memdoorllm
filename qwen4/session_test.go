//go:build darwin && arm64 && cgo

package qwen4

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/mlxc"
	"github.com/guregodevo/memdoorllm/qwen"
)

// A SESSION THAT RETURNS TO A SHARED PREFIX GIVES THE LOGITS OF A NEW ONE.
//
// A server's session reads each prompt after the last one: it keeps the
// prefix they share when its caches can return to it (the attention's keys,
// values and indexer keys to any length; the delta nets' states and the
// n-gram embedding's rows and tokens to a mark only), and reads the rest.
// Each prompt of a run of conversations (a shared system prompt, a turn that
// extends, one that parts mid-turn, one that shares nothing) must give the
// next token's logits a new session gives.
func TestASessionThatReturnsToASharedPrefixGivesTheLogitsOfANewOne(t *testing.T) {
	b := mlxc.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll() // the weights, as the engine does at the load: a session sweeps the rest
	ids := wantInts(t, want, "tokens")
	system := ids[:24]
	turn := func(prefix []int32, toks ...int32) []int32 { return append(append([]int32(nil), prefix...), toks...) }
	a := turn(system, 5, 9, 33, 70, 12, 41)
	prompts := [][]int32{
		a,
		turn(system, 61, 17, 2, 90),
		turn(system, 88, 3, 54),
		turn(turn(system, 88, 3, 54), 7, 19, 101, 45, 23),
		turn(turn(system, 88, 3, 54), 7, 19, 66),
		turn(ids[:30], 14),
		turn(ids[30:48]),
		a,
	}
	// Marks for prefixes this short, which a server reads again.
	old := qwen.SetMarkMinTokens(4)
	t.Cleanup(func() { qwen.SetMarkMinTokens(old) })
	s := m.NewSession()
	for i, p := range prompts {
		got := s.Prefill(b, p, nil)
		alone := m.NewSession().Prefill(b, p, nil)
		d, scale := maxDiff(got, alone)
		t.Logf("prompt %d (%d tokens): off by %.3g of %.3g; marks %v", i, len(p), d, scale, s.Marks())
		if d > 2e-4*scale {
			t.Errorf("prompt %d: off by %.3g from a new session's logits (largest value %.3g)", i, d, scale)
		}
	}
}

// A PROMPT IS ONE FORWARD, ITS END MARK KEPT INSIDE IT.
//
// A reply's prompt is marked one token short of its end, so that the same
// prompt asked again reads one token. With MEMDOORLLM_PASS_MARK (a default
// on CUDA) the mark is kept inside the forward that runs past it, by every
// cache: the delta nets and the n-gram embedding's rows split their scan
// there, the keys and the token history are cut to any length. The prompt
// must then be one forward, where it was one and a second for its last
// token (22 ms of a 1,149-token prompt's 155 on an RTX 5090), and a prompt
// that returns to the mark must get a new session's logits.
func TestAPromptIsOneForwardItsEndMarkKeptInsideIt(t *testing.T) {
	b := mlxc.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	oldMin := qwen.SetMarkMinTokens(4)
	t.Cleanup(func() { qwen.SetMarkMinTokens(oldMin) })
	prompt := ids[:30]
	next := append(append([]int32(nil), prompt[:29]...), prompt[29]+1, 5) // parts from the prompt at its last token
	for _, within := range []bool{false, true} {
		oldPass := qwen.SetPassMark(within)
		s := m.NewSession()
		s.PrefillChunk = 64 // the tiny model's experts are read from the file, a token a forward
		forwards := 0
		forward := s.Forward
		s.Forward = func(b engine.Backend, ids engine.Tensor, n, offset int, caches []qwen.LayerCache) engine.Tensor {
			forwards++
			return forward(b, ids, n, offset, caches)
		}
		g := s.Begin(b, prompt, 1, qwen.SampleParams{})
		if g == nil {
			t.Fatal("no reply began")
		}
		g.Finish()
		if want := map[bool]int{false: 2, true: 1}[within]; forwards != want {
			t.Errorf("mark within %v: the prompt took %d forwards, want %d; marks %v", within, forwards, want, s.Marks())
		}
		forwards = 0
		got := s.Prefill(b, next, nil)
		if forwards != 1 || s.Reused != 29 {
			t.Errorf("mark within %v: the next prompt reused %d tokens in %d forwards, want 29 and 1; marks %v", within, s.Reused, forwards, s.Marks())
		}
		fresh := m.NewSession()
		fresh.PrefillChunk = 64
		d, scale := maxDiff(got, fresh.Prefill(b, next, nil))
		t.Logf("mark within %v: off by %.3g of %.3g", within, d, scale)
		if d > 2e-4*scale {
			t.Errorf("mark within %v: off by %.3g from a new session's logits (largest value %.3g)", within, d, scale)
		}
		qwen.SetPassMark(oldPass)
	}
}

// REPLIES DECODED TOGETHER ARE THE REPLIES DECODED ALONE.
//
// Three conversations of 5, 3 and 8 tokens decode 6 tokens in one batched
// step a token (qwen35.BatchDecoder on Model.ForwardBatchT): the mixers, the
// experts and the n-gram embedding once over the three rows, each row's
// tokens hashed with its own before them, its convolution rows, its
// delta net states and its keys its own. One leaves after 3 steps. Each
// reply must be the one its conversation decodes alone. Then 12 tokens,
// which take the longest past the indexer's budget of 16 tokens: from there
// each row is computed on its own, and the replies are still the same.
func TestRepliesDecodedTogetherAreTheRepliesAlone(t *testing.T) {
	for _, c := range []struct {
		name           string
		steps, leaveAt int
	}{{"under the budget", 6, 3}, {"past the budget", 12, -1}} {
		t.Run(c.name, func(t *testing.T) {
			b := mlxc.New()
			t.Cleanup(b.Close)
			m, want := loadTiny(t, b, "f32")
			b.PinAll()
			checkRepliesTogether(t, b, m, wantInts(t, want, "tokens"), c.steps, c.leaveAt, 1e-4)
		})
	}
}

// A TOKEN'S CACHE BYTES COME FROM THE CONFIG.
//
// The tiny model has 2 full attention layers of 8, 2 key heads of 16 and an
// indexer key of 16: (2*2*16 + 2*16) * 2 bytes a layer, 384 a token.
// Qwen4-35B-A3B's 10 layers of 2 heads of 256 with a key of 128 would be
// 25,600.
func TestATokensCacheBytesComeFromTheConfig(t *testing.T) {
	cfg, err := LoadConfig("testdata/tiny-f32")
	if err != nil {
		t.Fatal(err)
	}
	full := 0
	for i := 0; i < cfg.Base.Layers; i++ {
		if !cfg.IsLinear(i) {
			full++
		}
	}
	want := int64(full) * int64(2*cfg.Base.NKVHeads*cfg.Base.HeadDim+2*cfg.IdxDim) * 2
	if got := cfg.CacheBytesPerToken(); got != want || got <= 0 {
		t.Fatalf("%d bytes a token, want %d (%d full attention layers, %d key heads of %d, indexer key %d)", got, want, full, cfg.Base.NKVHeads, cfg.Base.HeadDim, cfg.IdxDim)
	}
}

// A TABLE'S ROW READ FROM ITS MAPPING IS THE ROW READ FROM THE FILE.
//
// The n-gram tables' rows are read where they lie in a mapping of the
// checkpoint (safetensors.File.Map), a system call a row where the file
// cannot be mapped. Every row of every table of the tiny model must hold
// the same values either way.
func TestATablesRowFromItsMappingIsTheRowFromTheFile(t *testing.T) {
	b := mlxc.New()
	t.Cleanup(b.Close)
	m, _ := loadTiny(t, b, "f32")
	var p *PLE
	for _, l := range m.Layers {
		if l.PLE != nil {
			p = l.PLE
		}
	}
	if p == nil || len(p.tables) == 0 {
		t.Fatal("the tiny model has no n-gram tables")
	}
	for _, tb := range p.tables {
		if tb.w == nil {
			t.Fatalf("%s is not mapped", tb.name)
		}
		read := tb
		read.w, read.s, read.b = nil, nil, nil
		got, want := make([]float32, tb.dim), make([]float32, tb.dim)
		for r := 0; r < tb.rows; r++ {
			if err := tb.row(p.st, r, got); err != nil {
				t.Fatal(err)
			}
			if err := read.row(p.st, r, want); err != nil {
				t.Fatal(err)
			}
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("%s row %d value %d: %g from the mapping, %g from the file", tb.name, r, i, got[i], want[i])
				}
			}
		}
		if err := tb.row(p.st, tb.rows, got); err == nil {
			t.Errorf("%s: a row past the table was read", tb.name)
		}
	}
}

// PROMPTS READ TOGETHER ARE THE PROMPTS READ ALONE.
//
// A server begins the requests waiting in one forward (Model.PrefillRows,
// qwen.BeginLateRows): every prompt's tokens end to end, the mixers, the
// projections and the experts once over them, each conversation's
// recurrence, attention and n-gram rows on its own caches. Each
// conversation, one of them going on after tokens its caches held, must
// have the next token's logits its prompt read alone gives. On the f32
// model: in bf16 a matmul of more than 16 rows rounds as one of fewer does
// not, which the tiny model's near ties grow (one prompt of 17 tokens read
// in one pass is 0.03 of the largest logit from the same prompt in chunks
// of 4, of 28 tokens 0.36), and the 35 rows read together here pass 16.
func TestPromptsReadTogetherAreThePromptsReadAlone(t *testing.T) {
	b := mlxc.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	checkPromptsTogether(t, b, m, wantInts(t, want, "tokens"), 1e-4)
}
