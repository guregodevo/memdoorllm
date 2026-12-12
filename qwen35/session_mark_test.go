package qwen35

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/cpu"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// hybridSession is a two-layer session, one recurrent layer and one KV
// layer, on a fake forward that records what it was asked to prefill.
func hybridSession(b engine.Backend) (*qwen.Session, func() int, func()) {
	var forwarded [][2]int // offset, tokens of each Forward
	forward := func(b engine.Backend, _ engine.Tensor, n, offset int, caches []qwen.LayerCache) engine.Tensor {
		forwarded = append(forwarded, [2]int{offset, n})
		for _, c := range caches {
			switch c := c.(type) {
			case *LinearCache:
				if w := c.within; w > offset && w < offset+n {
					// A mark inside the rows, as the scan keeps it.
					at := []float32{float32(w)}
					c.Conv, c.State, c.steps = b.FromFloats(at, 1, 1, 1), b.FromFloats(at, 1, 1, 1), w
					c.Mark()
				}
				c.within = 0
				at := []float32{float32(offset + n)}
				c.Conv, c.State, c.steps = b.FromFloats(at, 1, 1, 1), b.FromFloats(at, 1, 1, 1), offset+n
			case *qwen.KVCache:
				kv := make([]float32, offset+n)
				c.K, c.V = b.FromFloats(kv, 1, 1, offset+n, 1), b.FromFloats(kv, 1, 1, offset+n, 1)
			}
		}
		return b.FromFloats([]float32{0, 1}, 1, 2)
	}
	s := &qwen.Session{NLayers: 2, Forward: forward, PrefillChunk: 4, NewCache: func(layer int) qwen.LayerCache {
		if layer == 0 {
			return &LinearCache{}
		}
		return &qwen.KVCache{}
	}}
	total := func() int {
		n := 0
		for _, f := range forwarded {
			n += f[1]
		}
		return n
	}
	return s, total, func() { forwarded = nil }
}

// A hybrid session's recurrent layer cannot be cut back to a prefix, so the
// second conversation sharing a system prompt with the first prefills from
// scratch; it marks where the two parted, and the third starts there.
func TestHybridSessionReturnsToTheMark(t *testing.T) {
	b := cpu.New()
	s, total, reset := hybridSession(b)
	system := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	conversation := func(turn ...int32) []int32 { return append(append([]int32(nil), system...), turn...) }
	step := func(name string, prompt []int32, wantForwarded int, wantMarks ...int) {
		t.Helper()
		reset()
		s.Prefill(b, prompt, nil)
		if total() != wantForwarded || fmt.Sprint(s.Marks()) != fmt.Sprint(wantMarks) {
			t.Fatalf("%s: %d tokens prefilled, marks %v; want %d and %v", name, total(), s.Marks(), wantForwarded, wantMarks)
		}
	}

	step("the first conversation prefills everything and marks nothing", conversation(101, 102, 103), 13)
	step("the second shares the system prompt but the recurrent state cannot return to it: everything again, a mark where they parted", conversation(201, 202), 12, 10)
	linear := s.Caches[0].(*LinearCache)
	if m, ok := linear.marks[10]; !ok || b.Floats(m.state)[0] != 10 {
		t.Fatalf("the recurrent layer keeps its state at the mark: %v", linear.marks)
	}
	step("the third starts at the mark", conversation(301), 1, 10)
	if linear.Len() != 11 || s.Caches[1].Len() != 11 {
		t.Fatalf("both layers hold the prompt: %d %d", linear.Len(), s.Caches[1].Len())
	}
	step("a turn that extends the prompt prefills the new token only", conversation(301, 302), 1, 10)
	step("a follow-up whose rendered reply differs from the generated one parts after the turn: back to the system prompt, a mark at the turn's end too", conversation(301, 303, 304), 3, 10, 11)
	step("a new conversation after that still returns to the system prompt", conversation(401), 1, 10)
	step("a prompt that parts before every mark drops them, prefills everything and marks the new parting", []int32{1, 2, 3, 99, 98}, 5, 3)
	step("a prompt sharing the mark exactly returns to it", conversation(501), 8, 3)
	step("a prompt sharing more than the mark returns to it and adds a mark where the two parted", conversation(601), 8, 3, 10)
	step("the next one starts at the new mark", conversation(701), 1, 3, 10)
}

// The marks stay few: the least recently returned to goes first.
func TestHybridSessionForgetsTheLeastUsedMark(t *testing.T) {
	b := cpu.New()
	s, _, reset := hybridSession(b)
	prefix := func(n int, tail ...int32) []int32 {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32(i + 1)
		}
		return append(ids, tail...)
	}
	// Marks nest: each is a prefix of the next. Two prompts parting at a
	// length make its mark; in rising order they make 2, 4, 6, 8.
	s.Prefill(b, prefix(10), nil)
	for _, at := range []int{2, 4, 6, 8} {
		reset()
		s.Prefill(b, prefix(at, 90), nil)
		reset()
		s.Prefill(b, prefix(at, 91), nil)
	}
	if fmt.Sprint(s.Marks()) != "[2 4 6 8]" {
		t.Fatalf("four marks: %v", s.Marks())
	}
	reset()
	s.Prefill(b, prefix(2, 80), nil) // returns to 2: drops the marks past it
	if fmt.Sprint(s.Marks()) != "[2]" {
		t.Fatalf("a return to 2 drops the marks past it: %v", s.Marks())
	}
	for _, at := range []int{4, 6, 8} {
		reset()
		s.Prefill(b, prefix(at, 70, 71), nil)
		reset()
		s.Prefill(b, prefix(at, 72, 73), nil)
	}
	// Marks 2 (used first), 4, 6, 8 (each used by its second prompt): a fifth
	// forgets 2, the least recently used.
	reset()
	s.Prefill(b, prefix(9, 60, 61), nil)
	reset()
	s.Prefill(b, prefix(9, 62), nil)
	if fmt.Sprint(s.Marks()) != "[4 6 8 9]" {
		t.Fatalf("a fifth mark forgets the least used: %v", s.Marks())
	}
	linear := s.Caches[0].(*LinearCache)
	if len(linear.marks) != 4 || len(linear.Tensors()) != 2+2*4 {
		t.Fatalf("the recurrent layer forgot it too: %d marks, %d tensors", len(linear.marks), len(linear.Tensors()))
	}
}

// The marks' tensors are in the cache's tensor list, so the sweeper keeps
// them; a truncation drops the marks past it, a reset drops them all.
func TestLinearCacheMarks(t *testing.T) {
	b := cpu.New()
	c := &LinearCache{}
	c.Mark()
	if len(c.marks) != 0 {
		t.Fatal("an empty cache marks nothing")
	}
	at := func(n int) {
		c.Conv, c.State, c.steps = b.FromFloats([]float32{float32(n)}, 1), b.FromFloats([]float32{float32(n)}, 1), n
	}
	at(4)
	c.Mark()
	at(7)
	c.Mark()
	at(9)
	if len(c.Tensors()) != 6 {
		t.Fatalf("live state and two marks are kept: %d tensors", len(c.Tensors()))
	}
	for n, want := range map[int]bool{0: true, 3: false, 4: true, 5: false, 7: true, 9: true, 12: true} {
		if c.CanTruncate(n) != want {
			t.Errorf("CanTruncate(%d) = %v", n, !want)
		}
	}
	c.Truncate(b, 4)
	if c.Len() != 4 || b.Floats(c.State)[0] != 4 || len(c.marks) != 1 {
		t.Fatalf("Truncate to a mark restores its state and drops the marks past it: len %d, %d marks", c.Len(), len(c.marks))
	}
	c.Forget(4)
	if len(c.marks) != 0 || len(c.Tensors()) != 2 {
		t.Fatal("a forgotten mark is gone")
	}
	c.Mark()
	c.Truncate(b, 0)
	if c.Len() != 0 || len(c.marks) != 0 || len(c.Tensors()) != 0 {
		t.Fatal("a reset drops the state and the marks")
	}
}

// An agent's next request replays the reply in the template's form, not as
// generated, and adds a tool result: it parts from the session where the
// reply began. Generate marks the prompt one token short of its end, so the
// next request prefills that token and what is new, not the conversation.
func TestHybridSessionReturnsToTheEndOfTheLastPrompt(t *testing.T) {
	b := cpu.New()
	s, total, reset := hybridSession(b)
	prompt := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	s.Generate(b, prompt, 2, qwen.SampleParams{})
	if fmt.Sprint(s.Marks()) != "[11]" {
		t.Fatalf("the prompt is marked one token short of its end: %v", s.Marks())
	}
	next := append(append([]int32(nil), prompt...), 55, 56, 57) // the reply as rendered, then a tool result
	reset()
	s.Prefill(b, next, nil)
	if got := total(); got != 4 {
		t.Fatalf("the next request prefilled %d tokens, want 4: the prompt's last token and the 3 new ones", got)
	}
	if linear := s.Caches[0].(*LinearCache); linear.Len() != len(next) {
		t.Fatalf("the recurrent layer holds the request: %d", linear.Len())
	}

	// A model with no recurrent layer returns to any length: no mark.
	kv := &qwen.Session{NLayers: 1, Forward: func(b engine.Backend, _ engine.Tensor, n, offset int, caches []qwen.LayerCache) engine.Tensor {
		c := caches[0].(*qwen.KVCache)
		c.K, c.V = b.FromFloats(make([]float32, offset+n), 1, 1, offset+n, 1), b.FromFloats(make([]float32, offset+n), 1, 1, offset+n, 1)
		return b.FromFloats([]float32{0, 1}, 1, 2)
	}, PrefillChunk: 4}
	kv.Generate(b, prompt, 2, qwen.SampleParams{})
	if len(kv.Marks()) != 0 {
		t.Fatalf("a KV-only session needs no mark: %v", kv.Marks())
	}
}

// The mark tests here run on prompts of a few tokens: below the default
// shortest prefix a recurrent cache is marked at (qwen.SetMarkMinTokens).
func init() { qwen.SetMarkMinTokens(0) }

// A PREFIX SHORTER THAN THE MARK MINIMUM IS READ AGAIN: no mark is kept
// where two prompts part after it, and none is brought back to, as for the
// chat template's first tokens every conversation shares; a longer one, a
// system prompt, is marked and returned to.
func TestAPrefixShorterThanTheMarkMinimumIsReadAgain(t *testing.T) {
	defer qwen.SetMarkMinTokens(qwen.SetMarkMinTokens(8))
	b := cpu.New()
	s, total, reset := hybridSession(b)
	system := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	conversation := func(turn ...int32) []int32 { return append(append([]int32(nil), system...), turn...) }
	step := func(name string, prompt []int32, wantForwarded int, wantMarks ...int) {
		t.Helper()
		reset()
		s.Prefill(b, prompt, nil)
		if total() != wantForwarded || fmt.Sprint(s.Marks()) != fmt.Sprint(wantMarks) {
			t.Fatalf("%s: %d tokens prefilled, marks %v; want %d and %v", name, total(), s.Marks(), wantForwarded, wantMarks)
		}
	}
	step("the first conversation prefills everything", conversation(101, 102, 103), 13)
	step("the second parts after the 10-token system prompt: everything again, a mark there", conversation(201, 202), 12, 10)
	step("the third returns to it", conversation(301), 1, 10)
	step("a prompt that parts after 3 tokens is read from the start, and keeps no mark there", []int32{1, 2, 3, 99, 98}, 5)
	step("the next that parts after 3 tokens is read from the start again", []int32{1, 2, 3, 77}, 4)
}

// A PROMPT SHORTER THAN THE MARK MINIMUM GETS NO END MARK: the next request
// could not return to it (a prefix that short is read again), so Generate
// does not keep the recurrent state there; a prompt of the minimum's length
// and more is marked one token short of its end, as before.
func TestAPromptShorterThanTheMarkMinimumGetsNoEndMark(t *testing.T) {
	defer qwen.SetMarkMinTokens(qwen.SetMarkMinTokens(8))
	b := cpu.New()
	short, total, reset := hybridSession(b)
	prompt := []int32{1, 2, 3, 4, 5, 6}
	short.Generate(b, prompt, 2, qwen.SampleParams{})
	if len(short.Marks()) != 0 {
		t.Fatalf("a 6-token prompt under a minimum of 8 is marked: %v", short.Marks())
	}
	next := append(append([]int32(nil), prompt...), 55, 56, 57)
	reset()
	short.Prefill(b, next, nil)
	if got := total(); got != len(next) {
		t.Fatalf("the next request prefilled %d tokens, want all %d: the short prompt is read again", got, len(next))
	}

	long, _, _ := hybridSession(b)
	long.Generate(b, []int32{1, 2, 3, 4, 5, 6, 7, 8, 9}, 2, qwen.SampleParams{})
	if fmt.Sprint(long.Marks()) != "[8]" {
		t.Fatalf("a 9-token prompt at a minimum of 8 is marked one token short of its end: %v", long.Marks())
	}
}

// A CONVERSATION KEEPS THE MARK AT ITS LAST PROMPT'S END, NOT THE ONES BEFORE.
//
// Three turns, each prompt the one before with its reply and a new
// question: after each the marks are the last prompt's end alone, and the
// mark where two conversations parted stays. The next turn that drops the
// reply as it was generated still starts from the last prompt's end.
func TestAConversationKeepsOneEndMark(t *testing.T) {
	was := qwen.SetOneEndMark(true)
	t.Cleanup(func() { qwen.SetOneEndMark(was) })
	b := cpu.New()
	s, total, reset := hybridSession(b)
	system := []int32{1, 2, 3, 4, 5, 6}
	// Two conversations that share the system prompt: a mark where they parted.
	s.Prefill(b, append(append([]int32(nil), system...), 20, 21), nil)
	prompt := append(append([]int32(nil), system...), 30, 31, 32, 33)
	s.Generate(b, prompt, 2, qwen.SampleParams{})
	if got := fmt.Sprint(s.Marks()); got != "[6 9]" {
		t.Fatalf("after the first turn the marks are %s, want [6 9]: where the conversations parted and the prompt's end", got)
	}
	for turn := 0; turn < 3; turn++ {
		prompt = append(append([]int32(nil), s.IDs...), 40, 41, 42) // the reply as generated, then a question
		s.Generate(b, prompt, 2, qwen.SampleParams{})
		if got, want := fmt.Sprint(s.Marks()), fmt.Sprint([]int{6, len(prompt) - 1}); got != want {
			t.Fatalf("turn %d: the marks are %s, want %s", turn+2, got, want)
		}
	}
	// The reply rendered another way: the request parts at the last prompt's end.
	next := append(append([]int32(nil), prompt...), 77, 78)
	reset()
	s.Prefill(b, next, nil)
	if got := total(); got != 3 {
		t.Fatalf("the next request prefilled %d tokens, want 3: the prompt's last token and the 2 new ones", got)
	}
}

// A PARTING POINT A FEW TOKENS PAST THE MARK GETS NO MARK OF ITS OWN.
//
// An agent's next request repeats the reply's first two tokens and parts
// from what the session holds: the session returns to the mark at the end
// of the last prompt. Without MEMDOORLLM_MARK_GAP_TOKENS the two tokens are
// a forward of their own that ends at a new mark; with a gap of 8 the
// request is read from the mark and nothing is marked where it parted. A
// request that parts 10 tokens past the mark is marked there.
func TestAPartingPointAFewTokensPastTheMarkGetsNoMarkOfItsOwn(t *testing.T) {
	prompt := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	reply := []int32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1} // the fake forward's token, 12 times
	near := append(append(append([]int32(nil), prompt...), reply[:2]...), 55, 56, 57, 58, 59, 60)
	far := append(append(append([]int32(nil), prompt...), reply[:9]...), 65, 66, 67)
	for _, tc := range []struct {
		name      string
		gap       string
		next      []int32
		wantMarks string
	}{
		{"no gap, parting 3 past the mark", "", near, "[11 14]"},
		{"a gap of 8, parting 3 past the mark", "8", near, "[11]"},
		{"a gap of 8, parting 10 past the mark", "8", far, "[11 21]"},
	} {
		t.Setenv("MEMDOORLLM_MARK_GAP_TOKENS", tc.gap)
		b := cpu.New()
		s, total, reset := hybridSession(b)
		got := s.Generate(b, prompt, len(reply), qwen.SampleParams{})
		if fmt.Sprint(got) != fmt.Sprint(reply) || fmt.Sprint(s.Marks()) != "[11]" {
			t.Fatalf("%s: the reply %v, the marks %v", tc.name, got, s.Marks())
		}
		reset()
		s.Prefill(b, tc.next, nil)
		if fmt.Sprint(s.Marks()) != tc.wantMarks {
			t.Errorf("%s: marks %v, want %s", tc.name, s.Marks(), tc.wantMarks)
		}
		if want := len(tc.next) - 11; total() != want {
			t.Errorf("%s: %d tokens read, want %d from the mark at 11", tc.name, total(), want)
		}
		if s.Reused != 11 {
			t.Errorf("%s: %d tokens reused, want 11", tc.name, s.Reused)
		}
	}
}
