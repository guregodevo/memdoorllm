//go:build ggml

package inkling2

import (
	"fmt"
	"testing"

	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
)

// PROMPTS OF SEVERAL CONVERSATIONS IN ONE FORWARD ARE EACH ALONE.
//
// Three conversations' prompts of the same length read in one forward
// (hiddenRows, n tokens a row) give each prompt's logits as it read alone
// gives them, and leave caches from which the next token of each is the
// next token alone.
func TestGGMLPromptsOfSeveralConversationsInOneForwardAreEachAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	const n = 12
	prompts := [][]int32{promptOf(n, 7), promptOf(n, 8), promptOf(n, 9)}
	B := len(prompts)
	var ids []int32
	alone := make([][]float32, B)
	aloneCaches := make([][]qwen.LayerCache, B)
	for j, p := range prompts {
		ids = append(ids, p...)
		aloneCaches[j] = m.newCaches()
		alone[j] = b.Floats(m.logits(m.hidden(b.FromInt32(p, n), n, 0, aloneCaches[j], nil)))
	}
	caches := make([][]qwen.LayerCache, B)
	pos := make([]int, B)
	for j := range caches {
		caches[j] = m.newCaches()
	}
	together := b.Floats(m.logits(m.hiddenRows(b.FromInt32(ids, B*n), B*n, pos, caches, nil)))
	V := len(alone[0]) / n
	for j := range prompts {
		if d, scale := maxDiff(together[j*n*V:(j+1)*n*V], alone[j]); d > 1e-4*scale {
			t.Errorf("conversation %d's prompt in one forward with the others: logits %g off (largest %g)", j, d, scale)
		}
	}
	for j := range prompts {
		next := []int32{int32(3 + j)}
		got := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, n, caches[j]))
		want := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, n, aloneCaches[j]))
		if d, scale := maxDiff(got, want); d > 1e-4*scale {
			t.Errorf("conversation %d's next token on the caches the forward of all left: logits %g off (largest %g)", j, d, scale)
		}
	}
}

// PROMPTS OF DIFFERENT LENGTHS READ IN ONE FORWARD ARE EACH ALONE.
//
// Three conversations' prompts of 12, 7 and 10 tokens read together
// (PrefillRows: padded at their ends to 12): each conversation's caches
// hold its own tokens, and the next token on them is the next token after
// the prompt read alone, past the sliding window of 8 and within it.
func TestGGMLPromptsOfDifferentLengthsInOneForwardAreEachAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	prompts := [][]int32{promptOf(12, 7), promptOf(7, 8), promptOf(10, 9)}
	caches := make([][]qwen.LayerCache, len(prompts))
	for j := range caches {
		caches[j] = m.newCaches()
	}
	if !m.PrefillRows(b, caches, prompts) {
		t.Fatal("the prompts were not read together")
	}
	for j, p := range prompts {
		if got := caches[j][0].Len(); got != len(p) {
			t.Errorf("conversation %d's caches hold %d tokens, want %d", j, got, len(p))
		}
		alone := m.newCaches()
		b.Floats(m.forwardCachedT(b, b.FromInt32(p, len(p)), len(p), 0, alone))
		next := []int32{int32(3 + j)}
		got := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, len(p), caches[j]))
		want := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, len(p), alone))
		if d, scale := maxDiff(got, want); d > 1e-4*scale {
			t.Errorf("conversation %d (%d tokens): the next token's logits %g off (largest %g)", j, len(p), d, scale)
		}
	}
}

// REPLIES BEGUN TOGETHER ARE THE REPLIES BEGUN ONE AT A TIME.
//
// Three conversations begun in one forward (qwen.BeginLateRows: each
// prompt but its last token read together, of 12, 7 and 10 tokens) and
// decoded together on fixed rows give each the reply they give begun one
// at a time (BeginLate) and decoded the same way. Not against a session
// alone: on fixed rows the 7-token prompt's reply differs from it at its
// 13th token whichever way it began (#253).
func TestGGMLRepliesBegunTogetherAreTheRepliesBegunOneAtATime(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	t.Setenv("MEMDOORLLM_INKLING_ROWS", "1")
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	prompts := [][]int32{promptOf(12, 7), promptOf(7, 8), promptOf(10, 9)}
	nGen := []int{9, 14, 11}
	decode := func(together bool) [][]int32 {
		sessions := []*qwen.Session{m.NewBatchSession(), m.NewBatchSession(), m.NewBatchSession()}
		gens := make([]*qwen.Gen, len(prompts))
		if together {
			if gens = qwen.BeginLateRows(b, m, sessions, prompts, nGen, make([]qwen.SampleParams, len(prompts))); gens == nil {
				t.Fatal("the replies were not begun together")
			}
		} else {
			for j := range gens {
				gens[j] = sessions[j].BeginLate(b, prompts[j], nGen[j], qwen.SampleParams{})
			}
		}
		d := m.NewBatchDecoder()
		replies := make([][]int32, len(gens))
		for left := len(gens); left > 0; {
			qwen.StepRows(b, d, sessions, gens)
			for j, g := range gens {
				if g != nil && g.Done() {
					replies[j], gens[j] = g.Finish(), nil
					left--
				}
			}
		}
		d.Settle()
		qwen.Release(b, sessions)
		return replies
	}
	got, want := decode(true), decode(false)
	for j := range prompts {
		if fmt.Sprint(got[j]) != fmt.Sprint(want[j]) {
			t.Errorf("reply %d (%d tokens of prompt): begun together %v\nbegun one at a time %v", j, len(prompts[j]), got[j], want[j])
		}
	}
}

// CONVERSATIONS THAT GO ON ARE READ TOGETHER AS EACH ALONE.
//
// Three conversations that hold 9, 12 and 5 tokens read 6 tokens more each
// in one forward (hiddenRows at each one's own position, on its own
// caches): the logits of each are those of the 6 tokens read alone, and the
// next token on the caches left is the next token alone.
func TestGGMLConversationsThatGoOnAreReadTogetherAsEachAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	const n = 6
	heads := [][]int32{promptOf(9, 7), promptOf(12, 8), promptOf(5, 9)}
	more := [][]int32{promptOf(n, 4), promptOf(n, 5), promptOf(n, 6)}
	B := len(heads)
	caches, aloneCaches := make([][]qwen.LayerCache, B), make([][]qwen.LayerCache, B)
	alone := make([][]float32, B)
	pos := make([]int, B)
	var ids []int32
	for j, h := range heads {
		caches[j], aloneCaches[j] = m.newCaches(), m.newCaches()
		b.Floats(m.forwardCachedT(b, b.FromInt32(h, len(h)), len(h), 0, caches[j]))
		b.Floats(m.forwardCachedT(b, b.FromInt32(h, len(h)), len(h), 0, aloneCaches[j]))
		alone[j] = b.Floats(m.logits(m.hidden(b.FromInt32(more[j], n), n, len(h), aloneCaches[j], nil)))
		pos[j] = len(h)
		ids = append(ids, more[j]...)
	}
	together := b.Floats(m.logits(m.hiddenRows(b.FromInt32(ids, B*n), B*n, pos, caches, nil)))
	V := len(alone[0]) / n
	for j := range heads {
		if d, scale := maxDiff(together[j*n*V:(j+1)*n*V], alone[j]); d > 1e-4*scale {
			t.Errorf("conversation %d read on with the others: logits %g off (largest %g)", j, d, scale)
		}
		if got, want := caches[j][0].Len(), len(heads[j])+n; got != want {
			t.Errorf("conversation %d's caches hold %d tokens, want %d", j, got, want)
		}
		next := []int32{int32(3 + j)}
		got := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, pos[j]+n, caches[j]))
		want := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, pos[j]+n, aloneCaches[j]))
		if d, scale := maxDiff(got, want); d > 1e-4*scale {
			t.Errorf("conversation %d's next token: logits %g off (largest %g)", j, d, scale)
		}
	}
}

// CONVERSATIONS THAT GO ON BY DIFFERENT LENGTHS ARE READ TOGETHER AS EACH
// ALONE.
//
// Three conversations that hold 9, 12 and 5 tokens, the second past the
// sliding window of 8, read 6, 3 and 5 tokens more in one forward
// (PrefillRows: padded at their ends to 6): each one's caches hold its own
// tokens and the next token on them is the next token alone.
func TestGGMLConversationsThatGoOnByDifferentLengthsAreEachAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REL_F32", "1")
	b := ggml.New()
	defer b.Close()
	m, _ := loadTiny(t, b, "f32", false)
	b.PinAll()
	heads := [][]int32{promptOf(9, 7), promptOf(12, 8), promptOf(5, 9)}
	more := [][]int32{promptOf(6, 4), promptOf(3, 5), promptOf(5, 6)}
	caches := make([][]qwen.LayerCache, len(heads))
	for j, h := range heads {
		caches[j] = m.newCaches()
		b.Floats(m.forwardCachedT(b, b.FromInt32(h, len(h)), len(h), 0, caches[j]))
	}
	if !m.PrefillRows(b, caches, more) {
		t.Fatal("the conversations were not read on together")
	}
	for j, h := range heads {
		all := append(append([]int32{}, h...), more[j]...)
		if got := caches[j][0].Len(); got != len(all) {
			t.Errorf("conversation %d's caches hold %d tokens, want %d", j, got, len(all))
		}
		alone := m.newCaches()
		b.Floats(m.forwardCachedT(b, b.FromInt32(h, len(h)), len(h), 0, alone))
		b.Floats(m.forwardCachedT(b, b.FromInt32(more[j], len(more[j])), len(more[j]), len(h), alone))
		for step := range 3 {
			next := []int32{int32(3 + j + step)}
			got := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, len(all)+step, caches[j]))
			want := b.Floats(m.forwardCachedT(b, b.FromInt32(next, 1), 1, len(all)+step, alone))
			if d, scale := maxDiff(got, want); d > 1e-4*scale {
				t.Errorf("conversation %d (%d tokens more), token %d after: logits %g off (largest %g)", j, len(more[j]), step, d, scale)
			}
		}
	}
}
