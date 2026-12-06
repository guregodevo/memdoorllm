package qwen

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
)

// forkCache is a cache of n tokens that can return to its marks and start
// another cache from one (Forker), unless it refuses.
type forkCache struct {
	n      int
	marks  map[int]bool
	refuse bool
}

func (c *forkCache) Len() int                     { return c.n }
func (c *forkCache) CanTruncate(n int) bool       { return n == 0 || n >= c.n || c.marks[n] }
func (c *forkCache) Truncate(engine.Backend, int) {}
func (c *forkCache) Mark()                        {}
func (c *forkCache) Forget(int)                   {}
func (c *forkCache) Tensors() []engine.Tensor     { return nil }
func (c *forkCache) Fork(_ engine.Backend, n int) (LayerCache, bool) {
	if c.refuse || !c.marks[n] {
		return nil, false
	}
	return &forkCache{n: n, marks: map[int]bool{n: true}}, true
}

func seq32(from, n int) []int32 {
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(from + i)
	}
	return ids
}

// A conversation marked where its system prompt ends gives another one its
// first tokens: the tokens, a cache of each layer at that length, and the
// mark, so the next conversation can start from the new one. The source
// keeps everything; its mark counts as used.
func TestAConversationStartsFromTheSystemPromptAnotherRead(t *testing.T) {
	was := SetMarkMinTokens(256)
	defer SetMarkMinTokens(was)
	src := &Session{IDs: seq32(0, 1000), uses: 5,
		Caches: []LayerCache{&forkCache{n: 1000, marks: map[int]bool{300: true, 999: true}}, &forkCache{n: 1000, marks: map[int]bool{300: true, 999: true}}},
		marks:  []sessionMark{{at: 300, used: 1}, {at: 999, used: 5}}}
	for n, want := range map[int]int{299: 0, 300: 300, 650: 300, 999: 999, 100: 0} {
		if got := src.MarkAtOrBelow(n); got != want {
			t.Errorf("MarkAtOrBelow(%d) = %d, want %d", n, got, want)
		}
	}
	dst := &Session{IDs: seq32(5000, 40), Caches: []LayerCache{&forkCache{n: 40}, &forkCache{n: 40}}}
	if !dst.ForkFrom(nil, src, src.IDs[:300]) {
		t.Fatal("the fork at a mark failed")
	}
	if len(dst.IDs) != 300 || dst.IDs[299] != 299 || cachedLen(dst.Caches) != 300 || dst.MarkAtOrBelow(300) != 300 {
		t.Errorf("the new conversation: %d tokens, caches of %d, marked at %d; want 300 each", len(dst.IDs), cachedLen(dst.Caches), dst.MarkAtOrBelow(300))
	}
	if len(src.IDs) != 1000 || cachedLen(src.Caches) != 1000 || src.marks[0].used != 6 {
		t.Errorf("the source: %d tokens, caches of %d, its mark used at %d; want 1000, 1000, 6", len(src.IDs), cachedLen(src.Caches), src.marks[0].used)
	}
	// A cache that cannot: nothing changes.
	src.Caches[1].(*forkCache).refuse = true
	keep := &Session{IDs: seq32(7000, 40), Caches: []LayerCache{&forkCache{n: 40}, &forkCache{n: 40}}}
	if keep.ForkFrom(nil, src, src.IDs[:300]) || len(keep.IDs) != 40 || cachedLen(keep.Caches) != 40 {
		t.Errorf("a fork a cache refused changed the session: %d tokens, caches of %d", len(keep.IDs), cachedLen(keep.Caches))
	}
	// A parked conversation gives nothing.
	src.Caches[1].(*forkCache).refuse = false
	src.parked = true
	if src.MarkAtOrBelow(300) != 0 || keep.ForkFrom(nil, src, src.IDs[:300]) {
		t.Error("a parked conversation was forked")
	}
}
