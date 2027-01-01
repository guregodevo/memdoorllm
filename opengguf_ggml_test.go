//go:build ggml

package llm

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/deepseek41"
	"github.com/guregodevo/memdoorllm/gguf"
)

// ggufDir is a directory holding the tiny model name of deepseek41's
// fixtures as model.gguf and, beside it, a tokenizer of one word a token
// (t0, t1, ...) and a chat template that writes the messages' words.
func ggufDir(t *testing.T, name string, vocab int) string {
	t.Helper()
	dir := t.TempDir()
	raw, err := os.ReadFile("deepseek41/testdata/" + name + "/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	words := make([]string, vocab)
	for i := range words {
		words[i] = fmt.Sprintf("%q: %d", fmt.Sprintf("t%d", i), i)
	}
	tok := `{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
"pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null, "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
"model": {"type": "WordLevel", "vocab": {` + strings.Join(words, ", ") + `}, "unk_token": "t0"}}`
	cfg := `{"chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}"}`
	for f, body := range map[string][]byte{"model.gguf": raw, "tokenizer.json": []byte(tok), "tokenizer_config.json": []byte(cfg)} {
		if err := os.WriteFile(filepath.Join(dir, f), body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// hostReply is the n tokens the host pass picks one by one after prompt, as
// words, and the least a top token leads the next by.
func hostReply(t *testing.T, path string, prompt []int, n int) (string, float32) {
	t.Helper()
	set, err := gguf.OpenSet(path)
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	host, err := deepseek41.OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}
	host.HalfKeys = true
	cv := host.New()
	var logits []float32
	for _, id := range prompt {
		if logits, err = cv.Next(id); err != nil {
			t.Fatal(err)
		}
	}
	var want []string
	closest := float32(1e30)
	for len(want) < n {
		top, next := 0, float32(-1e30)
		for v, x := range logits {
			if x > logits[top] {
				top = v
			}
		}
		for v, x := range logits {
			if v != top && x > next {
				next = x
			}
		}
		closest = min(closest, logits[top]-next)
		want = append(want, fmt.Sprintf("t%d", top))
		if logits, err = cv.Next(top); err != nil {
			t.Fatal(err)
		}
	}
	return strings.Join(want, " "), closest
}

// wordsOf is prompt as the tokenizer's words.
func wordsOf(prompt []int) string {
	var words []string
	for _, id := range prompt {
		words = append(words, fmt.Sprintf("t%d", id))
	}
	return strings.Join(words, " ")
}

// A SERVER OPENS A GGUF AND ITS REPLY IS THE MODEL'S (#560 step 3, on the
// tiny model): the engine opens DeepSeek V4.1's tiny model with compressed
// rows from its GGUF, the tokenizer and the chat template beside it, with no
// self-check, and its greedy reply to a prompt is the tokens the host pass
// (held to llama.cpp's logits, deepseek41/pass_test.go) picks one by one.
func TestAServerOpensAGGUFAndRepliesAsTheHostPass(t *testing.T) {
	t.Setenv("MEMDOORLLM_BACKEND", "ggml")
	t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
	const vocab, n = 40, 24
	dir := ggufDir(t, "rows", vocab)
	path := filepath.Join(dir, "model.gguf")
	e, err := Open(dir) // the directory an installed model is: its one build
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if e.ModelDir() != path {
		t.Errorf("opened %s, want the directory's build %s", e.ModelDir(), path)
	}
	prompt := []int{3, 17, 8, 29, 11}
	got := strings.Join(strings.Fields(e.Chat([]Message{{Role: "user", Content: wordsOf(prompt)}}, Options{MaxTokens: n, RepeatPenalty: 1, IgnoreStops: true})), " ")
	want, closest := hostReply(t, path, prompt, n)
	t.Logf("the reply: %s", got)
	t.Logf("the host pass's, its closest top token ahead by %.3g: %s", closest, want)
	if got != want {
		t.Errorf("the server's reply is not the host pass's greedy tokens")
	}
}

// SEVERAL REPLIES DECODED TOGETHER ARE EACH THE MODEL'S (#560 step 4, on the
// tiny model): three requests of other lengths begun at once on a server of
// three streams step together, and each reply is the host pass's for its
// prompt.
func TestAServerOfAGGUFDecodesRepliesTogether(t *testing.T) {
	t.Setenv("MEMDOORLLM_BACKEND", "ggml")
	t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_PARALLEL", "3") // as set: a device's default is not counted over it
	was := parallel
	parallel = 3
	t.Cleanup(func() { parallel = was })
	const vocab, n = 40, 24
	path := filepath.Join(ggufDir(t, "rows", vocab), "model.gguf")
	e, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if e.Slots() != 3 {
		t.Fatalf("%d streams, want 3", e.Slots())
	}
	prompts := [][]int{{3, 17, 8, 29, 11}, {5, 1}, {22, 9, 30, 4, 4, 16, 2, 35}}
	var reqs []ChatRequest
	for _, p := range prompts {
		reqs = append(reqs, ChatRequest{Msgs: []Message{{Role: "user", Content: wordsOf(p)}}, Opts: Options{MaxTokens: n, RepeatPenalty: 1, IgnoreStops: true}})
	}
	rs, errs := e.BeginChats(reqs)
	for i, err := range errs {
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
	}
	together := 0
	for steps := 0; ; steps++ {
		var live []Reply
		for _, r := range rs {
			if !r.Done() {
				live = append(live, r)
			}
		}
		if len(live) == 0 {
			break
		}
		if steps > 10*n {
			t.Fatal("the replies do not end")
		}
		if len(live) == len(rs) {
			together++
		}
		e.StepChats(live)
	}
	for i, r := range rs {
		got := strings.Join(strings.Fields(e.FinishChat(r)), " ")
		want, closest := hostReply(t, path, prompts[i], n)
		if got != want {
			t.Errorf("reply %d (its closest top token ahead by %.3g):\n got  %s\n want %s", i, closest, got, want)
		}
	}
	t.Logf("%d steps of the three replies together", together)
	if together < n/2 {
		t.Errorf("%d steps held all three replies, of %d tokens each", together, n)
	}
}

// THE SAME REQUEST ASKED AGAIN GETS THE SAME REPLY, AND READS ITS PROMPT
// ONCE, with the step recorded (as on a card) and not: the caches are cut
// back to the prefix the new prompt shares, where they lie
// (engine.CacheCutter), and a lone conversation's step on compressed rows
// is not replayed. Before, the second reply parted from the first at its
// second token: the cut was a view of the longer cache's memory, freed
// with it at the next sweep. With MEMDOORLLM_GGML_REPLAY=cpu the first
// parted from the host pass at its third. Both seen first on the real
// build (two RTX PRO 6000, 2027-01-01), where the prompt was then read
// again from its start: 7 s for 10,000 tokens, llama.cpp 0.04 s.
func TestAServerOfAGGUFAnswersARepeatedRequestTheSame(t *testing.T) {
	// The rows, the lookup's tail and tokens, the window: each kind of cache
	// the real build holds.
	for _, c := range []struct{ name, replay string }{{"rows", ""}, {"rows", "cpu"}, {"lookup", ""}, {"lookup", "cpu"}, {"window", ""}, {"window", "cpu"}} {
		name, replay := c.name, c.replay
		t.Setenv("MEMDOORLLM_BACKEND", "ggml")
		t.Setenv("MEMDOORLLM_JIT_CACHE", t.TempDir())
		t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
		const vocab, n = 40, 24
		dir := ggufDir(t, name, vocab)
		e, err := Open(dir)
		if err != nil {
			t.Fatal(err)
		}
		reused := -1
		ask := func(prompt []int) string {
			return strings.Join(strings.Fields(e.Chat([]Message{{Role: "user", Content: wordsOf(prompt)}}, Options{MaxTokens: n, RepeatPenalty: 1, IgnoreStops: true, OnReused: func(k int) { reused = k }})), " ")
		}
		prompt, other := []int{3, 17, 8, 29, 11}, []int{3, 17, 8, 2, 30, 7}
		want, _ := hostReply(t, filepath.Join(dir, "model.gguf"), prompt, n)
		wantOther, _ := hostReply(t, filepath.Join(dir, "model.gguf"), other, n)
		for i, c := range []struct {
			prompt []int
			want   string
		}{{prompt, want}, {prompt, want}, {other, wantOther}, {prompt, want}} {
			if got := ask(c.prompt); got != c.want {
				t.Errorf("%s, replay %q, request %d: %s, want the host pass's %s", name, replay, i+1, got, c.want)
			}
			t.Logf("%s, replay %q, request %d reused %d tokens", name, replay, i+1, reused)
			// All but the last token, which is read for its logits.
			if i == 1 && reused < len(prompt)-1 {
				t.Errorf("%s, replay %q: the request asked again reused %d tokens of its prompt, want %d or more", name, replay, reused, len(prompt)-1)
			}
		}
		e.Close()
	}
}
