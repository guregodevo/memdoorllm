package llm

import (
	"math/rand"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/chat"
)

// AN INKLING REPLY STREAMED IS THE REPLY READ WHOLE.
//
// Runs of messages (thinking, text, calls, a header, tokens before any mark
// and after a message ends), and calls whole and cut: after every token,
// inklingTail gives chat.InklingReply's reply and thinking. With a decode
// whose text of tokens is the texts of its parts the two are equal at every
// token; with characters over two tokens and a dropped first space, the
// stream is the start of the reply at every token: it holds a character
// back until it is whole.
func TestAnInklingReplyStreamedIsTheReplyReadWhole(t *testing.T) {
	m := chat.InklingMarks{Model: 100, Thinking: 101, Text: 102, Call: 103, End: 104}
	words := []string{" the", " light", "house", " keeper", "\n", " é", " {\"name\":\"bash\",\"args\":{\"cmd\":\"ls\"}}", "{", "\"name\":\"read\"}", " sea", "assistant", "\xe6", "\xb5\xb7", "."}
	concat := func(ids []int32) string {
		var b strings.Builder
		for _, id := range ids {
			if int(id) < len(words) {
				b.WriteString(words[id])
			}
		}
		return strings.ToValidUTF8(b.String(), "�")
	}
	whole := len(words) - 3 // the words before the two halves of 海
	for _, c := range []struct {
		name   string
		decode func([]int32) string
		words  int
	}{
		{"concatenative", concat, whole},
		{"split characters, a dropped first space", func(ids []int32) string { return strings.TrimPrefix(concat(ids), " ") }, len(words)},
	} {
		name, decode := c.name, c.decode
		for seed := int64(0); seed < 200; seed++ {
			r := rand.New(rand.NewSource(seed))
			var ids []int32
			for len(ids) < 120 {
				switch r.Intn(5) {
				case 0: // a message: its header, its kind, its body, maybe its end
					ids = append(ids, m.Model, 10)
					ids = append(ids, []int32{m.Thinking, m.Text, m.Call}[r.Intn(3)])
					for n := r.Intn(12); n > 0; n-- {
						ids = append(ids, int32(r.Intn(c.words)))
					}
					if r.Intn(4) > 0 {
						ids = append(ids, m.End)
					}
				default:
					ids = append(ids, int32(r.Intn(c.words)))
				}
			}
			tail := newInklingTail(m, decode)
			var got, gotThink string
			for i, id := range ids {
				got, gotThink = tail.add(id)
				want, wantThink := chat.InklingReply(ids[:i+1], m, decode)
				if name == "concatenative" && (got != want || gotThink != wantThink) {
					t.Fatalf("seed %d, after %d tokens: streamed %q / %q, read whole %q / %q", seed, i+1, got, gotThink, want, wantThink)
				}
				if !strings.HasPrefix(want, got) || !strings.HasPrefix(wantThink, gotThink) {
					t.Fatalf("%s seed %d, after %d tokens: the stream %q / %q is not the start of the reply %q / %q", name, seed, i+1, got, gotThink, want, wantThink)
				}
			}
		}
	}
}

// A long reply streamed reads each token's few tokens, not the reply: one
// message of 2,000 tokens, no decode longer than a few.
func TestALongInklingReplyIsReadAtItsTail(t *testing.T) {
	m := chat.InklingMarks{Model: 100, Thinking: 101, Text: 102, Call: 103, End: 104}
	longest := 0
	tail := newInklingTail(m, func(part []int32) string {
		longest = max(longest, len(part))
		return strings.Repeat("x", len(part))
	})
	tail.add(m.Model)
	tail.add(m.Thinking)
	for i := 0; i < 2000; i++ {
		tail.add(7)
	}
	if longest > 12 {
		t.Errorf("one decode read %d tokens of a 2,000-token message", longest)
	}
}
