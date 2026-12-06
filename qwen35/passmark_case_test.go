package qwen35

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

// passMarkTurns is a conversation's first turn, then a second prompt that
// parts from it one token short of the first prompt's end, as on sets
// MEMDOORLLM_PASS_MARK: how many forwards read the first prompt, the second
// prompt's tokens forwarded, the reply, the second prompt's logits, the
// first prompt's and the session's marks. chunk, when not 0, is the
// session's prefill chunk.
func passMarkTurns(b engine.Backend, m *Model, n int, on bool, chunk int) (forwards, second int, reply []int32, logits, firstLogits []float32, marks string) {
	defer qwen.SetPassMark(qwen.SetPassMark(on))
	first := make([]int32, n)
	for i := range first {
		first[i] = int32(1000 + (i*37)%5000)
	}
	next := append(append([]int32{}, first[:n-1]...), 9707, 11, 1879)
	s := m.NewSession()
	s.PrefillChunk = chunk
	f := s.Forward
	var tokens []int
	s.Forward = func(b engine.Backend, x engine.Tensor, k, offset int, caches []qwen.LayerCache) engine.Tensor {
		if offset < n {
			forwards++ // a forward of the first prompt's rows; the reply's steps come after
		}
		tokens = append(tokens, k)
		out := f(b, x, k, offset, caches)
		if offset+k == n && firstLogits == nil {
			firstLogits = b.Floats(out)
		}
		return out
	}
	reply = s.Generate(b, first, 4, qwen.SampleParams{})
	tokens = nil
	logits = s.Prefill(b, next, nil)
	for _, k := range tokens {
		second += k
	}
	return forwards, second, reply, logits, firstLogits, fmt.Sprint(s.Marks())
}

// checkPassMark: the mark kept inside the prompt's forward saves that
// forward, and moves the next token no further than reading the prompt in
// other chunks does.
func checkPassMark(t *testing.T, b engine.Backend, m *Model) {
	t.Helper()
	for _, n := range []int{20, 100, 300} {
		offF, offSecond, offReply, offLogits, offFirst, offMarks := passMarkTurns(b, m, n, false, 0)
		onF, onSecond, onReply, onLogits, onFirst, onMarks := passMarkTurns(b, m, n, true, 0)
		// The floor: the same path with the prompt read in other chunks.
		_, _, _, flLogits, flFirst, _ := passMarkTurns(b, m, n, false, (n+1)/2)
		if onF != offF-1 {
			t.Fatalf("%d tokens: the first prompt took %d forwards with the mark inside, %d without; want one fewer", n, onF, offF)
		}
		if onSecond != 3 || offSecond != 3 || onMarks != offMarks {
			t.Fatalf("%d tokens: the second prompt forwarded %d tokens (%d without), marks %s (%s without); want 3 from the mark at %d", n, onSecond, offSecond, onMarks, offMarks, n-1)
		}
		for _, c := range []struct {
			name           string
			off, on, floor []float32
		}{{"first prompt", offFirst, onFirst, flFirst}, {"second prompt from the mark", offLogits, onLogits, flLogits}} {
			kl, floor := passMarkKL(c.off, c.on), passMarkKL(c.off, c.floor)
			top, offTop, flTop := passMarkTop(c.on), passMarkTop(c.off), passMarkTop(c.floor)
			t.Logf("%d tokens, %s: KL %.3g, top %d (gap %.3g); in other chunks KL %.3g, top %d (gap %.3g); without, top %d", n, c.name,
				kl, top, c.off[offTop]-c.off[top], floor, flTop, c.off[offTop]-c.off[flTop], offTop)
			// No further than reading the prompt in other chunks moves it
			// (r75c: at or under it in every case, on the 0.8B and the 27B),
			// and a top token changed only where the chunks change it too.
			if kl > math.Max(1.5*floor, 0.005) {
				t.Errorf("%d tokens, %s: KL %.3g, the prompt in other chunks %.3g", n, c.name, kl, floor)
			}
			if top != offTop && flTop == offTop && c.off[offTop]-c.off[top] > 0.05 {
				t.Errorf("%d tokens, %s: top %d, %d without and in other chunks", n, c.name, top, offTop)
			}
		}
		t.Logf("%d tokens: %d forwards → %d; reply %v / %v", n, offF, onF, offReply, onReply)
	}
}

func passMarkKL(p, q []float32) float64 {
	sm := func(v []float32) []float64 {
		mx := math.Inf(-1)
		for _, x := range v {
			mx = math.Max(mx, float64(x))
		}
		out, sum := make([]float64, len(v)), 0.0
		for i, x := range v {
			out[i] = math.Exp(float64(x) - mx)
			sum += out[i]
		}
		for i := range out {
			out[i] /= sum
		}
		return out
	}
	pp, qq := sm(p), sm(q)
	kl := 0.0
	for i := range pp {
		if pp[i] > 0 && qq[i] > 0 {
			kl += pp[i] * math.Log(pp[i]/qq[i])
		}
	}
	return kl
}

func passMarkTop(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
