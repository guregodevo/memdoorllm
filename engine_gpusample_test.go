//go:build ggml

package llm

import (
	"fmt"
	"slices"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/ggml"
)

// REPLIES DRAWN ON THE DEVICE ARE THE REPLIES DRAWN ON THE HOST
// (MEMDOORLLM_GGML_GPU_SAMPLE=1); LAUNCHED AHEAD (MEMDOORLLM_GPU_PIPE=1) THEY
// PART ONLY WHERE A STEP'S ROWS DIFFERED.
//
// Six prompts sampled together at temperature 1, top-p 0.95, top-k 20, up to
// 300 tokens (past a bucket of the recorded steps, some ending early), the
// penalty's window of 64, one seed: each row's token drawn on the host from
// its candidates, on the device, and on the device with the next step
// launched before this one is read. The draws follow the seed and the
// position the same way on host and device, so those replies are the
// same. Launched ahead, the step in flight when a reply ends still has the
// reply's row, as vLLM's does; ggml picks its matmul kernel by the number
// of rows, so that step may round otherwise than the host's one row
// shorter (r95i). A reply launched ahead may part from the host's only from
// the first token such a step drew for it (Gen.LaunchedRowsDifferAt), one
// token earlier allowed for where a parting byte falls in the tokens.
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml . -run DrawnOnTheDevice -v
func TestRepliesDrawnOnTheDeviceAreTheRepliesDrawnOnTheHost(t *testing.T) {
	prompts := [][]Message{
		userPrompt("Name three prime numbers and say why each is prime."),
		userPrompt("Write two sentences about the sea."),
		userPrompt("What is 12 times 12? Explain how you got it."),
		userPrompt("Describe a lighthouse at night."),
		userPrompt("List four colours and one thing of each colour."),
		userPrompt("Tell a very short story about a cat and a clock."),
	}
	compareLaunched(t, prompts, Options{Temp: 1, TopP: 0.95, TopK: 20, MaxTokens: 300, Seed: 42})
}

// TWENTY REPLIES LAUNCHED AHEAD FINISH AS THE HOST'S DO: the server's burst
// on the engine (r93b: memdoorllm aborted finishing a reply, its row's
// stacked state freed). 20 prompts of different lengths, up to 600 tokens,
// rows ending one after another, finished as the server finishes them: no
// crash, the device's replies the host's, and the replies launched ahead
// the host's up to where a step's rows differed (above).
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml . -run TwentyReplies -v
func TestTwentyRepliesLaunchedAheadFinishAsTheHostsDo(t *testing.T) {
	var prompts [][]Message
	for i := 0; i < 20; i++ {
		prompts = append(prompts, userPrompt(fmt.Sprintf("Request %d. Write %d sentences about the sea and a lighthouse.", i, 2+i%9)))
	}
	compareLaunched(t, prompts, Options{Temp: 1, TopP: 0.95, TopK: 20, MaxTokens: 600, Seed: 7})
}

// ON ROWS THAT STAY IN PLACE, TWENTY REPLIES LAUNCHED AHEAD FINISH AS THE
// HOST'S DO: the test above with MEMDOORLLM_FIXED_ROWS, MEMDOORLLM_HOLD_BY_GATE
// and MEMDOORLLM_ROW_PREFIX=1, the server's defaults for this family on CUDA.
// A step whose rows on are the batch's first rows draws its tokens on the
// device and is launched ahead (qwen.StepRows); when a reply ends its row
// is held, the step in flight is collected, and the rows left go on.
//
//	MEMDOORLLM_BATCH_E2E=1 go test -tags ggml . -run OnRowsInPlaceTwentyReplies -v
func TestOnRowsInPlaceTwentyRepliesLaunchedAheadFinishAsTheHostsDo(t *testing.T) {
	fixed, gate, first := fixedRows, engine.HoldByGate, engine.RowPrefix
	fixedRows, engine.HoldByGate, engine.RowPrefix = true, true, 1
	t.Cleanup(func() { fixedRows, engine.HoldByGate, engine.RowPrefix = fixed, gate, first })
	var prompts [][]Message
	for i := 0; i < 20; i++ {
		prompts = append(prompts, userPrompt(fmt.Sprintf("Request %d. Write %d sentences about the sea and a lighthouse.", i, 2+i%9)))
	}
	compareLaunched(t, prompts, Options{Temp: 1, TopP: 0.95, TopK: 20, MaxTokens: 600, Seed: 7})
}

// compareLaunched decodes prompts together three ways (on the host, on the
// device, on the device launched ahead) and checks the replies as the two
// tests above say.
func compareLaunched(t *testing.T, prompts [][]Message, opts Options) {
	t.Helper()
	if envvar.Getenv("MEMDOORLLM_BATCH_E2E") != "1" {
		t.Skip("set MEMDOORLLM_BATCH_E2E=1 to run") // as batchEngine: the arms below would skip, and their replies not be compared
	}
	arms := []struct {
		name         string
		sample, pipe bool
	}{{"host", false, false}, {"device", true, false}, {"launched ahead", true, true}}
	out := map[string][]string{}
	steps := map[string]int{}
	for _, a := range arms {
		t.Run(a.name, func(t *testing.T) {
			defer ggml.SetGPUSample(ggml.SetGPUSample(a.sample))
			old := engine.GPUPipe
			engine.GPUPipe = a.pipe
			defer func() { engine.GPUPipe = old }()
			before := ggml.SampledSteps()
			e := batchEngine(t, len(prompts))
			var differ []int
			out[a.name], differ = decodeTogetherAt(t, e, prompts, opts)
			steps[a.name] = ggml.SampledSteps() - before
			if a.pipe {
				checkParting(t, e, out["host"], out[a.name], differ)
			}
			// A session holds in its caches its tokens, or all but the
			// last when no step read it: never more.
			for i, s := range e.slots {
				if s == nil || len(s.Caches) == 0 {
					continue
				}
				if n, ids := s.Caches[0].Len(), len(s.IDs); n > ids || n < ids-1 {
					t.Errorf("slot %d holds %d tokens in its caches for %d tokens", i, n, ids)
				}
			}
		})
	}
	for _, a := range arms[1:] {
		if steps[a.name] == 0 {
			t.Fatalf("%s: no step drew on the device: the patch is not in, or the steps were not replayed", a.name)
		}
	}
	for i, want := range out["host"] {
		if got := out["device"][i]; got != want {
			t.Errorf("prompt %d: drawn on the device %q, on the host %q", i, got, want)
		}
	}
}

// checkParting checks each reply launched ahead against the host's: equal,
// or parting no earlier than its first token drawn by a step whose rows
// differed (differ, -1 for none), one token earlier allowed for where the
// parting byte falls in the tokens. e is the engine that decoded them: its
// tokenizer counts the tokens.
func checkParting(t *testing.T, e *Engine, host, launched []string, differ []int) {
	t.Helper()
	for i, want := range host {
		got := launched[i]
		if got == want {
			continue
		}
		at := 0
		for at < len(got) && at < len(want) && got[at] == want[at] {
			at++
		}
		tok, from := len(e.tok.Encode(want[:at])), differ[i]
		t.Logf("launched ahead, prompt %d parts at token %d; its rows first differed at token %d", i, tok, from)
		if from < 0 || tok < from-1 {
			t.Errorf("launched ahead, prompt %d parts at token %d, before a step's rows differed (%d): %q / %q", i, tok, from,
				got[max(0, at-20):min(len(got), at+20)], want[max(0, at-20):min(len(want), at+20)])
		}
	}
}

// decodeTogetherAt is decodeTogether, with each reply's first token drawn
// in a step launched ahead over other rows than without launching ahead
// (Gen.LaunchedRowsDifferAt), -1 for none.
func decodeTogetherAt(t *testing.T, e *Engine, prompts [][]Message, opts Options) ([]string, []int) {
	t.Helper()
	out, differ := make([]string, len(prompts)), make([]int, len(prompts))
	var live []Reply
	var at []int
	finish := func(i int, r Reply) {
		differ[i] = -1
		if n, ok := r.(*chatGen).g.LaunchedRowsDifferAt(); ok {
			differ[i] = n
		}
		out[i] = e.FinishChat(r)
	}
	for i, p := range prompts {
		r, err := e.BeginChat(p, opts, nil)
		if err != nil || r == nil {
			t.Fatalf("BeginChat %d: %v %v", i, r, err)
		}
		if r.Done() {
			finish(i, r)
			continue
		}
		live, at = append(live, r), append(at, i)
	}
	for len(live) > 0 {
		e.StepChats(live)
		for j := len(live) - 1; j >= 0; j-- {
			if live[j].Done() {
				finish(at[j], live[j])
				live, at = slices.Delete(live, j, j+1), slices.Delete(at, j, j+1)
			}
		}
	}
	return out, differ
}
