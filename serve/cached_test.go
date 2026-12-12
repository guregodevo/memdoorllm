package serve

import (
	"io"
	"strings"
	"testing"
)

// THE CACHED PART OF A PROMPT IS SAID IN THE REPLY'S USAGE, streamed or not,
// the way OpenAI says it, and is never more than the prompt.
func TestUsageSaysHowMuchOfThePromptWasCached(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	prompt := `"messages":[{"role":"user","content":"one two three four five six"}]`
	for _, c := range []struct {
		name   string
		reused int
		want   float64
	}{{"none", 0, 0}, {"some", 4, 4}, {"more than the prompt", 99, 6}} {
		srv := newTestServer(t, &fakeEngine{reply: "ok", reused: c.reused})
		_, v := post(t, srv.URL+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit",`+prompt+`}`)
		u := v["usage"].(map[string]any)
		d, _ := u["prompt_tokens_details"].(map[string]any)
		if u["prompt_tokens"].(float64) != 6 || d["cached_tokens"] != c.want {
			t.Fatalf("%s: usage %v, want %v of 6 cached", c.name, u, c.want)
		}
		// The same figures on GET /metrics, as vLLM's prefix cache counters.
		want(t, scrape(t, srv.URL), map[string]float64{
			`memdoorllm_prefix_cache_queries_total`: 6,
			`memdoorllm_prefix_cache_hits_total`:    c.want,
		})
	}
	srv := newTestServer(t, &fakeEngine{reply: "ok", reused: 4})
	resp, _ := post(t, srv.URL+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","stream":true,"stream_options":{"include_usage":true},`+prompt+`}`)
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if !strings.Contains(string(raw), `"prompt_tokens_details":{"cached_tokens":4}`) {
		t.Fatalf("stream: %s", raw)
	}
}
