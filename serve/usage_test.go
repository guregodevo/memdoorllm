package serve

import (
	"crypto/ed25519"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

// intake stands in for the endpoint: it checks each report's signature and
// may refuse for a while.
type intake struct {
	mu      sync.Mutex
	secret  []byte
	down    bool
	got     []UsageReport
	badSigs int
}

func (in *intake) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	in.mu.Lock()
	defer in.mu.Unlock()
	body, _ := io.ReadAll(r.Body)
	if in.down {
		http.Error(w, "down", http.StatusServiceUnavailable)
		return
	}
	if r.Header.Get(UsageSignature) != SignUsage(in.secret, body) {
		in.badSigs++
		http.Error(w, "bad signature", http.StatusUnauthorized)
		return
	}
	var u UsageReport
	json.Unmarshal(body, &u)
	in.got = append(in.got, u)
}

func (in *intake) reports() []UsageReport {
	in.mu.Lock()
	defer in.mu.Unlock()
	return append([]UsageReport(nil), in.got...)
}

func waitFor(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		if ok() {
			return
		}
	}
	t.Fatalf("never: %s", what)
}

// THE USAGE POSTED EQUALS THE REPLY'S USAGE, streamed or not, and a refused
// call posts nothing.
func TestAGrantedCallReportsTheUsageItsReplyCarried(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	pub, priv, _ := ed25519.GenerateKey(nil)
	in := &intake{secret: []byte("host-secret")}
	endpoint := httptest.NewServer(in)
	defer endpoint.Close()

	s := NewWithLoader(func(dir string) (Generator, error) {
		return &fakeEngine{reply: "one two three four five six", reused: 1}, nil
	})
	s.logf = t.Logf
	s.Grants = &Grants{Key: pub, Host: "63000001"}
	rep, err := NewReporter(endpoint.URL, in.secret, filepath.Join(t.TempDir(), "spool.jsonl"), t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	s.Usage = rep
	srv := httptest.NewServer(s.Handler())
	defer srv.Close()
	g := signGrant(t, priv, Grant{Key: "key_1", Model: "Qwen3-8B-4bit", Run: "r1", Host: "63000001", Expires: time.Now().Add(time.Minute).Unix()})
	url := srv.URL + "/v1/chat/completions?grant=" + g

	resp, v := post(t, url, `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"go"}]}`)
	resp.Body.Close()
	u := v["usage"].(map[string]any)
	waitFor(t, "the report of the first call", func() bool { return len(in.reports()) == 1 })
	r := in.reports()[0]
	if float64(r.PromptTokens) != u["prompt_tokens"] || float64(r.CompletionTokens) != u["completion_tokens"] || r.CompletionTokens == 0 {
		t.Fatalf("reported %d in, %d out; the reply said %v", r.PromptTokens, r.CompletionTokens, u)
	}
	if r.CachedTokens != 1 {
		t.Fatalf("the report says %d cached, the prompt had 1 reused", r.CachedTokens)
	}
	if r.Key != "key_1" || r.Run != "r1" || r.Model != "Qwen3-8B-4bit" || r.Host != "63000001" || r.Finish != "stop" || r.ID != v["id"] {
		t.Fatalf("the report: %+v (the reply's id %v)", r, v["id"])
	}

	// Streamed, with no usage asked for: reported all the same.
	resp, _ = post(t, url, `{"model":"Qwen3-8B-4bit","stream":true,"messages":[{"role":"user","content":"go"}]}`)
	readStream(t, resp)
	waitFor(t, "the report of the streamed call", func() bool { return len(in.reports()) == 2 })
	if got := in.reports()[1]; got.CompletionTokens != r.CompletionTokens || got.PromptTokens != r.PromptTokens || got.ID == r.ID {
		t.Fatalf("the streamed call reported %+v, the first %+v", got, r)
	}

	resp, _ = post(t, srv.URL+"/v1/chat/completions", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"go"}]}`)
	resp.Body.Close()
	time.Sleep(50 * time.Millisecond)
	if n := len(in.reports()); n != 2 || rep.Pending() != 0 {
		t.Fatalf("after a call with no grant: %d reports, %d waiting", n, rep.Pending())
	}
}

// A REPORT WAITS ON DISK WHILE THE ENDPOINT IS DOWN, across a restart of
// memdoorllm, and is posted once when the endpoint is back.
func TestAReportSurvivesTheEndpointDownAndARestart(t *testing.T) {
	in := &intake{secret: []byte("host-secret"), down: true}
	endpoint := httptest.NewServer(in)
	defer endpoint.Close()
	spool := filepath.Join(t.TempDir(), "memdoorllm", "spool.jsonl")

	first, err := NewReporter(endpoint.URL, in.secret, spool, t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	first.retry = 10 * time.Millisecond
	first.Report(UsageReport{ID: "a", Key: "key_1", CompletionTokens: 7})
	first.Report(UsageReport{ID: "b", Key: "key_1", CompletionTokens: 9})
	time.Sleep(30 * time.Millisecond)
	if len(in.reports()) != 0 || first.Pending() != 2 {
		t.Fatalf("with the endpoint down: %d accepted, %d waiting", len(in.reports()), first.Pending())
	}

	// memdoorllm restarts: a new reporter on the same spool. (The first is left
	// to its retries, as a killed process is not.)
	first.mu.Lock()
	first.pending = nil
	first.mu.Unlock()
	// The first reporter's loop may hold the two reports it read before
	// they were taken from it: it is left the time of a few retries, with
	// the endpoint still down, to fail them, find nothing and wait. Brought
	// up at once, the endpoint took one of them twice and the test waited
	// for three reports forever (CI, 2026-12-05).
	time.Sleep(10 * first.retry)
	again, err := NewReporter(endpoint.URL, in.secret, spool, t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	again.retry = 10 * time.Millisecond
	if again.Pending() != 2 {
		t.Fatalf("after the restart %d reports wait, want 2", again.Pending())
	}
	in.mu.Lock()
	in.down = false
	in.mu.Unlock()
	again.Report(UsageReport{ID: "c", Key: "key_1", CompletionTokens: 1})
	waitFor(t, "the three reports", func() bool { return len(in.reports()) == 3 && again.Pending() == 0 })
	seen := map[string]int{}
	for _, r := range in.reports() {
		seen[r.ID]++
	}
	if seen["a"] != 1 || seen["b"] != 1 || seen["c"] != 1 || in.badSigs != 0 {
		t.Fatalf("accepted %v, bad signatures %d", seen, in.badSigs)
	}
}
