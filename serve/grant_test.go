package serve

import (
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func signGrant(t *testing.T, priv ed25519.PrivateKey, g Grant) string {
	t.Helper()
	b, _ := json.Marshal(g)
	payload := base64.RawURLEncoding.EncodeToString(b)
	return payload + "." + base64.RawURLEncoding.EncodeToString(ed25519.Sign(priv, []byte(payload)))
}

// A SERVER THAT NEEDS GRANTS ANSWERS ONLY A VALID ONE: no grant, an expired
// one, one for another host or model, and one another key signed are each
// a 401 the engine never sees.
func TestOnlyAValidGrantReachesTheModel(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	pub, priv, _ := ed25519.GenerateKey(nil)
	_, other, _ := ed25519.GenerateKey(nil)
	eng := &fakeEngine{reply: "one two three four five six"}
	s := NewWithLoader(func(dir string) (Generator, error) { return eng, nil })
	s.logf = t.Logf
	now := time.Unix(1_800_000_000, 0)
	s.Grants = &Grants{Key: pub, Host: "63000001", now: func() time.Time { return now }}
	srv := httptest.NewServer(s.Handler())
	defer srv.Close()

	good := Grant{Key: "key_1", Model: "Qwen3-8B-4bit", Run: "r1", Host: "63000001", Expires: now.Add(time.Minute).Unix()}
	with := func(f func(*Grant)) string { g := good; f(&g); return signGrant(t, priv, g) }
	const body = `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"go"}]}`
	chat := func(grant, body string) (int, map[string]any) {
		u := srv.URL + "/v1/chat/completions"
		if grant != "" {
			u += "?grant=" + grant
		}
		resp, v := post(t, u, body)
		resp.Body.Close()
		return resp.StatusCode, v
	}

	valid := signGrant(t, priv, good)
	for _, c := range []struct{ name, grant, body, why string }{
		{"no grant", "", body, "a grant is needed"},
		{"not a grant", "abc", body, "not a grant"},
		{"signed by another key", signGrant(t, other, good), body, "not signed by the endpoint"},
		{"expired", with(func(g *Grant) { g.Expires = now.Unix() }), body, "expired"},
		{"for another host", with(func(g *Grant) { g.Host = "63000002" }), body, "another host"},
		{"for another model", with(func(g *Grant) { g.Model = "Other-4bit" }), body, "another model"},
		{"a valid grant, another model in the body", valid, `{"model":"Other-4bit","messages":[{"role":"user","content":"go"}]}`, "another model"},
	} {
		code, v := chat(c.grant, c.body)
		msg, _ := v["error"].(map[string]any)["message"].(string)
		if code != 401 || !strings.Contains(msg, c.why) {
			t.Errorf("%s: %d %q, want 401 %q", c.name, code, msg, c.why)
		}
	}
	if eng.got != nil {
		t.Fatalf("a refused call reached the engine: %+v", eng.got)
	}

	code, v := chat(valid, body)
	if code != 200 || v["choices"].([]any)[0].(map[string]any)["finish_reason"] != "stop" {
		t.Fatalf("a valid grant: %d %v", code, v)
	}
	// The same grant names its model with the hub prefix memdoorllm also accepts.
	if code, _ := chat(with(func(g *Grant) { g.Model = "mlx-community/Qwen3-8B-4bit" }), body); code != 200 {
		t.Fatalf("the model with its hub prefix: %d", code)
	}

	// The grant's cap on output tokens holds over a request that asks for more, or for none.
	capped := with(func(g *Grant) { g.MaxTokens = 4 })
	for _, b := range []string{body, `{"model":"Qwen3-8B-4bit","max_tokens":100,"messages":[{"role":"user","content":"go"}]}`} {
		_, v := chat(capped, b)
		if got := v["choices"].([]any)[0].(map[string]any)["finish_reason"]; got != "length" || eng.opts.MaxTokens != 4 {
			t.Errorf("a grant capped at 4 tokens: finish %v, the engine's max %d", got, eng.opts.MaxTokens)
		}
	}
	_, v = chat(capped, `{"model":"Qwen3-8B-4bit","max_tokens":2,"messages":[{"role":"user","content":"go"}]}`)
	if eng.opts.MaxTokens != 2 {
		t.Errorf("a request under the cap: the engine's max %d, want 2", eng.opts.MaxTokens)
	}

	// Routes with no grant of their own are closed; health stays open.
	if resp, _ := post(t, srv.URL+"/v1/systemone", `{"questions":[{"id":"q","text":"x"}]}`); resp.StatusCode != 401 {
		t.Errorf("/v1/systemone on a server that needs grants: %d, want 401", resp.StatusCode)
	}
	if resp, err := srv.Client().Get(srv.URL + "/health"); err != nil || resp.StatusCode != 200 {
		t.Errorf("/health: %v %v", resp, err)
	}
}

func TestWithoutGrantsNothingIsAsked(t *testing.T) {
	installFake(t, "Qwen3-8B-4bit", 40960)
	srv := newTestServer(t, &fakeEngine{reply: "ok"})
	resp, v := post(t, srv.URL+"/v1/chat/completions?grant=whatever", `{"model":"Qwen3-8B-4bit","messages":[{"role":"user","content":"go"}]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("no Grants set: %d %v", resp.StatusCode, v)
	}
}

func TestParseGrantKey(t *testing.T) {
	pub, _, _ := ed25519.GenerateKey(nil)
	got, err := ParseGrantKey(base64.RawURLEncoding.EncodeToString(pub) + "\n")
	if err != nil || !got.Equal(pub) {
		t.Fatalf("%v %v", got, err)
	}
	if _, err := ParseGrantKey("short"); err == nil {
		t.Fatal("a short key was taken")
	}
}
