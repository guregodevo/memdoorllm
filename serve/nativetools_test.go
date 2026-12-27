package serve

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A model whose template writes a reply as messages to recipients gets its
// tools, its past calls and their results as they are, not as text in
// another model's form, and its calls come back typed by the schema.
func TestAModelThatWritesToRecipientsGetsItsToolsThroughItsTemplate(t *testing.T) {
	const name = "Muse-Glimmer-q4-MLX"
	installFake(t, name, 131072)
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, ".cache/huggingface/hub/models--mlx-community--"+name, "snapshots", "abc")
	if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte("{{- '<|start|>assistant to=self<|message|>' }}"), 0o644); err != nil {
		t.Fatal(err)
	}
	eng := &fakeEngine{reply: "<tool_call>\n<function=write_file>\n<parameter=path>\n12\n</parameter>\n<parameter=mode>\n420\n</parameter>\n</function>\n</tool_call>"}
	srv := newTestServer(t, eng)
	body := `{"model":"` + name + `","tools":` + xmlTools + `,"messages":[{"role":"user","content":"create it"},` +
		`{"role":"assistant","content":"I will.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"write_file","arguments":"{\"path\":\"a\"}"}}]},` +
		`{"role":"tool","tool_call_id":"call_1","content":"<b>done</b>"}]}`
	resp, v := post(t, srv.URL+"/v1/chat/completions", body)
	if resp.StatusCode != 200 {
		t.Fatalf("status %d: %v", resp.StatusCode, v)
	}
	msg := v["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	calls, _ := msg["tool_calls"].([]any)
	if len(calls) != 1 {
		t.Fatalf("no call in %v", msg)
	}
	var args map[string]any
	_ = json.Unmarshal([]byte(calls[0].(map[string]any)["function"].(map[string]any)["arguments"].(string)), &args)
	if args["path"] != "12" || args["mode"] != 420.0 {
		t.Errorf("arguments typed by the schema: %v", args)
	}
	if len(eng.got) != 3 || eng.opts.ToolCallGrammar {
		t.Fatalf("%d messages, grammar %v", len(eng.got), eng.opts.ToolCallGrammar)
	}
	first, turn, result := eng.got[0], eng.got[1], eng.got[2]
	if len(first.Tools) != 1 || !strings.Contains(string(first.Tools[0]), "write_file") || first.Content != "create it" {
		t.Errorf("the tools go with the first message, its text as it was: %+v", first)
	}
	if turn.Content != "I will." || len(turn.Calls) != 1 || turn.Calls[0].Name != "write_file" {
		t.Errorf("the past call: %+v", turn)
	}
	if result.Role != "tool" || result.ToolName != "write_file" || result.Content != "<b>done</b>" {
		t.Errorf("the result names its tool: %+v", result)
	}
}
