package chat

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// channelTemplate writes a conversation as Muse Glimmer's template does.
const channelTemplate = `{{- bos_token -}}
{%- for m in messages -%}
{%- if m.role == 'system' -%}{{- '<|start|>system<|message|>' + m.content -}}
{{- '\n\nReasoning strength: ' + (reasoning_strength if reasoning_strength is defined else 'high') + '.' -}}
{%- if tools -%}{%- for t in tools -%}{{- '\n' + (t.function.name | tojson) + ' ' + (t.function.parameters | tojson) -}}{%- endfor -%}{%- endif -%}{{- '<|eot|>' -}}
{%- elif m.role == 'tool' -%}{{- '<|start|>tool ' + m.name + '<|message|>' + m.content + '<|eot|>' -}}
{%- elif m.role == 'user' -%}{{- '<|start|>user<|message|>' + m.content + '<|eot|>' -}}
{%- else -%}
{%- if m.get('reasoning_content') -%}{{- '<|start|>assistant to=self<|message|>' + m.reasoning_content + '<|eom|>' -}}{%- endif -%}
{%- if m.get('tool_calls') -%}{%- for c in m.tool_calls -%}{{- '<|start|>assistant to=' + c.function.name + '<|message|>' -}}
{%- for k, v in c.function.arguments.items() -%}{{- '<atem:parameter name="' + k + '">' + (v if v is string else v | tojson) + '</atem:parameter>' -}}{%- endfor -%}{{- '<|eot|>' -}}{%- endfor -%}
{%- else -%}{{- '<|start|>assistant to=user<|message|>' + m.content + ('<|eot|>' if m.get('end_turn') is none else '<|eom|>') -}}{%- endif -%}
{%- endif -%}{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}`

func useChannelTemplate(t *testing.T, src string) *ModelTemplate {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	mt, err := LoadModelTemplate(dir)
	if err != nil {
		t.Fatal(err)
	}
	UseModelTemplate("channels_test", mt)
	t.Cleanup(func() { UseModelTemplate("channels_test", nil) })
	return mt
}

// A reply written as messages to recipients is parted by recipient, and both
// parts only grow as it is streamed, wherever it is cut.
func TestAReplyToRecipientsIsPartedByRecipient(t *testing.T) {
	mt := useChannelTemplate(t, channelTemplate)
	if !mt.Channels || mt.TurnOpener() != "" {
		t.Fatalf("channels %v, turn opener %q: <|start|> opens the reply's own messages too", mt.Channels, mt.TurnOpener())
	}
	call := "<atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">a.py</atem:parameter>\n<atem:parameter name=\"content\">if a < b:\n    x\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
	block := "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\nif a < b:\n    x\n\n</parameter>\n</function>\n</tool_call>"
	for name, c := range map[string]struct{ reply, text, think string }{
		"thinks, then answers": {" to=self<|message|>17*23 = 391.<|eom|><|start|>assistant to=user<|message|>391", "391", "17*23 = 391."},
		"answers at once":      {" to=user<|message|>Paris.<|eot|>", "Paris.", ""},
		"cut in its thinking":  {" to=self<|message|>We need", "", "We need"},
		"cut in a header":      {" to=self<|message|>Yes.<|eom|><|start|>assistant to=us", "", "Yes."},
		"thinks twice":         {" to=self<|message|>a<|eom|><|start|>assistant to=self<|message|>b<|eom|><|start|>assistant to=user<|message|>c", "c", "a\n\nb"},
		"calls a tool":         {" to=self<|message|>Write it.<|eom|><|start|>assistant to=write_file<|message|>" + call, block, "Write it."},
		"speaks, then calls":   {" to=user<|message|>I will.<|eom|><|start|>assistant to=write_file<|message|>" + call, "I will.\n" + block, ""},
		"a call cut short":     {" to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:param", "", ""},
		"arguments as JSON":    {" to=read<|message|>{\"path\":\"a\"}", "<tool_call>\n{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}}\n</tool_call>", ""},
		"no header":            {"Paris.", "Paris.", ""},
	} {
		if text, think := SplitThinking("channels_test", c.reply); text != c.text || think != c.think {
			t.Errorf("%s:\n text %q\n want %q\nthink %q\n want %q", name, text, c.text, think, c.think)
		}
		// The marks come whole (each is a token), the text a byte at a time.
		var text, think string
		for i := 0; i <= len(c.reply); i++ {
			if k := strings.LastIndex(c.reply[:i], "<"); k >= 0 && strings.HasPrefix(c.reply[k:], "<|") && !strings.Contains(c.reply[k:i], "|>") {
				continue
			}
			x, y := SplitThinking("channels_test", c.reply[:i])
			if !strings.HasPrefix(x, text) || !strings.HasPrefix(y, think) {
				t.Fatalf("%s: cut at %d the reply took back what it said: %q after %q, thinking %q after %q", name, i, x, text, y, think)
			}
			text, think = x, y
		}
	}
	if text, think := SplitThinking("another model", " to=self<|message|>x"); text != " to=self<|message|>x" || think != "" {
		t.Errorf("a model without the template is read by it: %q %q", text, think)
	}
}

// The template gets the request's tools, a turn's calls and their results as
// they are, and the effort as its reasoning strength.
func TestAChannelTemplateWritesTheToolsItself(t *testing.T) {
	mt := useChannelTemplate(t, channelTemplate)
	msgs := []Message{
		{Role: "system", Content: "Be brief.", Tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"read","parameters":{"z":1,"a":[true,null]}}}`)}},
		{Role: "user", Content: "read a"},
		{Role: "assistant", Content: "I will.", Reasoning: "Read it.", Calls: []Call{{Name: "read", Arguments: `{"path":"a","n":2}`}}},
		{Role: "tool", Content: "x = 1", ToolName: "read"},
	}
	got, err := mt.Prompt(msgs, "none")
	if err != nil {
		t.Fatal(err)
	}
	want := "<|start|>system<|message|>Be brief.\n\nReasoning strength: low.\n\"read\" {\"z\": 1, \"a\": [true, null]}<|eot|>" +
		"<|start|>user<|message|>read a<|eot|>" +
		"<|start|>assistant to=self<|message|>Read it.<|eom|><|start|>assistant to=user<|message|>I will.<|eom|>" +
		"<|start|>assistant to=read<|message|><atem:parameter name=\"path\">a</atem:parameter><atem:parameter name=\"n\">2</atem:parameter><|eot|>" +
		"<|start|>tool read<|message|>x = 1<|eot|><|start|>assistant"
	if got != want {
		t.Errorf("prompt\n%s\nwant\n%s", got, want)
	}
	if got, _ := mt.Prompt(msgs[:1], ""); !strings.Contains(got, "strength: high.") {
		t.Errorf("no effort asked, and not the template's own strength: %s", got)
	}
}
