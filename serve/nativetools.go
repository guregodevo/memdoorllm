package serve

import (
	"encoding/json"
	"strings"

	llm "github.com/guregodevo/memdoorllm"
	"github.com/guregodevo/memdoorllm/chat"
)

// A template that writes a reply as messages to recipients (Muse Glimmer's,
// chat.WritesChannels) names the tools in its system message and among the
// valid recipients, writes a call as a message to its tool and a result as a
// message from it. The request's tools, calls and results go to the template
// as they are, not as text in another model's form.

// usesNativeTools reports whether the model in modelDir has such a template.
func usesNativeTools(modelDir string) bool {
	src := templateSource(modelDir)
	var text string // in tokenizer_config.json it is a JSON string
	if json.Unmarshal([]byte(src), &text) == nil {
		src = text
	}
	return chat.WritesChannels(src)
}

// renderChatNative is renderChat for such a template.
func renderChatNative(req chatRequest) []llm.Message {
	var out []llm.Message
	var system []string
	for _, m := range req.Messages {
		if m.Role == "system" || m.Role == "developer" {
			if t := strings.TrimSpace(contentText(m.Content)); t != "" {
				system = append(system, t)
			}
		}
	}
	if len(system) > 0 {
		out = append(out, llm.Message{Role: "system", Content: strings.Join(system, "\n")})
	}
	// A result names its call, not its tool. Ids start again at each reply
	// (parseCalls), so the last call of that id is the one answered.
	tool := map[string]string{}
	for _, m := range req.Messages {
		switch m.Role {
		case "system", "developer":
		case "assistant":
			msg := llm.Message{Role: "assistant", Content: strings.TrimSpace(contentText(m.Content)), Reasoning: m.ReasoningContent}
			for _, c := range m.ToolCalls {
				msg.Calls = append(msg.Calls, chat.Call{Name: c.Function.Name, Arguments: c.Function.Arguments})
				tool[c.ID] = c.Function.Name
			}
			out = append(out, msg)
		case "tool":
			name := m.Name
			if name == "" {
				name = tool[m.ToolCallID]
			}
			if name == "" {
				name = "tool"
			}
			out = append(out, llm.Message{Role: "tool", Content: contentText(m.Content), ToolName: name})
		default:
			images, _ := contentImages(m.Content)
			out = append(out, llm.Message{Role: "user", Content: contentText(m.Content), Images: images})
		}
	}
	if len(out) > 0 {
		for _, t := range req.Tools {
			out[0].Tools = append(out[0].Tools, toolSchema(t))
		}
	}
	return out
}
