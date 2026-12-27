package chat

import (
	"encoding/json"
	"regexp"
	"strings"
)

// Some templates write a reply as a run of messages, each to a recipient:
// Muse Glimmer's thinking to itself, a call to its tool, the answer to the
// user.
//
//	<|start|>assistant to=self<|message|>…<|eom|>
//	<|start|>assistant to=get_weather<|message|><atem:function_calls>…<|eom|>
//	<|start|>assistant to=user<|message|>…<|eot|>
//
// The marks are special tokens, which decode to nothing: read as one text,
// the answer went out as "to=selfWe need… Final.assistant to=user391", the
// thinking in it, and a call was text (Muse Glimmer 30B, 2026-12-28).
const (
	channelStart   = "<|start|>"
	channelMessage = "<|message|>"
	channelEOM     = "<|eom|>"
	channelEOT     = "<|eot|>"
)

// WritesChannels reports whether a chat template writes a reply as messages
// to recipients: read from the template, not from the model's name.
func WritesChannels(template string) bool {
	return strings.Contains(template, channelStart+"assistant to=self"+channelMessage)
}

// writesChannels is WritesChannels of the template modelType runs on.
func writesChannels(modelType string) bool {
	mt := modelTemplate(modelType)
	return mt != nil && mt.Channels
}

// ReplyMarks are the tags a reply of modelType is read by, kept in its text
// where the tokenizer marks them special.
func ReplyMarks(modelType string) []string {
	marks := []string{"<think>", "</think>", "<tool_call>", "</tool_call>"}
	if writesChannels(modelType) {
		marks = append(marks, channelStart, channelMessage, channelEOM, channelEOT)
	}
	return marks
}

// splitChannels parts a reply written as messages to recipients into the
// answer (to=user) and the thinking (to=self). A call to a tool goes into
// the answer as the <tool_call><function=…> block the server parses, once
// it is whole. The prompt ends after "<|start|>assistant", so the reply
// begins with a recipient. Both results only grow as the reply does: a
// header, and a call, give nothing until they end.
func splitChannels(reply string) (text, reasoning string) {
	var answer, think strings.Builder
	add := func(b *strings.Builder, s, sep string) {
		if s == "" {
			return
		}
		if b.Len() > 0 {
			b.WriteString(sep)
		}
		b.WriteString(s)
	}
	for rest := reply; rest != ""; {
		header, body, opened := strings.Cut(rest, channelMessage)
		if !opened {
			// No message begun: a header still being written, or a reply
			// with no header at all, which is the answer.
			if h := strings.TrimLeft(rest, " \n"); rest == reply && !strings.HasPrefix(h, "to=") && !strings.HasPrefix("to=", h) {
				add(&answer, rest, "")
			}
			break
		}
		rest = ""
		if i := endOfMessage(body); i >= 0 {
			_, rest, _ = strings.Cut(body[i:], channelStart)
			body = body[:i]
		}
		switch to := recipient(header); to {
		case "self":
			add(&think, body, "\n\n")
		case "user", "":
			add(&answer, body, "\n\n")
		default:
			for _, block := range channelCalls(to, body) {
				add(&answer, block, "\n")
			}
		}
	}
	return answer.String(), think.String()
}

// endOfMessage is where a message's text ends, -1 while it is open.
func endOfMessage(body string) int {
	end := -1
	for _, m := range []string{channelEOM, channelEOT, channelStart} {
		if i := strings.Index(body, m); i >= 0 && (end < 0 || i < end) {
			end = i
		}
	}
	return end
}

// recipient is who a message's header names: "assistant to=user" is "user",
// "" for none.
func recipient(header string) string {
	_, to, _ := strings.Cut(header, "to=")
	if f := strings.Fields(to); len(f) > 0 {
		return f[0]
	}
	return ""
}

var (
	atemInvoke = regexp.MustCompile(`(?s)<atem:invoke\b[^>]*?\bname="([^"]+)"[^>]*>(.*?)</atem:invoke>`)
	atemParam  = regexp.MustCompile(`(?s)<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*>(.*?)</atem:parameter>`)
)

// channelCalls is the whole calls in a message to a tool, each as a
// <tool_call> block. The reply's last message is not closed (a stop token is
// not kept), so a call is whole at its own end tag. Arguments written as one
// JSON object are a call of the recipient's.
func channelCalls(to, body string) []string {
	var out []string
	for _, m := range atemInvoke.FindAllStringSubmatch(body, -1) {
		var b strings.Builder
		b.WriteString("<tool_call>\n<function=" + m[1] + ">\n")
		for _, p := range atemParam.FindAllStringSubmatch(m[2], -1) {
			b.WriteString("<parameter=" + p[1] + ">\n" + p[2] + "\n</parameter>\n")
		}
		out = append(out, b.String()+"</function>\n</tool_call>")
	}
	if args := strings.TrimSpace(body); len(out) == 0 && strings.HasPrefix(args, "{") && json.Valid([]byte(args)) {
		out = append(out, "<tool_call>\n"+`{"name":`+compactJSON(to)+`,"arguments":`+args+"}\n</tool_call>")
	}
	return out
}
