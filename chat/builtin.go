package chat

import (
	_ "embed"
	"os"
	"path/filepath"
)

// qwen4Template is the chat_template.jinja of the Qwen4 checkpoints that have
// one (mlx-community/Qwen4-35B-A3B-4bit-text): Qwen's encoding_qwen4.py as a
// template.
//
//go:embed templates/qwen4.jinja
var qwen4Template string

// Builtin is the chat template of the checkpoint in dir that has none and
// renders its chat by Python code shipped beside it, which nothing here runs:
// Qwen4 as Qwen publishes it, told by that file. "" for any other.
func Builtin(dir string) string {
	if _, err := os.Stat(filepath.Join(dir, "encoding_qwen4.py")); err == nil {
		return qwen4Template
	}
	return ""
}
