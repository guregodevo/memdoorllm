package llm

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
)

// holdDefaults keeps what opening a model sets for the whole process off
// for the test, and so for the tests after it: each default fast path's
// env var, MEMDOORLLM_PARALLEL and MEMDOORLLM_TOKEN_BUDGET set empty (set,
// so the open leaves them; empty, so where they act reads its own
// default), restored after. Without it a plain model opened on CUDA left
// MEMDOORLLM_SLICE_ALWAYS and fixed rows on for the package's other tests.
func holdDefaults(t *testing.T) {
	for _, f := range fastPaths {
		t.Setenv(f.env, "")
	}
	t.Setenv("MEMDOORLLM_PARALLEL", "")
	t.Setenv("MEMDOORLLM_TOKEN_BUDGET", "")
}

// Each installed model whose type has no family loads from its
// description, passes its self-check, and answers; or is refused, naming
// what the library lacks.
func TestModelsWithNoFamilyRunFromTheirDescription(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_DESCRIBE_E2E") != "1" {
		t.Skip("set MEMDOORLLM_DESCRIBE_E2E=1 to run (loads every installed model without a family)")
	}
	holdDefaults(t)
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--*/snapshots/*"))
	ran := 0
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil || hasFamily(cfg.ModelType) || cfg.ModelType == "" {
			continue
		}
		name := filepath.Base(filepath.Dir(filepath.Dir(dir)))
		e, err := Open(dir)
		if err != nil {
			t.Logf("%s: refused: %v", name, err)
			continue
		}
		reply := e.Chat([]Message{{Role: "user", Content: "What is the capital of France? Answer in one sentence."}}, Options{MaxTokens: 24})
		t.Logf("%s (%s): %q", name, cfg.ModelType, reply)
		e.Close()
		ran++
	}
	if ran == 0 {
		t.Skip("no model without a family installed")
	}
}

// A Qwen2, Qwen3 or Llama model opens on its description, on any backend,
// and chats in its own format (hasFamily: its layout and chat are written,
// no self-check picks them).
func TestAFamilyOnItsDescriptionChats(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_DESCRIBE_E2E") != "1" {
		t.Skip("set MEMDOORLLM_DESCRIBE_E2E=1 to run (loads every installed model)")
	}
	holdDefaults(t)
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--*", "snapshots", "*"))
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil || !hasFamily(cfg.ModelType) || !onDescription(cfg.ModelType) || strings.Contains(dir, "8B") {
			continue
		}
		e, err := Open(dir)
		if err != nil {
			t.Errorf("%s: %v", dir, err)
			continue
		}
		if e.q35 == nil {
			t.Errorf("%s: not on its description", dir)
		}
		reply := e.Chat([]Message{{Role: "user", Content: "What is the capital of France? Answer in one sentence."}}, Options{MaxTokens: 200})
		e.Close()
		t.Logf("%s (%s): %q", filepath.Base(filepath.Dir(filepath.Dir(dir))), cfg.ModelType, reply)
		if !strings.Contains(reply, "Paris") {
			t.Errorf("%s: %q", dir, reply)
		}
	}
}
