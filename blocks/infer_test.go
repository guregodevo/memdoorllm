package blocks

import (
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/hostfit"
)

// Each installed checkpoint is described from what it says, or refused
// naming the blocks it needs.
func TestEachInstalledCheckpointIsInferredOrRefused(t *testing.T) {
	if envvar.Getenv("MEMDOORLLM_DESCRIBE_E2E") != "1" {
		t.Skip("set MEMDOORLLM_DESCRIBE_E2E=1 to run (reads every installed checkpoint)")
	}
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--*/snapshots/*"))
	for _, dir := range dirs {
		name := filepath.Base(filepath.Dir(filepath.Dir(dir)))
		if _, err := ReadConfig(dir); err != nil {
			continue
		}
		m, err := InferDir(dir)
		if err != nil {
			t.Logf("%s: refused: %v", name, err)
			continue
		}
		kinds := map[Kind]int{}
		for _, l := range m.Layers {
			kinds[l.Mixer.Kind]++
			kinds[l.FFN.Kind]++
		}
		t.Logf("%s: %s, %d layers %v, %d bytes a token, %d a conversation, tied head %v", name, m.Type, len(m.Layers), kinds, m.TokenBytes(), m.StateBytes(), m.Head == nil)
	}
}
