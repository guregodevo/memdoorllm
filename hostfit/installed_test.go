package hostfit

import (
	"os"
	"path/filepath"
	"testing"
)

// A snapshot is installed when its weights are whole: every shard of an
// "-of-N" set there and no file still being fetched.
func TestASnapshotWithAShardMissingIsNotInstalled(t *testing.T) {
	for _, tc := range []struct {
		files []string
		want  bool
	}{
		{[]string{"config.json"}, false},
		{[]string{"model.safetensors"}, true},
		{[]string{"model-00001-of-00003.safetensors"}, false},
		{[]string{"model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors.part"}, false},
		{[]string{"model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"}, true},
		{[]string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "extra.safetensors.part"}, false},
	} {
		dir := t.TempDir()
		for _, f := range tc.files {
			if err := os.WriteFile(filepath.Join(dir, f), nil, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		if got := hasWeights(dir); got != tc.want {
			t.Errorf("%v: hasWeights = %v, want %v", tc.files, got, tc.want)
		}
	}
}
