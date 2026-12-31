package hostfit

import (
	"os"
	"path/filepath"
	"slices"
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
		// A build in GGUF is weights too, its set held to the same count.
		{[]string{"m-UD-IQ2_XXS.gguf", "tokenizer.json"}, true},
		{[]string{"mmproj-F16.gguf"}, false},
		{[]string{"m-00001-of-00003.gguf", "m-00003-of-00003.gguf"}, false},
		{[]string{"m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "mmproj-F16.gguf"}, true},
		{[]string{"m-00001-of-00002.gguf", "m-00002-of-00002.gguf.part"}, false},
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

// TestAModelOfAnyPublisherIsListed: a model is listed by its weights in the
// cache, whoever published it: DefaultOrg's by its bare name and first,
// another's by org/name. Marlin-4B's conversion was fetched whole and the
// server answered "not installed": its publisher was not in a list.
func TestAModelOfAnyPublisherIsListed(t *testing.T) {
	cache := t.TempDir()
	t.Setenv("HF_HUB_CACHE", cache)
	for _, d := range []string{"models--archaicgaggles--Marlin-4B-MLX-4bit", "models--" + DefaultOrg + "--Qwen3.5-4B-4bit", "models--some-org--a--b"} {
		dir := filepath.Join(cache, d, "snapshots", "abc")
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("w"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// A repository with no weights (a GGUF build, a dataset's directory) is not a model here.
	if err := os.MkdirAll(filepath.Join(cache, "models--bartowski--Some-GGUF", "snapshots", "abc"), 0o755); err != nil {
		t.Fatal(err)
	}
	got, err := ListInstalled()
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, m := range got {
		names = append(names, m.Name)
		if RepoDir(m.Name) != filepath.Base(filepath.Dir(filepath.Dir(m.Path))) {
			t.Errorf("%s: its name leads to %s, its files are in %s", m.Name, RepoDir(m.Name), m.Path)
		}
	}
	want := []string{"Qwen3.5-4B-4bit", "archaicgaggles/Marlin-4B-MLX-4bit", "some-org/a--b"}
	if !slices.Equal(names, want) {
		t.Fatalf("listed %q, want %q", names, want)
	}
}
