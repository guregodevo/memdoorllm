package llm

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A DIRECTORY'S BUILD IN GGUF IS FOUND, OR ASKED FOR: one build is its
// file, a split one its first file, a vision tower's file is not a build,
// a checkpoint in safetensors beside a GGUF is the model, and two builds
// are an error that names both.
func TestADirectorysGGUFIsItsOneBuild(t *testing.T) {
	dir := func(files ...string) string {
		d := t.TempDir()
		for _, f := range files {
			if err := os.WriteFile(filepath.Join(d, f), nil, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return d
	}
	for _, c := range []struct {
		files []string
		want  string // the file's name, "" for the directory itself
	}{
		{[]string{"m-UD-IQ2_XXS.gguf"}, "m-UD-IQ2_XXS.gguf"},
		{[]string{"m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf", "mmproj-F16.gguf"}, "m-00001-of-00003.gguf"},
		{[]string{"model.safetensors", "m.gguf"}, ""},
		{[]string{"config.json"}, ""},
	} {
		d := dir(c.files...)
		got, err := ggufOf(d)
		want := d
		if c.want != "" {
			want = filepath.Join(d, c.want)
		}
		if err != nil || got != want {
			t.Errorf("%v: %q, %v; want %q", c.files, got, err, want)
		}
	}
	if got, err := ggufOf(dir("a-Q2.gguf", "a-Q4.gguf")); err == nil || !strings.Contains(err.Error(), "a-Q2.gguf") || !strings.Contains(err.Error(), "a-Q4.gguf") {
		t.Errorf("two builds: %q, %v; want an error naming both", got, err)
	}
	if got, _ := ggufOf("x/y.gguf"); got != "x/y.gguf" {
		t.Errorf("a file given: %q", got)
	}
}
