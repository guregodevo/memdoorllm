//go:build ggml

package ggml

import (
	"os"
	"path/filepath"
	"testing"
)

func TestADeviceLibraryBesideTheBinaryWinsOverTheSourceTree(t *testing.T) {
	root := t.TempDir()
	bin := filepath.Join(root, "bin")
	lib := filepath.Join(root, "lib", "memdoorllm")
	src := filepath.Join(root, "src")
	for _, d := range []string{bin, lib, src} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	put := func(dir string) string {
		p := filepath.Join(dir, "libggml-cuda.so")
		if err := os.WriteFile(p, nil, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	find := func() string { return firstFile("libggml-cuda.so", releaseLibDirs(bin), src) }

	if got := find(); got != "" {
		t.Fatalf("no library anywhere: got %q", got)
	}
	inSrc := put(src)
	if got := find(); got != inSrc {
		t.Fatalf("only the source tree has it: got %q, want %q", got, inSrc)
	}
	inLib := put(lib)
	if got := find(); filepath.Clean(got) != inLib {
		t.Fatalf("../lib/memdoorllm has it: got %q, want %q", got, inLib)
	}
	beside := put(bin)
	if got := find(); got != beside {
		t.Fatalf("beside the binary: got %q, want %q", got, beside)
	}
	if got := firstFile("libggml-cuda.so", releaseLibDirs(""), src); got != inSrc {
		t.Fatalf("no executable path: got %q, want %q", got, inSrc)
	}
}
