//go:build unix

package safetensors

import (
	"os"
	"syscall"
)

// mapRegion maps n bytes of f from the page-aligned offset off, read-only.
func mapRegion(f *os.File, off int64, n int) ([]byte, error) {
	return syscall.Mmap(int(f.Fd()), off, n, syscall.PROT_READ, syscall.MAP_SHARED)
}

func unmapRegion(b []byte) error { return syscall.Munmap(b) }
