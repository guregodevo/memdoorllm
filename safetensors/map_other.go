//go:build !unix

package safetensors

import (
	"errors"
	"os"
)

// mapRegion: no mapping on this system; a caller reads rows.
func mapRegion(*os.File, int64, int) ([]byte, error) {
	return nil, errors.New("files are not mapped on this system")
}

func unmapRegion([]byte) error { return nil }
