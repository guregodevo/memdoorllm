package qwen35

import "testing"

// A table is read into memory when it takes three quarters of the host's
// or less, and stays on the disk on a smaller host or one not known.
func TestATableIsWarmedWhereTheHostHasRoom(t *testing.T) {
	const gb = int64(1e9)
	for _, c := range []struct {
		table, host int64
		want        bool
	}{{135 * gb, 259 * gb, true}, {135 * gb, 128 * gb, false}, {135 * gb, 0, false}, {1 * gb, 16 * gb, true}} {
		if got := warms(c.table, c.host); got != c.want {
			t.Errorf("a table of %d GB on a host of %d GB: warmed %v, want %v", c.table/gb, c.host/gb, got, c.want)
		}
	}
}
