package qwen35

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/guregodevo/memdoorllm/envvar"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// warmShare is the share of the host's memory a table may take to be read
// into it when the model opens: the rest is the server's own and the
// files other programs read.
const warmShare = 0.75

// warmTable reads a lookup's table into the host's memory while the server
// goes on, when the host has the room: its rows are read by a hash of the
// last tokens, a few hundred a token, each a read of the disk while cold.
// DeepSeek V4.1 Flash on a 251 GB host (135 GB table, 2027-01-01): 7 reads
// of the disk a token and 18.3 tok/s for one stream before, none and 24.0
// after; read in 50 s. MEMDOORLLM_WARM_TABLE=0 leaves it on the disk.
func warmTable(name string, m *safetensors.MappedRows) {
	if envvar.Getenv("MEMDOORLLM_WARM_TABLE") == "0" {
		return
	}
	n, host := m.Bytes(), hostMemory()
	const gb = 1e9
	if !warms(n, host) {
		if n >= gb {
			fmt.Fprintf(os.Stderr, "memdoorllm: %s (%.1f GB) stays on the disk, a read a row: the host's memory is %.1f GB\n", name, float64(n)/gb, float64(host)/gb)
		}
		return
	}
	go func() {
		t := time.Now()
		m.Warm()
		if n >= gb {
			fmt.Fprintf(os.Stderr, "memdoorllm: %s (%.1f GB) read into the host's memory in %.0f s\n", name, float64(n)/gb, time.Since(t).Seconds())
		}
	}()
}

// warms reports whether a table of n bytes is read into a host of host
// bytes of memory (0: not known).
func warms(n, host int64) bool {
	return host > 0 && float64(n) <= warmShare*float64(host)
}

// hostMemory is the memory this process may use, in bytes: the host's, or
// its control group's limit when that is less. 0 when it cannot be read
// (not Linux).
func hostMemory() int64 {
	var total int64
	if raw, err := os.ReadFile("/proc/meminfo"); err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			if f := strings.Fields(line); len(f) >= 2 && f[0] == "MemTotal:" {
				kb, _ := strconv.ParseInt(f[1], 10, 64)
				total = kb * 1024
			}
		}
	}
	if raw, err := os.ReadFile("/sys/fs/cgroup/memory.max"); err == nil {
		if lim, err := strconv.ParseInt(strings.TrimSpace(string(raw)), 10, 64); err == nil && lim > 0 && (total == 0 || lim < total) {
			total = lim
		}
	}
	return total
}
