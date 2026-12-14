//go:build ggml

package ggml

import (
	"fmt"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

var zzOn = os.Getenv("ZZ_FREECOUNT") == "1"
var zzMu sync.Mutex
var zzCounts = map[string]int{}

func zzCount(kind string) {
	if !zzOn {
		return
	}
	pcs := make([]uintptr, 6)
	n := runtime.Callers(3, pcs)
	fr := runtime.CallersFrames(pcs[:n])
	key := kind
	for i := 0; i < 4; i++ {
		f, more := fr.Next()
		key += " < " + strings.TrimPrefix(f.Function, "github.com/guregodevo/memdoorllm/")
		if !more {
			break
		}
	}
	zzMu.Lock()
	zzCounts[key]++
	zzMu.Unlock()
}

func init() {
	if !zzOn {
		return
	}
	go func() {
		for range time.Tick(3 * time.Second) {
			zzMu.Lock()
			if len(zzCounts) > 0 {
				type kv struct {
					k string
					v int
				}
				var l []kv
				for k, v := range zzCounts {
					l = append(l, kv{k, v})
				}
				sort.Slice(l, func(i, j int) bool { return l[i].v > l[j].v })
				for _, e := range l[:min(len(l), 14)] {
					fmt.Fprintf(os.Stderr, "zz %6d %s\n", e.v, e.k)
				}
				fmt.Fprintln(os.Stderr, "zz ----")
				zzCounts = map[string]int{}
			}
			zzMu.Unlock()
		}
	}()
}
