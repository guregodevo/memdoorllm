//go:build ggml

package ggml

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync"
)

var zzQMOn = os.Getenv("ZZ_QM") == "1"
var zzQMMu sync.Mutex
var zzQMDone = map[int]bool{}

func zzQM(x, w *tensor, bits int) {
	if !zzQMOn || len(x.shape) < 2 {
		return
	}
	rows := 1
	for _, d := range x.shape[:len(x.shape)-1] {
		rows *= d
	}
	if rows != 12 {
		return
	}
	zzQMMu.Lock()
	defer zzQMMu.Unlock()
	if zzQMDone[0] {
		return
	}
	pc := make([]uintptr, 6)
	n := runtime.Callers(3, pc)
	fs := runtime.CallersFrames(pc[:n])
	var where []string
	for {
		f, more := fs.Next()
		name := f.Function[strings.LastIndex(f.Function, "/")+1:]
		where = append(where, fmt.Sprintf("%s:%d", name, f.Line))
		if !more || len(where) == 3 {
			break
		}
	}
	fmt.Fprintf(os.Stderr, "zzqm x=%p xop=%v w=%v bits=%d %s\n", x, x.t != nil && x.t.op != 0, w.shape, bits, strings.Join(where, " < "))
}
