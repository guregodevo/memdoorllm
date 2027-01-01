//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-backend.h"
static struct ggml_context * memdoorllm_ctx_new(size_t mem) {
	struct ggml_init_params p = { mem, NULL, true };
	return ggml_init(p);
}
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/guregodevo/memdoorllm/envvar"
)

// MEMDOORLLM_GGML_CTXCHECK=1, a debugging switch: every ggml context freed
// is noted by its memory, and before a graph is expanded the tensors it
// reaches are looked for in that memory. A recorded node whose source's
// context was freed (its Go tensor collected while the node was pending)
// is reported with what freed it, instead of a SIGSEGV inside ggml or the
// driver.
var ctxCheck = envvar.Getenv("MEMDOORLLM_GGML_CTXCHECK") == "1"

type ctxRange struct {
	lo, hi uintptr
	what   string
}

var freedCtxs struct {
	sync.Mutex
	r []ctxRange
}

// newCtx is a no-alloc ggml context of mem bytes; a freed range it reuses
// is forgotten.
func newCtx(mem C.size_t) *C.struct_ggml_context {
	ctx := C.memdoorllm_ctx_new(mem)
	return ctx
}

// freeCtx frees ctx, noting its memory when checking.
func freeCtx(ctx *C.struct_ggml_context, what string) {
	if ctxCheck && ctx != nil {
		lo := uintptr(C.ggml_get_mem_buffer(ctx))
		hi := lo + uintptr(C.ggml_get_mem_size(ctx))
		freedCtxs.Lock()
		freedCtxs.r = append(freedCtxs.r, ctxRange{lo, hi, what})

		freedCtxs.Unlock()
		return // kept: no address is reused, so a report is never a new tensor
	}
	C.ggml_free(ctx)
}

// freeingWhere is the tensor whose buffer is being freed (memMu held).
var freeingWhere string

var freedBufs struct {
	sync.Mutex
	r []ctxRange
}

// noteFreedBuf notes a backend buffer's memory as it is freed, when
// checking; callers(5) names who freed it.
func noteFreedBuf(buf C.ggml_backend_buffer_t, what string) bool {
	if !ctxCheck || buf == nil {
		return false
	}
	lo := uintptr(C.ggml_backend_buffer_get_base(buf))
	hi := lo + uintptr(C.ggml_backend_buffer_get_size(buf))
	freedBufs.Lock()
	freedBufs.r = append(freedBufs.r, ctxRange{lo, hi, what + " (" + freeingWhere + ")"})
	freedBufs.Unlock()
	return true
}

var nodeSites sync.Map // *C.struct_ggml_tensor -> string

// noteNodeSite names the code that recorded node and the nodes under it
// made in the same call (views, conts), when checking.
func noteNodeSite(node *C.struct_ggml_tensor, where string) {
	noteNodeSites(node, where, 0)
}

// noteNodeSites names t and every source under it not named yet, 4 deep: a
// copy of an op's second or third input (a weight's view made contiguous)
// was counted at no line when only the first source was followed.
func noteNodeSites(t *C.struct_ggml_tensor, where string, depth int) {
	if t == nil || depth == 4 {
		return
	}
	if _, ok := nodeSites.Load(t); ok {
		return
	}
	nodeSites.Store(t, where)
	for _, src := range t.src {
		noteNodeSites(src, where, depth+1)
	}
}

// checkFreedData reports each node of g whose source's data lies in a
// buffer freed since the last check, after g is laid out.
func checkFreedData(g *C.struct_ggml_cgraph) {
	freedBufs.Lock()
	rs := freedBufs.r
	freedBufs.Unlock()
	if len(rs) == 0 {
		return
	}
	n := int(C.ggml_graph_n_nodes(g))
	node := make(map[*C.struct_ggml_tensor]bool, n)
	for i := 0; i < n; i++ {
		node[C.ggml_graph_node(g, C.int(i))] = true
	}
	for i := 0; i < n; i++ {
		t := C.ggml_graph_node(g, C.int(i))
		for k := 0; k < C.GGML_MAX_SRC; k++ {
			s := t.src[k]
			if s == nil || s.data == nil {
				continue
			}
			b := s
			for b.view_src != nil {
				b = b.view_src
			}
			if node[s] || node[b] {
				continue // laid out by this graph
			}
			p := uintptr(s.data)
			for _, r := range rs {
				if p >= r.lo && p < r.hi {
					site, _ := nodeSites.Load(t)
					fmt.Fprintf(os.Stderr, "ggml ctxcheck: node %d %s %v made at %v reads (src %d, %s %v) a freed buffer: %s\n", i, opName(t), t.ne, site, k, opName(s), s.ne, r.what)
				}
			}
		}
	}
}

// checkFreedSrcs reports each tensor the roots reach that lies in a freed
// context, and the node that reads it. Called before the graph is expanded.
func checkFreedSrcs(roots []*C.struct_ggml_tensor) {
	freedCtxs.Lock()
	rs := append([]ctxRange(nil), freedCtxs.r...)
	freedCtxs.Unlock()
	freed := func(t *C.struct_ggml_tensor) (string, bool) {
		p := uintptr(unsafe.Pointer(t))
		for i := len(rs) - 1; i >= 0; i-- {
			if p >= rs[i].lo && p < rs[i].hi {
				return rs[i].what, true
			}
		}
		return "", false
	}
	seen := map[*C.struct_ggml_tensor]bool{}
	var walk func(t, from *C.struct_ggml_tensor, j int)
	walk = func(t, from *C.struct_ggml_tensor, j int) {
		if t == nil || seen[t] {
			return
		}
		seen[t] = true
		if what, ok := freed(t); ok {
			fmt.Fprintf(os.Stderr, "ggml ctxcheck: node %s %v reads (src %d) a tensor of a freed context: %s\n", opName(from), from.ne, j, what)
			return
		}
		for k := 0; k < C.GGML_MAX_SRC; k++ {
			walk(t.src[k], t, k)
		}
		walk(t.view_src, t, -1)
	}
	for _, r := range roots {
		walk(r, r, -2)
	}
}

// stackNames is the functions that called the caller, innermost first.
func stackNames(n int) string {
	pc := make([]uintptr, n)
	k := runtime.Callers(3, pc)
	fs := runtime.CallersFrames(pc[:k])
	var out []string
	for {
		f, more := fs.Next()
		out = append(out, f.Function[strings.LastIndex(f.Function, "/")+1:])
		if !more {
			break
		}
	}
	return strings.Join(out, " < ")
}
