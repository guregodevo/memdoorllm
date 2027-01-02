//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/guregodevo/memdoorllm/envvar"
)

// copiesOn is MEMDOORLLM_GGML_COPIES=1: each graph of 100 nodes and more
// prints the nodes that copy (a cont, a copy or cast, a concat, a repeat),
// their count and bytes by the model's line that made them, the largest
// first, once a node count. AGENTS.md rule 22: the copies of a prompt and
// of a step are counted by model line before a GPU is timed. A trace of
// ops (MEMDOORLLM_GGML_TRACE) does not show the conts an op makes inside.
//
// MEMDOORLLM_GGML_COPIES=count lists every line, the most copies first: a
// decode step's copies are small and many, and each is a kernel (DeepSeek
// V4.1 Flash's step of 4 rows: 393 row copies, finding 491).
var (
	copiesOn      = envvar.Getenv("MEMDOORLLM_GGML_COPIES") == "1" || copiesByCount
	copiesByCount = envvar.Getenv("MEMDOORLLM_GGML_COPIES") == "count"
)

var copiesSeen = map[int]bool{}

// sited names the model's line that made n, a node recorded outside op (a
// cache's write, run first at the flush), when copies are counted.
func sited(n *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	if copiesOn {
		noteNodeSite(n, modelSite())
	}
	return n
}

// copyOp reports whether a node of op copies its source's bytes.
func copyOp(op C.enum_ggml_op) bool {
	switch op {
	case C.GGML_OP_CONT, C.GGML_OP_CPY, C.GGML_OP_DUP, C.GGML_OP_CONCAT, C.GGML_OP_REPEAT:
		return true
	}
	return false
}

// reportCopies prints g's copying nodes by the model line that made them.
func reportCopies(g *C.struct_ggml_cgraph) {
	n := int(C.ggml_graph_n_nodes(g))
	if n < 100 || copiesSeen[n] {
		return
	}
	copiesSeen[n] = true
	type row struct {
		n     int
		bytes int64
	}
	by := map[string]*row{}
	var all row
	for i := 0; i < n; i++ {
		t := C.ggml_graph_node(g, C.int(i))
		if !copyOp(t.op) {
			continue
		}
		site := "?"
		if s, ok := nodeSites.Load(t); ok {
			site = s.(string)
		}
		k := strings.ToLower(C.GoString(C.ggml_op_name(t.op))) + " at " + site
		if by[k] == nil {
			by[k] = &row{}
		}
		nb := int64(C.ggml_nbytes(t))
		by[k].n++
		by[k].bytes += nb
		all.n++
		all.bytes += nb
	}
	keys := make([]string, 0, len(by))
	for k := range by {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if copiesByCount && by[keys[i]].n != by[keys[j]].n {
			return by[keys[i]].n > by[keys[j]].n
		}
		if by[keys[i]].bytes != by[keys[j]].bytes {
			return by[keys[i]].bytes > by[keys[j]].bytes
		}
		return keys[i] < keys[j]
	})
	// The experts' products as ggml-cuda fuses them (fusion.cu): two
	// mul_mat_id of one input and one ids, then the gated-linear op that
	// reads them, one after the other. A product with a node between it
	// and the op runs by itself.
	ids, triples := 0, 0
	for i := 0; i < n; i++ {
		t := C.ggml_graph_node(g, C.int(i))
		if t.op != C.GGML_OP_MUL_MAT_ID {
			continue
		}
		ids++
		if i+2 < n {
			u, h := C.ggml_graph_node(g, C.int(i+1)), C.ggml_graph_node(g, C.int(i+2))
			if u.op == C.GGML_OP_MUL_MAT_ID && h.op == C.GGML_OP_GLU && h.src[0] == t && h.src[1] == u && t.src[1] == u.src[1] && t.src[2] == u.src[2] {
				triples++
			}
		}
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "ggml copies: a graph of %d nodes copies %d times, %.1f MiB\n", n, all.n, float64(all.bytes)/(1<<20))
	if ids > 0 {
		fmt.Fprintf(&sb, "  %d experts' products, %d gate and up pairs with their gated-linear op one after the other (ggml-cuda runs such a pair as one kernel)\n", ids, triples)
	}
	for i, k := range keys {
		if i == 24 && !copiesByCount {
			break
		}
		fmt.Fprintf(&sb, "  %5d  %9.2f MiB  %s\n", by[k].n, float64(by[k].bytes)/(1<<20), k)
	}
	fmt.Fprint(os.Stderr, sb.String())
}
