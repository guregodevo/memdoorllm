//go:build ggml

package ggml

// #include "ggml.h"
import "C"

import (
	"fmt"
	"os"
	"sort"
)

func zzNorms(g *C.struct_ggml_cgraph) {
	if os.Getenv("ZZ_NORMS") != "1" {
		return
	}
	n := int(C.ggml_graph_n_nodes(g))
	nodes := make([]*C.struct_ggml_tensor, n)
	for i := range nodes {
		nodes[i] = C.ggml_graph_node(g, C.int(i))
	}
	users := map[*C.struct_ggml_tensor][]string{}
	for _, t := range nodes {
		for k := 0; k < C.GGML_MAX_SRC; k++ {
			if s := t.src[k]; s != nil {
				users[s] = append(users[s], C.GoString(C.ggml_op_desc(t)))
				// look through views
				if s.view_src != nil {
					users[s.view_src] = append(users[s.view_src], "via-view:"+C.GoString(C.ggml_op_desc(t)))
				}
			}
		}
	}
	hist := map[string]int{}
	for _, t := range nodes {
		if t.op != C.GGML_OP_RMS_NORM {
			continue
		}
		in := "?"
		if t.src[0] != nil {
			in = C.GoString(C.ggml_op_desc(t.src[0]))
		}
		key := fmt.Sprintf("ne=%dx%dx%dx%d in=%s users=%v", t.ne[0], t.ne[1], t.ne[2], t.ne[3], in, users[t])
		hist[key]++
	}
	var keys []string
	for k := range hist {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return hist[keys[i]] > hist[keys[j]] })
	fmt.Fprintf(os.Stderr, "zz norms: %d nodes\n", n)
	for _, k := range keys {
		fmt.Fprintf(os.Stderr, "zz %4d %s\n", hist[k], k)
	}
}
