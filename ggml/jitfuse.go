//go:build ggml

package ggml

/*
#include "ggml.h"
*/
import "C"

import (
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/guregodevo/memdoorllm/envvar"
)

// The step compiler's first pass: what a graph would fuse. Every family's
// step reaches the backend as one ggml graph (flush); a pass between its
// build and its layout sees all of it, whatever model made it.
//
// MEMDOORLLM_GGML_GRAPHSTAT=1 prints, once for each graph size of 300 nodes
// or more (a decode step), the kernels by op and the fusion it allows:
// a pointwise node whose input is read by it alone (the input then never
// needs memory of its own) joins its producer, and a pointwise group that
// starts at a matmul becomes the matmul's epilogue.

var graphStatOn = envvar.Getenv("MEMDOORLLM_GGML_GRAPHSTAT") == "1"

var graphStatSeen sync.Map // node count → true

type opKind int

const (
	kView opKind = iota // no kernel: a view, a reshape, a no-op
	kPointwise
	kMatmul
	kOther
)

func nodeKind(t *C.struct_ggml_tensor) opKind {
	switch t.op {
	case C.GGML_OP_NONE, C.GGML_OP_VIEW, C.GGML_OP_RESHAPE, C.GGML_OP_PERMUTE, C.GGML_OP_TRANSPOSE:
		return kView
	case C.GGML_OP_ADD, C.GGML_OP_SUB, C.GGML_OP_MUL, C.GGML_OP_DIV, C.GGML_OP_SCALE, C.GGML_OP_SQR, C.GGML_OP_SQRT,
		C.GGML_OP_UNARY, C.GGML_OP_GLU, C.GGML_OP_CLAMP, C.GGML_OP_LOG, C.GGML_OP_SIN, C.GGML_OP_COS:
		return kPointwise
	case C.GGML_OP_MUL_MAT, C.GGML_OP_MUL_MAT_ID:
		return kMatmul
	case C.GGML_OP_TOP_K:
		if t.op_params[1] == 13 { // a JIT node (jit.go)
			return kMatmul
		}
	}
	return kOther
}

func opName(t *C.struct_ggml_tensor) string {
	if t.op == C.GGML_OP_UNARY {
		return "UNARY_" + C.GoString(C.ggml_unary_op_name(C.ggml_get_unary_op(t)))
	}
	return C.GoString(C.ggml_op_name(t.op))
}

// graphStats is the report for g.
func graphStats(g *C.struct_ggml_cgraph) string {
	n := int(C.ggml_graph_n_nodes(g))
	nodes := make([]*C.struct_ggml_tensor, n)
	index := map[*C.struct_ggml_tensor]int{}
	for i := range nodes {
		nodes[i] = C.ggml_graph_node(g, C.int(i))
		index[nodes[i]] = i
	}
	// A view's reads are its source's: follow it to the node that computes.
	var base func(t *C.struct_ggml_tensor) *C.struct_ggml_tensor
	base = func(t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		for t != nil && nodeKind(t) == kView && t.src[0] != nil {
			t = t.src[0]
		}
		if t != nil && t.view_src != nil {
			return base(t.view_src)
		}
		return t
	}
	uses := make([]int, n)
	for _, t := range nodes {
		if nodeKind(t) == kView {
			continue
		}
		for j := 0; j < C.GGML_MAX_SRC; j++ {
			if s := base(t.src[j]); s != nil {
				if i, ok := index[s]; ok {
					uses[i]++
				}
			}
		}
	}
	byOp := map[string]int{}
	kernels := 0
	// group[i]: the node a pointwise node fuses into (its producer's group),
	// or itself.
	group := make([]int, n)
	for i, t := range nodes {
		group[i] = i
		k := nodeKind(t)
		if k == kView {
			continue
		}
		kernels++
		byOp[opName(t)]++
		if k != kPointwise {
			continue
		}
		for j := 0; j < C.GGML_MAX_SRC; j++ {
			s := base(t.src[j])
			if s == nil {
				continue
			}
			p, ok := index[s]
			if !ok || uses[p] != 1 {
				continue
			}
			if pk := nodeKind(nodes[p]); pk == kPointwise || pk == kMatmul {
				group[i] = group[p]
				break
			}
		}
	}
	intoMatmul, pointGroups, pointwise := 0, 0, 0
	for i, t := range nodes {
		if nodeKind(t) != kPointwise {
			continue
		}
		pointwise++
		if group[i] != i {
			if nodeKind(nodes[group[i]]) == kMatmul {
				intoMatmul++
			}
			continue
		}
		pointGroups++
	}
	fused := kernels - pointwise + pointGroups
	// The copies (CONT, CPY) by what could take them: a write into memory
	// the graph does not own (a cache, a state) is the producer's store; a
	// copy read by one kernel is that kernel's strided load; the rest stay.
	consumers := make([][]int, n)
	for i, t := range nodes {
		if nodeKind(t) == kView {
			continue
		}
		for j := 0; j < C.GGML_MAX_SRC; j++ {
			if s := base(t.src[j]); s != nil {
				if p, ok := index[s]; ok {
					consumers[p] = append(consumers[p], i)
				}
			}
		}
	}
	copies, intoStore, intoLoad, copyByConsumer := 0, 0, 0, map[string]int{}
	for i, t := range nodes {
		if t.op != C.GGML_OP_CONT && t.op != C.GGML_OP_CPY {
			continue
		}
		copies++
		if t.op == C.GGML_OP_CPY {
			if d := base(t.src[1]); d != nil {
				if _, inGraph := index[d]; !inGraph {
					intoStore++
					continue
				}
			}
		}
		if len(consumers[i]) == 1 {
			intoLoad++
			copyByConsumer[opName(nodes[consumers[i][0]])]++
		}
	}
	type kv struct {
		k string
		v int
	}
	var ops []kv
	for k, v := range byOp {
		ops = append(ops, kv{k, v})
	}
	sort.Slice(ops, func(i, j int) bool { return ops[i].v > ops[j].v })
	var b strings.Builder
	fmt.Fprintf(&b, "graphstat: %d nodes, %d kernels (%d pointwise); fused: %d kernels (%d pointwise into a matmul's epilogue, %d pointwise groups left)\n",
		n, kernels, pointwise, fused, intoMatmul, pointGroups)
	for i, o := range ops {
		if i == 24 {
			break
		}
		fmt.Fprintf(&b, "  %-22s %5d\n", o.k, o.v)
	}
	// The element-wise ops by the bytes they write, each op's largest
	// shapes (out <- sources) with their counts: what a kernel summary's
	// MUL or SUB was in the graph.
	type shapeKey struct{ op, shape string }
	opBytes, shapeN, shapeBytes := map[string]int64{}, map[shapeKey]int{}, map[shapeKey]int64{}
	ne := func(t *C.struct_ggml_tensor) string {
		if t == nil {
			return "-"
		}
		return fmt.Sprintf("%dx%dx%dx%d", t.ne[0], t.ne[1], t.ne[2], t.ne[3])
	}
	for _, t := range nodes {
		if nodeKind(t) == kView {
			continue
		}
		nb := int64(C.ggml_nbytes(t))
		op := opName(t)
		opBytes[op] += nb
		switch t.op {
		case C.GGML_OP_MUL, C.GGML_OP_SUB, C.GGML_OP_ADD, C.GGML_OP_SCALE, C.GGML_OP_CPY, C.GGML_OP_CONT, C.GGML_OP_GET_ROWS, C.GGML_OP_POOL_2D, C.GGML_OP_DIV, C.GGML_OP_CONCAT:
			k := shapeKey{op, ne(t) + " <- " + ne(t.src[0]) + ", " + ne(t.src[1])}
			shapeN[k]++
			shapeBytes[k] += nb
		}
	}
	var obs []kv
	for k, v := range opBytes {
		obs = append(obs, kv{k, int(v >> 20)})
	}
	sort.Slice(obs, func(i, j int) bool { return obs[i].v > obs[j].v })
	fmt.Fprintf(&b, "graphstat bytes written by op (MiB):")
	for i, o := range obs {
		if i == 16 {
			break
		}
		fmt.Fprintf(&b, " %s %d", o.k, o.v)
	}
	fmt.Fprintln(&b)
	var sks []shapeKey
	for k := range shapeN {
		sks = append(sks, k)
	}
	sort.Slice(sks, func(i, j int) bool { return shapeBytes[sks[i]] > shapeBytes[sks[j]] })
	for i, k := range sks {
		if i == 24 {
			break
		}
		fmt.Fprintf(&b, "  %-10s %4d x  %7.1f MiB  %s\n", k.op, shapeN[k], float64(shapeBytes[k])/(1<<20), k.shape)
	}
	fmt.Fprintf(&b, "graphstat copies: %d; into a cache or state (the producer's store) %d; read by one kernel (its strided load) %d; the rest %d\n",
		copies, intoStore, intoLoad, copies-intoStore-intoLoad)
	var cs []kv
	for k, v := range copyByConsumer {
		cs = append(cs, kv{k, v})
	}
	sort.Slice(cs, func(i, j int) bool { return cs[i].v > cs[j].v })
	for i, o := range cs {
		if i == 12 {
			break
		}
		fmt.Fprintf(&b, "  read by %-22s %5d\n", o.k, o.v)
	}
	return b.String()
}

// noteGraph prints g's report once for its size, with the flag on.
func noteGraph(g *C.struct_ggml_cgraph) {
	if copiesOn {
		reportCopies(g)
	}
	if !graphStatOn {
		return
	}
	n := int(C.ggml_graph_n_nodes(g))
	if n < 300 {
		return
	}
	if _, seen := graphStatSeen.LoadOrStore(n, true); seen {
		return
	}
	fmt.Fprint(os.Stderr, graphStats(g))
}

// ---- the pass: pointwise and copy regions compiled into one kernel each ----

// MEMDOORLLM_GGML_JIT_FUSE=1 (opt-in: Inkling 2 Mini's one stream ran 181
// against 196 tok/s with it, finding 389; its SIGSEGV was a cache write's
// freed destination, finding 393) rewrites each region of pointwise ops and
// copies joined by single-use edges into one JIT kernel: the region's last
// node computes it, reading the region's inputs through their own strides
// (broadcast as ggml broadcasts), the others drop out of the graph. The
// arithmetic is ggml-cuda's own, op for op, under its -use_fast_math, with
// no contraction across ops, so a fused graph gives the same bits.
var (
	jitFuseOn    = envvar.Getenv("MEMDOORLLM_GGML_JIT_FUSE") == "1"
	jitFuseDebug = envvar.Getenv("MEMDOORLLM_GGML_JIT_FUSE_DEBUG") == "1"
	jitFuseDry   = envvar.Getenv("MEMDOORLLM_GGML_JIT_FUSE_DRY") == "1"
)

// jitFuseRegions counts the regions rewritten: a test's proof.
var (
	jitFuseRegions, jitFuseCalls, jitFuseHost, jitFuseNew atomic.Int64
	jitFuseKernels                                        sync.Map // a region's generated text: its kernel
)

func fuseType(t C.enum_ggml_type) bool { return t == C.GGML_TYPE_F32 || t == C.GGML_TYPE_F16 }

// fusable reports whether t can be a region's member; asRoot allows CPY,
// whose write into another tensor's memory must stay a store.
func fusable(t *C.struct_ggml_tensor) (ok, copyOnly bool) {
	if !fuseType(t._type) {
		return false, false
	}
	for j := 0; j < 2; j++ {
		if s := t.src[j]; s != nil && !fuseType(s._type) {
			return false, false
		}
	}
	switch t.op {
	case C.GGML_OP_ADD, C.GGML_OP_SUB, C.GGML_OP_MUL, C.GGML_OP_DIV:
		return t.src[1] != nil, false
	case C.GGML_OP_SCALE, C.GGML_OP_SQR, C.GGML_OP_SQRT, C.GGML_OP_CONT:
		return true, false
	case C.GGML_OP_UNARY:
		switch C.ggml_get_unary_op(t) {
		case C.GGML_UNARY_OP_SILU, C.GGML_UNARY_OP_SIGMOID, C.GGML_UNARY_OP_EXP, C.GGML_UNARY_OP_NEG:
			return true, false
		}
	case C.GGML_OP_CPY:
		return true, true
	}
	return false, false
}

func sameNE(a, b *C.struct_ggml_tensor) bool {
	return a.ne[0] == b.ne[0] && a.ne[1] == b.ne[1] && a.ne[2] == b.ne[2] && a.ne[3] == b.ne[3]
}

func isOutput(t *C.struct_ggml_tensor) bool { return t.flags&C.GGML_TENSOR_FLAG_OUTPUT != 0 }

// jitFuse rewrites g's regions in place and returns how many.
func (b *Backend) jitFuse(g *C.struct_ggml_cgraph) int {
	if !jitFuseOn || !b.JITAvailable() {
		return 0
	}
	if jitFuseDebug {
		t0 := time.Now()
		defer func() {
			el := time.Since(t0)
			c, d := jitFuseCalls.Add(1), jitFuseHost.Add(int64(el))
			if n := int(C.ggml_graph_n_nodes(g)); n >= 1000 {
				fmt.Fprintf(os.Stderr, "jitfuse: a graph of %d nodes: %.2f ms\n", n, float64(el)/1e6)
			}
			if c%50 == 0 {
				fmt.Fprintf(os.Stderr, "jitfuse: %d graphs, %.2f ms of host a graph, %.1f ms in all\n", c, float64(d)/float64(c)/1e6, float64(d)/1e6)
			}
		}()
	}
	n := int(C.ggml_graph_n_nodes(g))
	nodes := make([]*C.struct_ggml_tensor, n)
	index := make(map[*C.struct_ggml_tensor]int, n)
	for i := range nodes {
		nodes[i] = C.ggml_graph_node(g, C.int(i))
		index[nodes[i]] = i
	}
	var base func(t *C.struct_ggml_tensor) *C.struct_ggml_tensor
	base = func(t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		for t != nil && t.view_src != nil {
			t = t.view_src
		}
		return t
	}
	uses := make([]int, n)
	for _, t := range nodes {
		for j := 0; j < C.GGML_MAX_SRC; j++ {
			if s := base(t.src[j]); s != nil {
				if i, ok := index[s]; ok {
					uses[i]++
				}
			}
		}
	}
	// parent[p]: the consumer a producer's value flows into inside a region
	// (each has one use, so at most one), -1 at a region's last node.
	can := make([]bool, n)
	for i, t := range nodes {
		ok, _ := fusable(t)
		can[i] = ok && (t.view_src == nil || t.op == C.GGML_OP_CPY)
	}
	parent := make([]int, n)
	for i := range parent {
		parent[i] = -1
	}
	for c, t := range nodes {
		if !can[c] {
			continue
		}
		for j := 0; j < 2; j++ {
			s := t.src[j]
			if s == nil || (t.op == C.GGML_OP_CPY && j == 1) {
				continue
			}
			p, ok := index[s]
			if !ok || !can[p] || nodes[p].op == C.GGML_OP_CPY || uses[p] != 1 || isOutput(nodes[p]) || !sameNE(nodes[p], t) {
				continue
			}
			parent[p] = c
		}
	}
	regions := map[int][]int{}
	for i := range nodes {
		if !can[i] {
			continue
		}
		r := i
		for parent[r] >= 0 {
			r = parent[r]
		}
		regions[r] = append(regions[r], i)
	}
	if jitFuseDebug && n >= 300 {
		nc, nout, nmulti := 0, 0, 0
		for i, t := range nodes {
			if can[i] {
				nc++
				if isOutput(t) {
					nout++
				}
				if uses[i] != 1 {
					nmulti++
				}
			}
		}
		fmt.Fprintf(os.Stderr, "jitfuse: %d nodes, %d fusable (%d outputs, %d not read once), %d regions\n", n, nc, nout, nmulti, len(regions))
	}
	done := 0
	dead := make([]bool, n)
	roots := make([]int, 0, len(regions))
	for r := range regions {
		roots = append(roots, r)
	}
	sort.Ints(roots)
	for _, r := range roots {
		ms := regions[r]
		if len(ms) < 2 {
			continue
		}
		if b.fuseRegion(nodes, r, ms, base) {
			done++
			if !jitFuseDry {
				for _, m := range ms {
					dead[m] = m != r
				}
			}
		}
	}
	if done > 0 && !jitFuseDry {
		// The members the kernels replaced leave the graph: left as nodes
		// nothing reads, the allocator gave each memory it never freed (a
		// prompt of Qwen4 asked for a 7.9 GB layout, and reclaimed for it
		// every prompt). The graph is emptied and the rest expanded again
		// in their order: each node's sources come before it, so the order
		// is kept, and the leaves are found again.
		C.ggml_graph_clear(g)
		for i, t := range nodes {
			if !dead[i] {
				C.ggml_build_forward_expand(g, t)
			}
		}
		if jitFuseDebug {
			for i, t := range nodes {
				if dead[i] {
					continue
				}
				for j := 0; j < C.GGML_MAX_SRC; j++ {
					s := t.src[j]
					for s != nil {
						if k, ok := index[s]; ok && dead[k] {
							fmt.Fprintf(os.Stderr, "jitfuse: node %d %s %v reads dead member %d %s %v (src %d)\n", i, opName(t), t.ne, k, opName(nodes[k]), nodes[k].ne, j)
						}
						s = s.view_src
					}
				}
				if v := t.view_src; v != nil {
					if k, ok := index[base(v)]; ok && dead[k] {
						fmt.Fprintf(os.Stderr, "jitfuse: node %d %s is a view of dead member %d %s\n", i, opName(t), k, opName(nodes[k]))
					}
				}
			}
		}
	}
	jitFuseRegions.Add(int64(done))
	return done
}

// fuseRegion compiles the region whose last node is nodes[r] (members ms,
// in graph order) and rewrites it; false leaves the graph as it was.
func (b *Backend) fuseRegion(nodes []*C.struct_ggml_tensor, r int, ms []int, base func(*C.struct_ggml_tensor) *C.struct_ggml_tensor) bool {
	sort.Ints(ms)
	rt := nodes[r]
	// A root that writes into another tensor's memory (a CPY) keeps that
	// tensor as its last source, unread by the kernel: the allocator reaches
	// it through view_src, and a graph without it as a node or leaf
	// overflowed the allocator's hash set (ggml-impl.h:373, Qwen3.5-9B).
	maxLeaves := 10
	if rt.view_src != nil {
		maxLeaves = 9
	}
	// A region has a few members and leaves: slices, searched, not maps.
	var leaves, done []*C.struct_ggml_tensor
	var names []string
	general := false
	inside := func(t *C.struct_ggml_tensor) bool {
		for _, m := range ms {
			if nodes[m] == t {
				return true
			}
		}
		return false
	}
	var src strings.Builder
	typeName := func(t C.enum_ggml_type) string {
		if t == C.GGML_TYPE_F16 {
			return "h"
		}
		return "f"
	}
	operand := func(s *C.struct_ggml_tensor) (string, bool) {
		for i, d := range done {
			if d == s {
				return names[i], true
			}
		}
		if bs := base(s); bs != nil && inside(bs) {
			return "", false // a view of a member: its memory is not written
		}
		k := slices.Index(leaves, s)
		if k < 0 {
			if len(leaves) == maxLeaves {
				return "", false
			}
			for d := 0; d < 4; d++ {
				if s.ne[d] == 0 || rt.ne[d]%s.ne[d] != 0 {
					return "", false
				}
			}
			k = len(leaves)
			leaves = append(leaves, s)
			// How a leaf is read, fixed at compile time: at the flat
			// index (contiguous, the region's shape), at i0 (a contiguous
			// row over the rows), or by its four strides.
			var at string
			switch {
			case contiguous(s) && sameNE(s, rt):
				at = fmt.Sprintf("id * %d", C.ggml_type_size(s._type))
			case contiguous(s) && s.ne[0] == rt.ne[0] && s.ne[1] == 1 && s.ne[2] == 1 && s.ne[3] == 1:
				at = fmt.Sprintf("(id %% n0) * %d", C.ggml_type_size(s._type))
			default:
				general = true
				at = fmt.Sprintf("(i0 %% a.ne[%[1]d][0]) * a.nb[%[1]d][0] + (i1 %% a.ne[%[1]d][1]) * a.nb[%[1]d][1] + (i2 %% a.ne[%[1]d][2]) * a.nb[%[1]d][2] + (i3 %% a.ne[%[1]d][3]) * a.nb[%[1]d][3]", k)
			}
			fmt.Fprintf(&src, "\t\tconst float L%d = mdj_ld%s(a.src[%d] + %s);\n", k, typeName(s._type), k, at)
		}
		return fmt.Sprintf("L%d", k), true
	}
	for pos, m := range ms {
		t := nodes[m]
		if !sameNE(t.src[0], t) {
			return false // a CPY or CONT that reshapes: read by its own coordinates only
		}
		x, ok := operand(t.src[0])
		if !ok {
			return false
		}
		var e string
		switch t.op {
		case C.GGML_OP_ADD, C.GGML_OP_SUB, C.GGML_OP_MUL, C.GGML_OP_DIV:
			y, ok := operand(t.src[1])
			if !ok {
				return false
			}
			// The _rn intrinsics are never contracted with a neighbour:
			// each op rounds as its own kernel did.
			if t.op == C.GGML_OP_DIV {
				e = x + " / " + y
			} else {
				e = map[C.enum_ggml_op]string{C.GGML_OP_ADD: "__fadd_rn", C.GGML_OP_SUB: "__fsub_rn", C.GGML_OP_MUL: "__fmul_rn"}[t.op] + "(" + x + ", " + y + ")"
			}
		case C.GGML_OP_SCALE:
			s, bias := math.Float32frombits(uint32(t.op_params[0])), math.Float32frombits(uint32(t.op_params[1]))
			e = fmt.Sprintf("fmaf(__int_as_float(0x%08x), %s, __int_as_float(0x%08x))", math.Float32bits(s), x, math.Float32bits(bias))
		case C.GGML_OP_SQR:
			e = "__fmul_rn(" + x + ", " + x + ")"
		case C.GGML_OP_SQRT:
			e = "sqrtf(" + x + ")"
		case C.GGML_OP_CONT, C.GGML_OP_CPY:
			e = x
		case C.GGML_OP_UNARY:
			switch C.ggml_get_unary_op(t) {
			case C.GGML_UNARY_OP_SILU:
				e = fmt.Sprintf("%[1]s / (1.0f + expf(-%[1]s))", x)
			case C.GGML_UNARY_OP_SIGMOID:
				e = fmt.Sprintf("1.0f / (1.0f + expf(-%s))", x)
			case C.GGML_UNARY_OP_EXP:
				e = "expf(" + x + ")"
			case C.GGML_UNARY_OP_NEG:
				e = "-" + x
			}
		}
		if e == "" {
			return false
		}
		v := fmt.Sprintf("v%d", pos) // by place in the region: the same region anywhere is one source
		if t._type == C.GGML_TYPE_F16 && m != r {
			e = "__half2float(__float2half(" + e + "))" // the unfused graph rounds here
		}
		src.WriteString("\t\tconst float " + v + " = " + e + ";\n")
		done, names = append(done, t), append(names, v)
	}
	last := names[len(names)-1]
	store := fmt.Sprintf("*(float *) o = %s;", last)
	if rt._type == C.GGML_TYPE_F16 {
		store = fmt.Sprintf("*(__half *) o = __float2half(%s);", last)
	}
	total := int64(rt.ne[0]) * int64(rt.ne[1]) * int64(rt.ne[2]) * int64(rt.ne[3])
	idx := "int"
	if total >= 1<<31 {
		idx = "mdj_i64"
	}
	coords, out := "", "id * "+fmt.Sprint(C.ggml_type_size(rt._type))
	if general || !contiguous(rt) {
		coords = "\t\tconst IDX i0 = id % n0, i1 = id / n0 % n1, i2 = id / n0 / n1 % n2, i3 = id / n0 / n1 / n2;\n"
		if !contiguous(rt) {
			out = "i0 * a.nb[MDJ_DST][0] + i1 * a.nb[MDJ_DST][1] + i2 * a.nb[MDJ_DST][2] + i3 * a.nb[MDJ_DST][3]"
		}
	}
	sig := idx + "\x00" + coords + "\x00" + out + "\x00" + store + "\x00" + src.String()
	var k *JITKernel
	if c, ok := jitFuseKernels.Load(sig); ok {
		k = c.(*JITKernel)
	}
	if k == nil {
		body := `#include <cuda_fp16.h>
	typedef ` + idx + ` IDX;
	static __device__ __forceinline__ float mdj_ldf(const char * p) { return *(const float *) p; }
	static __device__ __forceinline__ float mdj_ldh(const char * p) { return __half2float(*(const __half *) p); }
	extern "C" __global__ void __launch_bounds__(256) mdj_fuse(const mdj_args a) {
		MDJ_WAIT();
		MDJ_LAUNCH_NEXT();
		const IDX n0 = a.ne[MDJ_DST][0], n1 = a.ne[MDJ_DST][1], n2 = a.ne[MDJ_DST][2];
		const IDX total = n0 * n1 * n2 * (IDX) a.ne[MDJ_DST][3];
		(void) n1; (void) n2;
		for (IDX id = (IDX) blockIdx.x * blockDim.x + threadIdx.x; id < total; id += (IDX) gridDim.x * blockDim.x) {
	` + coords + src.String() + `		char * o = a.dst + ` + out + `;
			` + store + `
		}
	}
	`
		// ggml-cuda is built with -use_fast_math: expf is __expf, a division
		// the approximate one, denormals flushed, a*b+c inside one op an FMA.
		if jitFuseDebug {
			fmt.Fprintf(os.Stderr, "jitfuse new region %d:\n%s", jitFuseNew.Add(1), src.String())
		}
		var err error
		k, err = b.JIT(JITSource{Name: "mdj_fuse", Body: body, Options: []string{"--use_fast_math"}})
		if err != nil {
			jitMoEWarn(err)
			return false
		}
		jitFuseKernels.Store(sig, k)
	}
	if jitFuseDry {
		return true // a measurement: the pass's host work alone
	}
	grid := int((total + 255) / 256)
	grid = min(grid, 170*16)
	// The last node becomes the kernel, keeping its type, shape, strides
	// and memory (a CPY's is its destination's); the others compute
	// nothing and read nothing.
	rt.op = C.GGML_OP_TOP_K
	for i := range rt.op_params {
		rt.op_params[i] = 0
	}
	rt.op_params[1] = 13
	rt.op_params[2] = C.int32_t(k.id)
	rt.op_params[3], rt.op_params[4], rt.op_params[5] = C.int32_t(max(1, grid)), 1, 1
	rt.op_params[6], rt.op_params[7] = 256, 1
	for j := range rt.src {
		rt.src[j] = nil
	}
	for j, l := range leaves {
		rt.src[j] = l
	}
	if rt.view_src != nil {
		rt.src[len(leaves)] = rt.view_src
	}
	for _, m := range ms {
		if m == r {
			continue
		}
		t := nodes[m]
		t.op = C.GGML_OP_NONE
		for j := range t.src {
			t.src[j] = nil
		}
	}
	return true
}

// contiguous: t's elements lie one after another in its own order.
func contiguous(t *C.struct_ggml_tensor) bool { return bool(C.ggml_is_contiguous(t)) }
