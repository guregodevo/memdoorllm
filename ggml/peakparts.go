//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
)

// PeakPart is one result alive when a forward's results took the most
// room: its op, its shape and its bytes in the batch's buffer.
type PeakPart struct {
	Op    string
	Shape [4]int64
	Bytes int64
	Site  string // the code that recorded it, with TraceSites on
}

// PeakParts is what a batch's buffer held at its peak. The graph
// allocator lays the results out in graph order and frees a result after
// the last node that reads it, so its buffer is as large as the results
// alive together at one node: the node whose result reached the top of the
// buffer. Live is their bytes, ByOp the same by op; Buffer past Live is
// the allocator's fragmentation.
type PeakParts struct {
	Buffer, Live int64
	ByOp         map[string]int64
	BySite       map[string]int64 // by op and the code that recorded it, with TraceSites on
	Largest      []PeakPart       // the largest, at most peakLargest
	Nodes        int              // the graph's nodes
}

const peakLargest = 8

// String is the parts for a log line.
func (p PeakParts) String() string {
	ops := make([]string, 0, len(p.ByOp))
	for op := range p.ByOp {
		ops = append(ops, op)
	}
	slices.SortFunc(ops, func(a, b string) int { return cmp.Compare(p.ByOp[b], p.ByOp[a]) })
	var by []string
	for _, op := range ops {
		by = append(by, fmt.Sprintf("%s %.0f", op, float64(p.ByOp[op])/(1<<20)))
	}
	var big []string
	for _, x := range p.Largest {
		at := ""
		if x.Site != "" {
			at = " at " + x.Site
		}
		big = append(big, fmt.Sprintf("%s %v %.0f%s", x.Op, x.Shape, float64(x.Bytes)/(1<<20), at))
	}
	sites := make([]string, 0, len(p.BySite))
	for k := range p.BySite {
		sites = append(sites, k)
	}
	slices.SortFunc(sites, func(a, b string) int { return cmp.Compare(p.BySite[b], p.BySite[a]) })
	var bySite []string
	for _, k := range sites[:min(peakLargest, len(sites))] {
		bySite = append(bySite, fmt.Sprintf("%s %.0f", k, float64(p.BySite[k])/(1<<20)))
	}
	out := fmt.Sprintf("buffer %.0f MiB, %.0f alive at its peak of %d nodes; by op (MiB): %s; the largest: %s",
		float64(p.Buffer)/(1<<20), float64(p.Live)/(1<<20), p.Nodes, strings.Join(by, ", "), strings.Join(big, ", "))
	if len(bySite) > 0 {
		out += "; by the code that recorded them (MiB): " + strings.Join(bySite, ", ")
	}
	return out
}

// peakParts reads g, laid out by a graph allocator whose buffer is size
// bytes, for what its buffer held at its peak.
func peakParts(g *C.struct_ggml_cgraph, size C.size_t, sites map[*C.struct_ggml_tensor]string) PeakParts {
	type key = *C.struct_ggml_tensor
	n := int(C.ggml_graph_n_nodes(g))
	root := func(t key) key {
		for t.view_src != nil {
			t = t.view_src
		}
		return t
	}
	// The batch's buffer: of those as large as the allocator's, the one
	// most of the graph's nodes are in.
	count := map[*C.struct_ggml_backend_buffer]int{}
	for i := range n {
		t := C.ggml_graph_node(g, C.int(i))
		if t.view_src == nil && t.buffer != nil && C.ggml_backend_buffer_get_size(t.buffer) == size {
			count[t.buffer]++
		}
	}
	var buf *C.struct_ggml_backend_buffer
	for b, c := range count {
		if buf == nil || c > count[buf] {
			buf = b
		}
	}
	p := PeakParts{Buffer: int64(size), ByOp: map[string]int64{}, Nodes: n}
	if buf == nil {
		return p
	}
	// Each result in the buffer: the node that makes it (-1 for an input
	// laid out before every node) and the last node that reads it, itself
	// or through a view (n for a result kept past the graph).
	first, last := map[key]int{}, map[key]int{}
	in := func(t key) bool { return t.buffer == buf && t.data != nil }
	use := func(t key, i int) {
		if r := root(t); in(r) {
			if _, ok := first[r]; !ok {
				first[r] = -1
			}
			last[r] = max(last[r], i)
		}
	}
	for i := range n {
		t := C.ggml_graph_node(g, C.int(i))
		if t.view_src == nil && in(t) {
			first[t] = i
			last[t] = max(last[t], i)
		}
		for j := range C.GGML_MAX_SRC {
			if s := t.src[j]; s != nil {
				use(s, i)
			}
		}
		if t.view_src != nil {
			use(t, i)
		}
		if t.flags&C.GGML_TENSOR_FLAG_OUTPUT != 0 {
			use(t, n)
		}
	}
	// The node whose result reached the top of the buffer laid it out at
	// its peak.
	base := uintptr(C.ggml_backend_buffer_get_base(buf))
	at, top := 0, uintptr(0)
	for t, f := range first {
		if end := uintptr(t.data) - base + uintptr(C.ggml_backend_buffer_get_alloc_size(buf, t)); end > top {
			at, top = max(f, 0), end
		}
	}
	// What was alive then, a result in place of another counted once.
	seen := map[unsafe.Pointer]bool{}
	var parts []PeakPart
	for t, f := range first {
		if f > at || last[t] < at || seen[t.data] {
			continue
		}
		seen[t.data] = true
		x := PeakPart{C.GoString(C.ggml_op_desc(t)), [4]int64{int64(t.ne[0]), int64(t.ne[1]), int64(t.ne[2]), int64(t.ne[3])}, int64(C.ggml_backend_buffer_get_alloc_size(buf, t)), sites[t]}
		p.Live += x.Bytes
		p.ByOp[x.Op] += x.Bytes
		if x.Site != "" {
			if p.BySite == nil {
				p.BySite = map[string]int64{}
			}
			p.BySite[x.Op+" at "+x.Site] += x.Bytes
		}
		parts = append(parts, x)
	}
	slices.SortFunc(parts, func(a, b PeakPart) int { return cmp.Compare(b.Bytes, a.Bytes) })
	p.Largest = parts[:min(peakLargest, len(parts))]
	return p
}

// notePeak counts a batch laid out by galloc over g: the largest since
// ResetBatchPeak and since the backend opened, and what each held at its
// peak (BatchPeakParts, ForwardPeak). Called with b.mu held. Read only
// when a batch is the largest yet: a walk of the graph's nodes.
func (b *Backend) notePeak(g *C.struct_ggml_cgraph, galloc C.ggml_gallocr_t, pending []pendingRef) {
	size := C.ggml_gallocr_get_buffer_size(galloc, 0)
	b.forwardSizes.observe(int64(size))
	if size <= b.batchPeak && size <= b.forwardPeak.size {
		return
	}
	var sites map[*C.struct_ggml_tensor]string
	for _, r := range pending {
		if r.site != "" {
			if sites == nil {
				sites = map[*C.struct_ggml_tensor]string{}
			}
			sites[r.node] = r.site
		}
	}
	parts := peakParts(g, size, sites)
	if size > b.batchPeak {
		b.batchPeak, b.batchParts = size, parts
	}
	if size > b.forwardPeak.size {
		b.forwardPeak.size, b.forwardPeak.parts = size, parts
	}
}

// BatchPeakOps is what the largest batch since ResetBatchPeak held at its
// peak, by op, and a line naming its largest results (engine.PeakReader).
func (b *Backend) BatchPeakOps() (map[string]int64, string) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.batchParts.byOp(), b.batchParts.String()
}

// ForwardPeak is the bytes of the largest batch of results laid out since
// the backend opened, by the op of the results alive at its peak, and its
// buffer under "buffer" (engine.PeakReader): what /metrics shows.
func (b *Backend) ForwardPeak() map[string]int64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.forwardPeak.parts.byOp()
}

// byOp is p's bytes by op, with "buffer" its buffer; nil for none.
func (p PeakParts) byOp() map[string]int64 {
	if p.Buffer == 0 {
		return nil
	}
	out := make(map[string]int64, len(p.ByOp)+1)
	for op, v := range p.ByOp {
		out[op] = v
	}
	out["buffer"] = p.Buffer
	return out
}

// TraceSites names, while on, the code that recorded each result, for what
// a forward's peak held (BatchPeakOps): a stack read an op, which a
// measuring run (llm.Analyze) affords and a server does not.
func (b *Backend) TraceSites(on bool) { b.traceSites.Store(on) }

// forwardBounds are the buckets of forwardSizes: 1 MiB to 64 GiB, doubling.
var forwardBounds = func() []int64 {
	var out []int64
	for b := int64(1 << 20); b <= 1<<36; b *= 2 {
		out = append(out, b)
	}
	return out
}()

// sizeHist counts the batches of results a backend laid out by their
// buffer's bytes: since it opened, by bucket (ForwardSizes), and since
// ResetBatchPeak in a sketch of fixed size (BatchSizes).
type sizeHist struct {
	counts []int64 // len(forwardBounds)+1
	sum    int64
	recent engine.QuantileSketch
}

func (h *sizeHist) observe(v int64) {
	if h.counts == nil {
		h.counts = make([]int64, len(forwardBounds)+1)
	}
	i, _ := slices.BinarySearch(forwardBounds, v)
	h.counts[i]++
	h.sum += v
	h.recent.Add(float64(v))
}

// ForwardSizes is every batch of results laid out since the backend
// opened, by its buffer's bytes: counts[i] at most bounds[i], the last past
// every bound (engine.PeakReader).
func (b *Backend) ForwardSizes() (bounds, counts []int64, sum int64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	h := &b.forwardSizes
	counts = make([]int64, len(forwardBounds)+1)
	copy(counts, h.counts)
	return forwardBounds, counts, h.sum
}

// BatchSizes is the batches laid out since ResetBatchPeak by their
// buffer's bytes: their count, quantiles within 1% and largest
// (engine.PeakReader). Like every counter it reads what was run and runs
// nothing: a flush here ran a half-recorded forward left by one out of
// room, out of room again, outside the caller's recover.
func (b *Backend) BatchSizes() engine.QuantileSketch {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.forwardSizes.recent.Clone()
}
