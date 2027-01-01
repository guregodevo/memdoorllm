//go:build ggml

package ggml

/*
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
*/
import "C"

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"github.com/guregodevo/memdoorllm/engine"
)

// A decode step built fresh every token costs more than its compute: on
// an H100 the 27B's step was 34 ms of GPU work in a graph rebuilt from
// 5,464 nodes and about 32 ms of recording, building and laying it out,
// while the same graph run again was 14.9 ms, a CUDA graph replayed
// (2026-11-22). ggml replays a graph only when its nodes, their addresses,
// shapes and parameters are those of the last run, so a recorded step
// takes everything that moves from token to token as an input it writes
// before each run:
//   - the token's embedding row, dequantized from the weight's row;
//   - the RoPE position, a [1] tensor;
//   - where the new keys and values go: set_rows at an index input, the
//     value cache kept transposed written element by element, as
//     llama.cpp does;
//   - how much of the caches attention reads: a view of the caches padded
//     to a bucket of replayBucket tokens, the tokens past the step's
//     position masked by an input;
//   - a recurrent layer's state: copied once into a buffer the step
//     overwrites at its end.

// replayBucket is the token multiple a recorded step reads the caches
// padded to: the step is recorded again each time a cache fills one.
const replayBucket = 256

// replayLog (MEMDOORLLM_GGML_REPLAYLOG=1) says why a step is not replayed.
var replayLog = envvar.Getenv("MEMDOORLLM_GGML_REPLAYLOG") == "1"

// spoil marks the step as one that cannot be replayed, and counts it by
// why (engine.NotRecorded).
func (rs *recording) spoil(why string) { rs.spoilAt(why, "") }

// spoilAt is spoil with the numbers of this step, for replayLog: they are
// not part of what is counted.
func (rs *recording) spoilAt(why, detail string) {
	if rs.ok {
		engine.NotRecorded(why)
		if replayLog {
			fmt.Fprintf(os.Stderr, "ggml replay: step at %d not replayed: %s%s\n", rs.offset, why, detail)
		}
	}
	rs.ok = false
}

// callers names the functions that called into a flush, for replayLog.
func callers() string {
	if !replayLog {
		return ""
	}
	pc := make([]uintptr, 8)
	n := runtime.Callers(3, pc)
	fs := runtime.CallersFrames(pc[:n])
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

// replayOnCPU lets the CPU backend record steps too, as MEMDOORLLM_GGML_REPLAY=cpu
// does: for tests, the CPU being deterministic where Metal is not.
var replayOnCPU = false

// replayTest makes BeginStep record whatever the environment says (tests).
var replayTest = false

// padDecode has a plain decode step read the caches the way a recorded one
// does, padded to the bucket and masked: the two then compute the same
// sums in the same order, so a reply is the same whichever of its steps
// were replayed. On where steps are recorded (replayOn), unless
// MEMDOORLLM_GGML_PADDECODE=0; MEMDOORLLM_GGML_PADDECODE=1 turns it on anywhere.
// Off, a padded read and an exact one part by rounding.
func (b *Backend) padDecode() bool {
	switch envvar.Getenv("MEMDOORLLM_GGML_PADDECODE") {
	case "1":
		return true
	case "0":
		return false
	}
	return b.replayOn()
}

// replayPad is the bucket a recorded step reads key cache k and value
// cache v at, or 0 when they are not cache views.
func (k *tensor) replayPad(v *tensor) int {
	n := k.shape[len(k.shape)-2]
	if k.grp == nil || k.grp.base == nil || v.grp == nil || v.grp.base == nil || k.cacheLen != n || v.cacheLen != n {
		return 0
	}
	return min(k.grp.cap, v.grp.cap, (n-1+replayBucket)/replayBucket*replayBucket)
}

// replayOn is whether this backend records decode steps, read at each
// recording: on CUDA by default (the 27B on an RTX 5090 decodes at 60.6
// tok/s with it, 38.5 without, 2026-11-25), MEMDOORLLM_GGML_REPLAY=0 turns it
// off; on another GPU (Metal, not measured) MEMDOORLLM_GGML_REPLAY=1 turns it
// on; on the CPU backend MEMDOORLLM_GGML_REPLAY=cpu.
func (b *Backend) replayOn() bool {
	switch envvar.Getenv("MEMDOORLLM_GGML_REPLAY") {
	case "0":
		return false
	case "1":
		return !b.cpu
	case "cpu":
		return true
	}
	return strings.HasPrefix(b.name, "CUDA")
}

// PrefillChunk is how many tokens of a prompt of tokens are read in one
// forward on CUDA (engine.PrefillChunker): prefillChunkFor, from the room
// the device has and what a prompt token's forward took on this model at
// this prompt's length (chunkFit).
func (b *Backend) PrefillChunk(tokens int) int {
	if !strings.HasPrefix(b.name, "CUDA") {
		return 0
	}
	b.mu.Lock()
	b.measureChunk()
	per, at, slope := b.chunkFit()
	b.mu.Unlock()
	memMu.Lock()
	kept := int64(ownPool.bytes)
	memMu.Unlock()
	// The waiting conversations a layout gives up for its room (askRoom,
	// KeepRoom) are room as well: on an RTX 3090 holding 22.4 of 24 GB
	// after bursts of 40 streams of Qwen4-35B-A3B, a 32k prompt was read
	// in chunks of 256 over the 1.3 GB free, 13.1 s to its first token
	// against 10.2 s in chunks of 1,024, and gave the conversations up
	// all the same (2026-12-23).
	held := b.givable()
	free := b.devFree()
	c := prefillChunkFor(free+held, kept, per, at, tokens, slope)
	b.mu.Lock()
	b.chunk.asked, b.chunk.askedCtx, b.chunk.peak, b.chunk.grow = min(c, tokens), tokens, 0, 0
	b.chunk.cpeak, b.chunk.run, b.chunk.runN = 0, chunkPoint{}, 0
	b.mu.Unlock()
	if memLog {
		fmt.Fprintf(os.Stderr, "ggml alloc: prompt of %d tokens read in chunks of %d, %.1f MiB free, %.1f MiB kept, %.1f MiB of waiting conversations, %.2f MiB a token measured at %d, %d bytes a context token\n",
			tokens, c, float64(free)/(1<<20), float64(kept)/(1<<20), float64(held)/(1<<20), float64(per)/(1<<20), at, slope)
	}
	return c
}

// PrefillChunkRead is engine.PrefillReplanner: the chunk of n tokens that
// brought the prompt to ctx of its tokens is read. Two chunks of one size
// give what a context token adds (the slope); the next chunk is planned as
// PrefillChunk plans a prompt, from what this one took a token and the
// slope to the prompt's end. Before it, a prompt past what was measured
// read in chunks of 256 throughout: 13.1 s to a 32k prompt's first token
// on an RTX 3090 where chunks of 1,024 took 8.3 (2026-12-23).
func (b *Backend) PrefillChunkRead(n, ctx, tokens int) int {
	if !strings.HasPrefix(b.name, "CUDA") || n < 256 {
		return 0
	}
	b.mu.Lock()
	p := b.chunk.cpeak
	b.chunk.cpeak = 0
	b.chunk.readN = max(b.chunk.readN, n)
	readN := b.chunk.readN
	if p == 0 {
		b.mu.Unlock()
		return 0
	}
	if r := b.chunk.run; b.chunk.runN == n && ctx > r.ctx && r.per > 0 {
		b.chunk.slope, b.chunk.slopeOK = max(0, (p-r.per)/int64(n*(ctx-r.ctx))), true
	} else if b.chunk.runN != n {
		b.chunk.run, b.chunk.runN = chunkPoint{ctx, p}, n
	}
	if !b.chunk.slopeOK {
		b.mu.Unlock()
		return 0
	}
	slope := b.chunk.slope
	b.mu.Unlock()
	memMu.Lock()
	kept := int64(ownPool.bytes)
	memMu.Unlock()
	free := b.devFree() + b.givable()
	// A size not read yet is not grown to: its forward is laid out in
	// other slices, which the line from a smaller one does not tell. 8
	// staggered prompts of 8k words, grown from 1,024 to 2,048, found no
	// room for the batch, 2.1 GB free (RTX 3090, 2026-12-23).
	c := min(prefillChunkFor(free, kept, p/int64(n), ctx, tokens, slope), readN)
	if memLog && c != n {
		fmt.Fprintf(os.Stderr, "ggml alloc: prompt at %d of %d tokens read on in chunks of %d, %.1f MiB free with the waiting conversations, %.2f MiB a token, %d bytes a context token\n",
			ctx, tokens, c, float64(free)/(1<<20), float64(p)/float64(n)/(1<<20), slope)
	}
	return c
}

var _ engine.PrefillReplanner = (*Backend)(nil)

// chunkPoint is what a token of a prompt's chunks took, per bytes (the
// largest batch laid out over the chunk's tokens), in a prompt of ctx.
type chunkPoint struct {
	ctx int
	per int64
}

// measureChunk takes what the last prompt's chunks took a token: the
// largest batch laid out since it was asked for, over a chunk's tokens,
// at the prompt's length; the most at each length is kept, for the
// fewest and the most tokens measured. A chunk of 256 counts: a long
// prompt is read in 256 until its line is measured. A prompt under 512
// tokens does not: its batch can be a part of its forward (0.19 MiB a
// token where the others gave 1.00, Qwen4). Called with b.mu held.
func (b *Backend) measureChunk() {
	n, ctx, peak := b.chunk.asked, b.chunk.askedCtx, b.chunk.peak
	b.chunk.asked, b.chunk.askedCtx, b.chunk.peak = 0, 0, 0
	if n < 256 || ctx < 512 || peak == 0 {
		return
	}
	p := chunkPoint{ctx, peak / int64(n)}
	lo, hi := &b.chunk.lo, &b.chunk.hi
	switch {
	case lo.per == 0 || p.ctx < lo.ctx:
		*lo = p
	case p.ctx == lo.ctx:
		lo.per = max(lo.per, p.per)
	}
	switch {
	case hi.per == 0 || p.ctx > hi.ctx:
		*hi = p
	case p.ctx == hi.ctx:
		hi.per = max(hi.per, p.per)
	}
}

// chunkFit is what a chunk's token takes at a prompt's length as measured:
// per at a prompt of at tokens, and slope bytes a token more for each
// token past it: as measured between two chunks of one prompt
// (PrefillChunkRead), else the line through the fewest and the most
// measured; slope -1 while neither is (prefillChunkFor's prior), per 0
// when nothing is. Called with b.mu held.
func (b *Backend) chunkFit() (per int64, at int, slope int64) {
	lo, hi := b.chunk.lo, b.chunk.hi
	if b.chunk.slopeOK {
		return lo.per, lo.ctx, b.chunk.slope
	}
	if lo.per == 0 {
		return 0, 0, -1
	}
	if hi.ctx < 2*lo.ctx {
		return max(lo.per, hi.per), hi.ctx, -1
	}
	return lo.per, lo.ctx, max(0, (hi.per-lo.per)/int64(hi.ctx-lo.ctx))
}

// prefillChunkFor is the largest of 256, 512, 1,024 and 2,048 tokens whose
// forward fits. Measured (per > 0, a token of a prompt of at tokens), a
// chunk's forward is per a token plus slope bytes a token for each prompt
// token past at, and it fits in three quarters of the room: the device's
// free memory and the buffers kept for reuse, which a layout that finds no
// room gives back first. The last quarter is for the prompt's caches and
// ggml's temporaries. Qwen4-35B at 40 streams: 2.5 GB free and 0.9 GB
// kept in a burst, its 1,151-token prompt's forward 1,146 MiB and its
// caches 37.5 MiB; chunks of 2,048, not 512 to 1,024, read a burst of 40
// at 1,392 and 1,421 tok/s against 1,285 and 1,308 (RTX 5090, finding
// 392).
//
// The slope not measured yet (slope < 0), a prompt token counts 256 bytes
// a chunk token, the attention scores of 64 heads that a chunk held before
// its attention went to the flash kernel. Measured on Qwen4-35B-A3B past
// its indexers' budget, that prior read a 32k prompt in chunks of 256 at
// ~100 ms each, where 512 at 5k took the same (RTX 3090, finding 443).
// Not measured at all (the first prompt), a token counts 1 MiB (its
// activations) and the 256 bytes a context token, and the chunk fits in
// half of the free memory, the other half left to the caches the prompt
// fills. The count is generous: the 27B on a 12k-token prompt held 0.4 GB
// more at 1,024 than at 256 and 0.9 GB more at 2,048 (A100, 2026-11-26),
// where this counts 4 and 8 GB; it read 890, 1,088 and 1,115 tokens a
// second.
func prefillChunkFor(free, kept, per int64, at, tokens int, slope int64) int {
	if slope < 0 {
		slope = 256
	}
	perToken := int64(1<<20) + slope*int64(tokens)
	room := free / 2
	if per > 0 {
		perToken = per + slope*int64(max(0, tokens-at))
		room = (free + kept) / 4 * 3
	}
	c := 256
	for c < 2048 && int64(2*c)*perToken <= room {
		c *= 2
	}
	return c
}

func replayOnCPUNow() bool { return replayOnCPU || envvar.Getenv("MEMDOORLLM_GGML_REPLAY") == "cpu" }

// recording is the state of a step being recorded.
type recording struct {
	// be is the backend the step runs on; pipe, when a run is launched
	// ahead (LaunchRows), stages the inputs' writes in pinned memory and
	// queues them on its stream rather than waiting for each.
	be   C.ggml_backend_t
	bk   *Backend // the backend of the devices, for an input's own one
	pipe *stepPipe
	// sync stages a run's input writes when the run is waited for
	// (stageInputs): one slot, free again once the run's results are read.
	sync   *stepPipe
	noSync bool // the device has no pinned memory or events
	offset int
	ok     bool // false once the step cannot be replayed
	pos    *tensor
	row    *tensor            // I32 [1]: the token's row in a key cache
	cols   map[[3]int]*tensor // I32 [m] per (capacity, m, first position): the token's elements in a transposed value cache
	rows   map[int]*tensor    // I32 [1] per first position other than 0: the token's row in a key cache cut at its front
	masks  map[[2]int]*tensor // F32 [bucket] per (bucket, window)
	limit  int                // the least room of the caches the step writes
	carry  []*tensor
	leaves []*tensor // made while recording: the token input
	embeds []embedRecipe

	// A batched step (BeginBatchStep): row j at offs[j], offset is -1.
	offs   []int
	posB   *tensor            // I32 [B]: each row's RoPE position
	colsB  map[[3]int]*tensor // per (row, capacity, m): its elements in a transposed value cache
	masksB map[[3]int]*tensor // F32 [bucket] per (row, bucket, window)
	limits []int              // per row: the least room of the caches it writes
	soft   []int              // per row: limits, less replayAhead where a bucket set it (FitsRows)
	cur    int                // the row the cache appends are for (AppendRow)
	// A pool's inputs: the value elements per (room, m), the mask per
	// (length, window).
	poolCols  map[[2]int]*tensor
	poolMasks map[[2]int]*tensor
	// The rows on and off ([B, 1, 1, 1], 1 and 0) of a step with rows
	// held (RowsOn), nil until asked for.
	onB, offB *tensor
	on        []bool
	// rowIns are the inputs made of the rows' offsets (StepRowInts,
	// StepRowFloats), filled again at each run.
	rowIns []rowInput

	// What a step computes from its position: the distances and the mask
	// of an attention with a relative bias, per (window, extent, first slot,
	// slots),
	// and the model's own tensors (StepFloats).
	rel    map[[4]int]*relInputs
	floats []stepFloats
	// tokIns are the model's own inputs made of the step's tokens
	// (StepTokenFloats), filled again at each run.
	tokIns []tokFloats

	// Over several devices (#448): the segments sealed before the last
	// device's graph, the sends the last one waits for, the carries it
	// copies on other devices after it (post), the cache holds of the
	// segments' writes, the copies made for reads across devices, and
	// whether the segments were computed once for a recording given up.
	segs  []segment
	sends []send
	post  []segment
	// tokSrc, tokDst: the drawn tokens and the token input, on another
	// device, that a run launched ahead copies them to.
	tokSrc, tokDst *C.struct_ggml_tensor
	grps           []*batch
	across         map[acrossKey]*tensor
	crossed        []*tensor
	ran            bool
}

// tokFloats is an input a step fills with f of the tokens it runs on and
// their positions.
type tokFloats struct {
	t *tensor
	f func(toks []int32, offs []int) []float32
}

// StepTokenFloats is f(toks, offs) as a tensor; in a recorded step, an
// input the step fills with f of the tokens and positions of each run
// (engine.TokenInputs): what a model reads of a token on the host (Qwen4's
// n-gram embedding, rows of tables kept on disk).
func (b *Backend) StepTokenFloats(toks []int32, offs []int, f func(toks []int32, offs []int) []float32, shape ...int) engine.Tensor {
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	if rs == nil {
		return b.FromFloats(f(toks, offs), shape...)
	}
	if n := len(toks); (rs.offs == nil && n != 1) || (rs.offs != nil && n != len(rs.offs)) {
		rs.spoil("a token input of other tokens than the step's")
		return b.FromFloats(f(toks, offs), shape...)
	}
	t := b.replayInput(engine.F32, shape...)
	setFloat32(t, f(toks, offs))
	b.mu.Lock()
	rs.tokIns = append(rs.tokIns, tokFloats{t: t, f: f})
	b.mu.Unlock()
	return t
}

// StepLimit says the step being recorded holds only below offset limit
// (engine.StepLimiter): Fits answers no from there, and the step is
// recorded again. Nothing outside a recording.
func (b *Backend) StepLimit(limit int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if rs := b.rec0; rs != nil {
		if rs.offs != nil {
			for j := range rs.limits {
				rs.limits[j] = min(rs.limits[j], limit)
				rs.soft[j] = min(rs.soft[j], limit)
			}
			return
		}
		rs.limit = min(rs.limit, limit)
	}
}

// relInputs are a relative-bias attention's inputs: for each cache slot,
// the bias row of its distance to the query, and whether the query sees it.
type relInputs struct {
	idx, hidden *tensor
}

// stepFloats is a tensor a recorded step fills with f(position).
type stepFloats struct {
	t *tensor
	f func(pos int) []float32
}

// relMask is, for a query at pos over the n cache slots that hold positions
// base..base+n-1: the bias row of each slot (its
// distance, extent from there on) and the mask (-inf on the slots the query
// does not see: the ones after it, and the ones window or more behind it).
func relMask(pos, window, extent, base, n int) ([]int32, []float32) {
	idx, hidden := make([]int32, n), make([]float32, n)
	ninf := float32(math.Inf(-1))
	for j := 0; j < n; j++ {
		d := pos - (base + j)
		idx[j] = int32(extent)
		switch {
		case d < 0 || (window > 0 && d >= window):
			hidden[j] = ninf
		case d < extent:
			idx[j] = int32(d)
		}
	}
	return idx, hidden
}

// at is the offset the cache appends being recorded write at.
func (rs *recording) at() int {
	if rs.offs != nil {
		return rs.offs[rs.cur]
	}
	return rs.offset
}

// embedRecipe is an embedding row the step reads as a leaf: each run
// dequantizes the row of its token into it.
type embedRecipe struct {
	out             *tensor
	w, s, b         *tensor
	groupSize, bits int
}

// recordEmbed keeps an embedding gather of a step being recorded.
func (b *Backend) recordEmbed(out *tensor, gw, gs, gb *gatherRef, groupSize, bits int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if rs := b.rec0; rs != nil {
		if n := len(gw.ids.host); n != 1 && (rs.offs == nil || n != len(rs.offs)) {
			rs.spoil("an embedding of more than one token")
			return
		}
		rs.embeds = append(rs.embeds, embedRecipe{out: out, w: gw.src, s: gs.src, b: gb.src, groupSize: groupSize, bits: bits})
	}
}

// replayInput is a pinned leaf the step writes before each run.
func (b *Backend) replayInput(dt engine.DType, shape ...int) *tensor {
	t := b.newFrom(dt, shape, nil, 0)
	t.pin, t.input = true, true
	return t
}

// setI and setF write a replayed step's input: staged in pinned memory and
// queued on the step's stream while a run is being launched ahead
// (stepPipe), else written and waited for (setInt32, setFloat32).
func (rs *recording) setI(t *tensor, v []int32) {
	if p := rs.stager(); p != nil && len(v) > 0 {
		if at := p.stage(unsafe.Pointer(&v[0]), 4*len(v), rs.devIx(t)); at != nil {
			C.ggml_backend_tensor_set_async(rs.beOf(t), t.t, at, 0, C.size_t(4*len(v)))
			p.feed(t, at, 4*len(v))
			return
		}
		p.fallbacks++
	}
	setInt32(t, v)
}

func (rs *recording) setF(t *tensor, v []float32) {
	if p := rs.stager(); p != nil && len(v) > 0 {
		if at := p.stage(unsafe.Pointer(&v[0]), 4*len(v), rs.devIx(t)); at != nil {
			C.ggml_backend_tensor_set_async(rs.beOf(t), t.t, at, 0, C.size_t(4*len(v)))
			p.feed(t, at, 4*len(v))
			return
		}
		p.fallbacks++
	}
	setFloat32(t, v)
}

// devIx is the index of the device holding the input t over several
// devices, -1 on one.
func (rs *recording) devIx(t *tensor) int {
	if rs.bk != nil && len(rs.bk.devs) > 1 {
		return rs.bk.devOfT(t.t)
	}
	return -1
}

// beOf is the backend of the device holding the input t: the step's own
// on one device, t's over several.
func (rs *recording) beOf(t *tensor) C.ggml_backend_t {
	if rs.bk != nil && len(rs.bk.devs) > 1 {
		if be := rs.bk.beOf(t.t); be != nil {
			return be
		}
	}
	return rs.be
}

// stager is the pipe staging this run's writes: the launch's, or the
// synchronous run's (stageInputs); nil when the writes are waited for.
func (rs *recording) stager() *stepPipe {
	if p := rs.pipe; p != nil && p.staging {
		return p
	}
	if p := rs.sync; p != nil && p.staging {
		return p
	}
	return nil
}

// stageInputs is MEMDOORLLM_GGML_STAGE_INPUTS=1: a replayed step that is
// waited for stages its input writes in pinned memory and queues them on
// its stream before the graph, as a run launched ahead does (stepPipe), not
// each written and waited for: 65 writes, each a copy and a synchronize, a
// step of Inkling 2 Mini at 40 rows (RTX 5090, 2026-12-11).
func stageInputs() bool { return envvar.Getenv("MEMDOORLLM_GGML_STAGE_INPUTS") == "1" }

// fillRun writes a waited-for run's inputs: the tokens, their embeddings
// read on the host, and the rows' inputs at offs. With stageInputs, and no
// run launched ahead, they are staged in the recording's one slot and
// queued on the step's stream: the run reads its results after, which
// waits for the copies, so the slot is free again for the next run.
func (s *step) fillRun(toks []int32, offs []int) {
	rs := s.rs
	fill := func() {
		rs.setI(s.ids, toks)
		for _, e := range rs.embeds {
			rs.setF(e.out, dequantRows(e.w, e.s, e.b, toks, e.groupSize, e.bits))
		}
		for _, in := range rs.tokIns {
			rs.setF(in.t, in.f(toks, offs))
		}
		rs.fillRows(offs)
	}
	s.ids.host = append([]int32(nil), toks...)
	if !stageInputs() || rs.noSync || (rs.pipe != nil && len(rs.pipe.queue) > 0) {
		fill()
		return
	}
	if rs.sync == nil {
		if rs.sync = s.b.newPipe(0); rs.sync == nil {
			rs.noSync = true
			fill()
			return
		}
	}
	rs.sync.used, rs.sync.staging = 0, true
	fill()
	rs.sync.staging, rs.sync.fallbacks = false, 0
}

// stepPipe is what a step launched ahead needs (engine.PipeStep): two
// slots of pinned host memory, each a run's staged input writes and its
// tokens read back, and an event a slot that says when that run is done.
// A slot is filled again only once its run was collected.
type stepPipe struct {
	buf  [2]C.ggml_backend_buffer_t
	base [2]unsafe.Pointer
	ev   [2]C.ggml_backend_event_t
	// on: over several devices, a slot's memory each device pinned, by
	// device (relay.go); base is the pipe's own device's.
	on [2][]unsafe.Pointer
	// tokRelay: a slot's tokens, read back on the last device, relayed to
	// the token input's (LaunchRows).
	tokRelay [2]*relay
	// fed: over several devices, the inputs the host wrote whole for the
	// launch being made, by tensor, at their staged bytes (stagedSends);
	// fedSends counts the sends written from them (pipeLog).
	fed      map[*C.struct_ggml_tensor]unsafe.Pointer
	fedSends int
	// devEv: a run over several devices, an event a slot on each device
	// but the last, after its graphs and carries (LaunchRows).
	devEv   [2][]C.ggml_backend_event_t
	size    int
	head    int   // the tokens' bytes at the front of a slot
	used    int   // bytes staged in the slot being filled
	slot    int   // the slot the next launch fills
	queue   []int // slots launched and not collected, oldest first
	staging bool
	// fallbacks counts the writes of a launch that did not fit the slot
	// and were written and waited for, on another stream (pipeLog).
	fallbacks int
}

// pipeLog is MEMDOORLLM_PIPE_LOG=1 as the batch decoder reads it.
var pipeLog = envvar.Getenv("MEMDOORLLM_PIPE_LOG") == "1"

// pipeSlot is a slot's pinned bytes: a run's inputs are a few hundred
// kilobytes at 20 rows (masks by bucket); a write past them is written and
// waited for.
const pipeSlot = 4 << 20

// stage copies n bytes into the slot being filled, in memory device d
// pinned (-1: the pipe's own), nil when it is full.
func (p *stepPipe) stage(src unsafe.Pointer, n, d int) unsafe.Pointer {
	at := (p.used + 255) &^ 255
	if at+n > p.size {
		return nil
	}
	base := p.base[p.slot]
	if d >= 0 && d < len(p.on[p.slot]) {
		base = p.on[p.slot][d]
	}
	dst := unsafe.Add(base, at)
	copy(unsafe.Slice((*byte)(dst), n), unsafe.Slice((*byte)(src), n))
	p.used = at + n
	return dst
}

// feed notes that the host wrote t whole from at, for the sends that copy
// t to another device: over several devices only.
func (p *stepPipe) feed(t *tensor, at unsafe.Pointer, n int) {
	if len(p.on[p.slot]) == 0 || t.t.view_src != nil || n != int(C.ggml_nbytes(t.t)) {
		return
	}
	if p.fed == nil {
		p.fed = map[*C.struct_ggml_tensor]unsafe.Pointer{}
	}
	p.fed[t.t] = at
}

// newPipe is a stepPipe on b's device, nil where it has no pinned host
// memory or no events.
func (b *Backend) newPipe(rows int) *stepPipe { return b.newPipeOn(b.be, rows) }

// newPipeOn is newPipe with its events on be's device: a step's last.
func (b *Backend) newPipeOn(be C.ggml_backend_t, rows int) *stepPipe {
	if b.cpu {
		return nil
	}
	dev := C.ggml_backend_get_device(be)
	if dev == nil {
		return nil
	}
	buft := C.ggml_backend_dev_host_buffer_type(dev)
	if buft == nil {
		return nil
	}
	p := &stepPipe{size: pipeSlot, head: (4*rows + 255) &^ 255}
	own := -1
	for d := range b.devs {
		if b.devs[d].be == be {
			own = d
		}
	}
	for i := range p.buf {
		if len(b.devs) > 1 && own >= 0 {
			// Over several devices each writes its inputs from memory it
			// pinned itself: a copy from memory another pinned waits
			// behind that one's queue (relay.go).
			for d := range b.devs {
				m := b.pinnedOn(d, p.size)
				p.on[i] = append(p.on[i], m)
				if m == nil {
					p.free()
					return nil
				}
			}
			p.base[i] = p.on[i][own]
		} else if p.buf[i] = C.ggml_backend_buft_alloc_buffer(buft, C.size_t(p.size)); p.buf[i] != nil {
			p.base[i] = C.ggml_backend_buffer_get_base(p.buf[i])
		}
		p.ev[i] = C.ggml_backend_event_new(dev)
		if p.base[i] == nil || p.ev[i] == nil {
			p.free()
			return nil
		}
	}
	return p
}

func (p *stepPipe) free() {
	for i := range p.devEv {
		for _, ev := range p.devEv[i] {
			C.ggml_backend_event_synchronize(ev)
			C.ggml_backend_event_free(ev)
		}
		p.devEv[i] = nil
	}
	for i := range p.buf {
		if p.ev[i] != nil {
			C.ggml_backend_event_synchronize(p.ev[i])
			C.ggml_backend_event_free(p.ev[i])
			p.ev[i] = nil
		}
		if p.buf[i] != nil {
			C.ggml_backend_buffer_free(p.buf[i])
			p.buf[i] = nil
		}
		p.tokRelay[i].free()
		p.tokRelay[i] = nil
		for _, m := range p.on[i] {
			pinnedFree(m)
		}
		p.on[i], p.base[i] = nil, nil
	}
}

func setInt32(t *tensor, v []int32) {
	settle()
	C.ggml_backend_tensor_set(t.t, unsafe.Pointer(&v[0]), 0, C.size_t(4*len(v)))
}

func setFloat32(t *tensor, v []float32) {
	settle()
	C.ggml_backend_tensor_set(t.t, unsafe.Pointer(&v[0]), 0, C.size_t(4*len(v)))
}

// BeginStep starts recording a decode step at offset (engine.StepReplayer).
func (b *Backend) BeginStep(offset int, carry []engine.Tensor) []engine.Tensor {
	if !(b.replayOn() || replayTest) || (b.cpu && !replayOnCPUNow()) {
		return nil
	}
	b.flush()
	b.gdnInPlace() // before the recording: its check flushes
	rs := &recording{be: b.be, bk: b, offset: offset, ok: true, cols: map[[3]int]*tensor{}, masks: map[[2]int]*tensor{}, limit: math.MaxInt}
	rs.pos = b.replayInput(engine.I32, 1)
	rs.row = b.replayInput(engine.I32, 1)
	moved := make([]engine.Tensor, len(carry))
	for i, c := range carry {
		x := as(c)
		t := b.inputOn(x)
		settle()
		C.ggml_backend_tensor_copy(x.t, t.t)
		rs.carry = append(rs.carry, t)
		moved[i] = t
	}
	rs.fill(offset)
	b.mu.Lock()
	b.rec0 = rs
	b.mu.Unlock()
	return moved
}

// fill writes the inputs for a step at offset.
func (rs *recording) fill(offset int) {
	setInt32(rs.pos, []int32{int32(offset)})
	setInt32(rs.row, []int32{int32(offset)})
	for k, t := range rs.cols {
		setInt32(t, colsAt(offset-k[2], k[0], k[1]))
	}
	for off, t := range rs.rows {
		setInt32(t, []int32{int32(offset - off)})
	}
	for k, t := range rs.masks {
		setFloat32(t, maskAt(offset, k[0], k[1]))
	}
	for k, in := range rs.rel {
		idx, hidden := relMask(offset, k[0], k[1], k[2], k[3])
		setInt32(in.idx, idx)
		setFloat32(in.hidden, hidden)
	}
	for _, in := range rs.floats {
		setFloat32(in.t, in.f(offset))
	}
}

// replayCols is the element index input of a transposed value cache of
// capacity tokens written m elements a token, its first token at off. Called with b.mu held.
func (b *Backend) replayCols(capacity, m, off int) *tensor {
	rs := b.rec0
	if rs.offs != nil {
		return b.replayColsRow(rs.cur, capacity, m)
	}
	k := [3]int{capacity, m, off}
	if t, ok := rs.cols[k]; ok {
		return t
	}
	b.mu.Unlock()
	t := b.replayInput(engine.I32, m)
	b.mu.Lock()
	rs.cols[k] = t
	setInt32(t, colsAt(rs.offset-off, capacity, m))
	return t
}

// replayRow is the row input of a key cache whose first token is at
// position off. Called with b.mu held.
func (b *Backend) replayRow(off int) *tensor {
	rs := b.rec0
	if off == 0 {
		return rs.row
	}
	if t, ok := rs.rows[off]; ok {
		return t
	}
	b.mu.Unlock()
	t := b.replayInput(engine.I32, 1)
	b.mu.Lock()
	if rs.rows == nil {
		rs.rows = map[int]*tensor{}
	}
	rs.rows[off] = t
	setInt32(t, []int32{int32(rs.offset - off)})
	return t
}

// replayColsRow is replayCols for row j of a batched step. Called with
// b.mu held.
func (b *Backend) replayColsRow(j, capacity, m int) *tensor {
	rs := b.rec0
	k := [3]int{j, capacity, m}
	if t, ok := rs.colsB[k]; ok {
		return t
	}
	b.mu.Unlock()
	t := b.replayInput(engine.I32, m)
	b.mu.Lock()
	rs.colsB[k] = t
	setInt32(t, colsAt(rs.offs[j], capacity, m))
	return t
}

// colsAt is the elements of the token at offset in a transposed value
// cache of capacity tokens, m elements a token.
func colsAt(offset, capacity, m int) []int32 {
	v := make([]int32, m)
	for i := range v {
		v[i] = int32(offset + capacity*i)
	}
	return v
}

// maskAt is a [n] mask: 0 up to offset, -inf past it, and -inf at or
// before offset-w when w (a sliding window: the w most recent keys) is
// not 0.
func maskAt(offset, n, w int) []float32 {
	v := make([]float32, n)
	for j := range v {
		if j > offset || w > 0 && j <= offset-w {
			v[j] = float32(math.Inf(-1))
		}
	}
	return v
}

// replayMaskRow is replayMask for row j of a batched step. Called without
// b.mu.
func (b *Backend) replayMaskRow(j, n, w int) *tensor {
	b.mu.Lock()
	rs := b.rec0
	t, ok := rs.masksB[[3]int{j, n, w}]
	b.mu.Unlock()
	if ok {
		return t
	}
	t = as(b.FromFloats(make([]float32, n), 1, n))
	t.pin, t.input = true, true // written again at each run
	setFloat32(t, maskAt(rs.offs[j], n, w))
	b.mu.Lock()
	rs.masksB[[3]int{j, n, w}] = t
	b.mu.Unlock()
	return t
}

// BeginBatchStep starts recording a decode step of len(offsets)
// conversations (engine.BatchStepReplayer).
func (b *Backend) BeginBatchStep(offsets []int, carry []engine.Tensor) []engine.Tensor {
	if !(b.replayOn() || replayTest) || (b.cpu && !replayOnCPUNow()) {
		return nil
	}
	b.flush()
	b.gdnInPlace() // before the recording: its check flushes
	B := len(offsets)
	rs := &recording{be: b.be, bk: b, offset: -1, ok: true, cols: map[[3]int]*tensor{}, masks: map[[2]int]*tensor{}, limit: math.MaxInt,
		offs: append([]int(nil), offsets...), colsB: map[[3]int]*tensor{}, masksB: map[[3]int]*tensor{}, limits: make([]int, B),
		poolCols: map[[2]int]*tensor{}, poolMasks: map[[2]int]*tensor{}}
	rs.pos = b.replayInput(engine.I32, 1)
	rs.row = b.replayInput(engine.I32, 1)
	rs.posB = b.replayInput(engine.I32, B)
	for j := range offsets {
		rs.limits[j] = math.MaxInt
	}
	rs.soft = slices.Repeat([]int{math.MaxInt}, B)
	moved := make([]engine.Tensor, len(carry))
	for i, c := range carry {
		x := as(c)
		if (engine.MoveRows || engine.RowPrefix > 0) && ownsBuffer(x) {
			// The stack is the step's carry as it is (MEMDOORLLM_MOVE_ROWS=1):
			// each run writes the new state over it, and the caches lent to
			// it read that. A copy held every row twice while the step was
			// recorded (memdoorllm#95).
			rs.carry = append(rs.carry, x)
			moved[i] = c
			continue
		}
		t := b.inputOn(x)
		settle()
		C.ggml_backend_tensor_copy(x.t, t.t)
		rs.carry = append(rs.carry, t)
		moved[i] = t
	}
	rs.fillRows(offsets)
	b.mu.Lock()
	b.rec0 = rs
	b.mu.Unlock()
	return moved
}

// WriteOver writes src over dst in the graph that computes src
// (engine.OverWriter): a plain batched step's new states over the stacks it
// read. Not while a step is recorded, whose carry EndStep writes.
func (b *Backend) WriteOver(dst, src engine.Tensor) bool {
	d, s := as(dst), as(src)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec0 != nil || b.rec == nil || !ownsBuffer(d) || s.t == nil || s.t.data != nil || s.grp != nil || s.dt != d.dt || numel(s.shape) != numel(d.shape) {
		return false
	}
	b.extra = append(b.extra, C.ggml_cpy(b.rec, s.t, d.t))
	b.extraDeps = append(b.extraDeps, s, d)
	return true
}

// WritePrefix writes src [B, ...] over the first B rows of dst [N, ...] in
// the graph that computes src (engine.PrefixWriter): a step over a
// batch's first rows writes their new states into the stacks. A step
// being recorded keeps the write as one of its nodes.
func (b *Backend) WritePrefix(dst, src engine.Tensor) bool {
	d, s := as(dst), as(src)
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil || !ownsBuffer(d) || s.t == nil || len(s.shape) != len(d.shape) || s.shape[0] > d.shape[0] {
		return false
	}
	for i := 1; i < len(s.shape); i++ {
		if s.shape[i] != d.shape[i] {
			return false
		}
	}
	ctx := b.rec
	per := C.int64_t(numel(d.shape[1:]))
	rows := C.int64_t(s.shape[0])
	into := C.ggml_view_2d(ctx, d.t, per, rows, C.size_t(per)*d.t.nb[0], 0)
	C.ggml_backend_view_init(into)
	from := s.t
	if s.dt != d.dt {
		from = C.ggml_cast(ctx, from, ggmlType(d.dt))
	}
	from = C.ggml_reshape_2d(ctx, contig(ctx, from), per, rows)
	b.extra = append(b.extra, C.ggml_cpy(ctx, from, into))
	b.extraDeps = append(b.extraDeps, s, d)
	return true
}

// ownsBuffer reports whether x is computed into a buffer of its own, the
// whole of it, or a piece of a slab (slab.go): not a view, not a result a
// batch holds.
func ownsBuffer(x *tensor) bool {
	return (x.buf != nil || x.piece != nil) && x.grp == nil && x.t != nil && x.t.data != nil && x.t.view_src == nil && bool(C.ggml_is_contiguous(x.t))
}

// AppendRow names the row the next cache appends are for
// (engine.BatchStepReplayer).
func (b *Backend) AppendRow(j int) {
	b.mu.Lock()
	if rs := b.rec0; rs != nil && rs.offs != nil {
		rs.cur = j
	}
	b.mu.Unlock()
}

// fillRows writes a batched step's inputs, row j at offs[j].
func (rs *recording) fillRows(offs []int) {
	copy(rs.offs, offs)
	p := make([]int32, len(offs))
	for j, o := range offs {
		p[j] = int32(o)
	}
	rs.setI(rs.posB, p)
	for k, t := range rs.colsB {
		rs.setI(t, colsAt(offs[k[0]], k[1], k[2]))
	}
	for k, t := range rs.masksB {
		rs.setF(t, maskAt(offs[k[0]], k[1], k[2]))
	}
	for k, t := range rs.poolCols {
		rs.setI(t, poolColsAt(offs, k[0], k[1]))
	}
	lens := make([]int, len(offs))
	for j, o := range offs {
		lens[j] = o + 1
	}
	for k, t := range rs.poolMasks {
		rs.setF(t, poolMaskAt(lens, k[0], k[1]))
	}
	if rs.onB != nil {
		on, off := rowsOnAt(rs.on)
		rs.setF(rs.onB, on)
		rs.setF(rs.offB, off)
	}
	for _, in := range rs.rowIns {
		in.fill(rs, rs.offs)
	}
}

// rowsOnAt is 1 for each row on and 0 for each held, and its complement.
func rowsOnAt(rows []bool) (on, off []float32) {
	on, off = make([]float32, len(rows)), make([]float32, len(rows))
	for j, r := range rows {
		if r {
			on[j] = 1
		} else {
			off[j] = 1
		}
	}
	return on, off
}

// RowsOn is the rows on and off of a batched step (engine.RowHolder): the
// step's inputs while it is recorded, else tensors of their own.
func (b *Backend) RowsOn(rows []bool) (engine.Tensor, engine.Tensor) {
	B := len(rows)
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	if rs == nil || rs.offs == nil || len(rs.offs) != B {
		on, off := rowsOnAt(rows)
		return b.FromFloats(on, B, 1, 1, 1), b.FromFloats(off, B, 1, 1, 1)
	}
	if rs.onB == nil {
		rs.onB = b.replayInput(engine.F32, B, 1, 1, 1)
		rs.offB = b.replayInput(engine.F32, B, 1, 1, 1)
	}
	rs.on = append(rs.on[:0], rows...)
	on, off := rowsOnAt(rows)
	setFloat32(rs.onB, on)
	setFloat32(rs.offB, off)
	return rs.onB, rs.offB
}

// replayPoolCols is a pool's value element input for a batched step being
// recorded. Called without b.mu.
func (b *Backend) replayPoolCols(room, m int) *tensor {
	b.mu.Lock()
	rs := b.rec0
	t, ok := rs.poolCols[[2]int{room, m}]
	b.mu.Unlock()
	if ok {
		return t
	}
	t = b.replayInput(engine.I32, len(rs.offs)*m)
	setInt32(t, poolColsAt(rs.offs, room, m))
	b.mu.Lock()
	rs.poolCols[[2]int{room, m}] = t
	b.mu.Unlock()
	return t
}

// replayPoolMask is a pool's [B, n] mask input, window w, for a batched
// step being recorded. Called without b.mu.
func (b *Backend) replayPoolMask(n, w int) *tensor {
	b.mu.Lock()
	rs := b.rec0
	t, ok := rs.poolMasks[[2]int{n, w}]
	b.mu.Unlock()
	if ok {
		return t
	}
	B := len(rs.offs)
	t = b.replayInput(engine.F32, B, 1, 1, n)
	lens := make([]int, B)
	for j, o := range rs.offs {
		lens[j] = o + 1
	}
	setFloat32(t, poolMaskAt(lens, n, w))
	b.mu.Lock()
	rs.poolMasks[[2]int{n, w}] = t
	b.mu.Unlock()
	return t
}

// replayMask is the [bucket] mask input: 0 up to the step's position,
// -inf past it. Called without b.mu.
func (b *Backend) replayMask(n, w int) *tensor {
	b.mu.Lock()
	rs := b.rec0
	t, ok := rs.masks[[2]int{n, w}]
	b.mu.Unlock()
	if ok {
		return t
	}
	t = as(b.FromFloats(make([]float32, n), 1, n))
	t.pin, t.input = true, true // written again at each run
	setFloat32(t, maskAt(rs.offset, n, w))
	b.mu.Lock()
	rs.masks[[2]int{n, w}] = t
	b.mu.Unlock()
	return t
}

// recordAppend is appendCache for one token while a step is recorded:
// the token is written with set_rows at the row input, and the cache is
// read as a view padded to the bucket. ok is false when the cache has no
// room for the step, which is then not replayed. Called with b.mu held.
func (b *Backend) recordAppend(grp *batch, tb *tensor, shape []int, axis int) (*tensor, bool) {
	rs := b.rec0
	n := shape[axis] - 1
	bucket := min(grp.cap, (n+replayBucket)/replayBucket*replayBucket)
	if tb.shape[axis] != 1 || n+grp.off != rs.at() || bucket <= n || (rs.offs != nil && grp.off != 0) {
		return nil, false
	}
	if d := b.devOf(&tensor{grp: grp}); len(b.devs) > 1 && d >= 0 && d != b.cur {
		return nil, false // a cache on another device than the step's part (#448)
	}
	if rs.offs != nil {
		rs.limits[rs.cur] = min(rs.limits[rs.cur], bucket)
		rs.soft[rs.cur] = min(rs.soft[rs.cur], bucket)
	} else {
		rs.limit = min(rs.limit, bucket+grp.off)
	}
	base := grp.base
	src := tb.t
	hold := tb
	if base._type == C.GGML_TYPE_Q8_0 {
		src = q8Source(b.rec, tb) // the f16 values: the blocks of the step built afresh
	} else if c := src.src[0]; src.op == C.GGML_OP_CPY && c != nil && c._type == C.GGML_TYPE_F32 {
		// The model's cast of the new keys or values to the cache's f16: the
		// write below takes f32 and rounds to f16 itself, the same values.
		// Written from the cast's source, the cast and the cast back are two
		// nodes a cache the step does not run; the cast's inputs are held in
		// its place.
		src, hold = c, &tensor{deps: tb.deps, via: tb.via}
	}
	var dst, idx *C.struct_ggml_tensor
	if grp.vt {
		// Tokens innermost: element (t, d, h, b) is t + capacity*(d + D*(h + H*b)),
		// and the token's elements in order are its D*H*B values.
		m := numel(tb.shape)
		dst = C.ggml_view_2d(b.rec, base, 1, C.int64_t(numel(shapeOf(base))), base.nb[0], 0)
		C.ggml_backend_view_init(dst)
		src = C.ggml_reshape_2d(b.rec, contig(b.rec, src), 1, C.int64_t(m))
		idx = b.hereLocked(b.replayCols(grp.cap, m, grp.off)).t
	} else {
		dst = base
		idx = b.hereLocked(b.replayRow(grp.off)).t
		if rs.offs != nil {
			// The row's token goes to its position's row: one value of posB,
			// not an input of its own written each run.
			idx = C.ggml_view_1d(b.rec, b.hereLocked(rs.posB).t, 1, C.size_t(4*rs.cur))
			C.ggml_backend_view_init(idx)
		}
	}
	if src._type != C.GGML_TYPE_F32 {
		src = C.ggml_cast(b.rec, src, C.GGML_TYPE_F32)
	}
	b.extra = append(b.extra, C.ggml_set_rows(b.rec, dst, src, idx))
	b.extraDeps = append(b.extraDeps, hold)
	padded := append([]int(nil), shape...)
	padded[axis] = bucket
	out := &tensor{shape: padded, dt: engine.F16, grp: grp, cacheLen: bucket, replay: true}
	memMu.Lock()
	grp.refs++
	memMu.Unlock()
	out.t = b.cacheView(grp, padded)
	return out, true
}

func shapeOf(t *C.struct_ggml_tensor) []int {
	return []int{int(t.ne[3]), int(t.ne[2]), int(t.ne[1]), int(t.ne[0])}
}

// step is a recorded decode step (engine.Step).
type step struct {
	b      *Backend
	be     C.ggml_backend_t // the device of the last graph (the step's only one, on one device)
	rs     *recording
	ctx    *C.struct_ggml_context
	g      *C.struct_ggml_cgraph
	galloc C.ggml_gallocr_t
	ids    *tensor
	logits *tensor
	vocab  int
	// uid: the graph has a uid of its own, so ggml-cuda launches its CUDA
	// graph without comparing its nodes first (staticGraph).
	uid  bool
	held []*tensor
	out  []float32 // Run's logits, read into the same slice every step
	// candIdx, candVal: each row's candN most likely tokens and their
	// logits, nodes of the step (MEMDOORLLM_GGML_TOPK); readCands has a run read
	// them, not the logits, into candIDs and candVals.
	candIdx, candVal *C.struct_ggml_tensor
	candN            int
	readCands        bool
	candIDs          []int32
	candVals         []float32
	// probs: a run can read the candidates' probabilities among every
	// token at each row's temperature (CandidateProbs), computed after it
	// from its logits by candidateProbs, into copies of the logits and the
	// candidates the step keeps (probLogits, probIdx: made at the first).
	probs               bool
	probLogits, probIdx *tensor
	// sampled is each row's token drawn on the device from the candidates
	// (gpuSample), written into the step's token input as well;
	// sampleSet and sampleRing are the rows' settings and last tokens it
	// reads; readSampled has a run read the tokens into tokens.
	sampled               *C.struct_ggml_tensor
	sampleSet, sampleRing *tensor
	readSampled           bool
	tokens                []int32
}

// engine.GPUSample (MEMDOORLLM_GGML_GPU_SAMPLE=1) draws a recorded batched step's
// tokens on the device from its candidates (scripts/ggml-patches/sample.py),
// as the host draws them (qwen.sampleCandidates, the same draw from the
// seed and the position), and writes them into the step's token input: the
// token need not cross to the host before the next step, as in vLLM.
// It is engine.GPUSample, which the batch decoder reads too.

// SetGPUSample sets MEMDOORLLM_GGML_GPU_SAMPLE and returns the value it replaces.
func SetGPUSample(on bool) bool {
	old := engine.GPUSample
	engine.GPUSample = on
	return old
}

// SampleWindow is engine.SampleWindow.
const SampleWindow = engine.SampleWindow

// AbortStep drops a step being recorded whose recording failed partway
// (out of device memory): the ops that follow are computed as usual.
func (b *Backend) AbortStep() {
	b.mu.Lock()
	rs := b.rec0
	b.rec0 = nil
	b.mu.Unlock()
	if rs != nil {
		rs.free()
	}
}

// EndStep ends the recording and computes the step (engine.StepReplayer).
func (b *Backend) EndStep(ids, logits engine.Tensor, next []engine.Tensor) (engine.Step, []float32) {
	b.mu.Lock()
	rs := b.rec0
	b.rec0 = nil
	if rs == nil || !rs.ok || len(next) != len(rs.carry) || b.rec == nil {
		b.mu.Unlock()
		b.runSealed(rs)            // what other devices recorded before
		floats := b.Floats(logits) // computed as recorded, reading the inputs
		if rs != nil {
			rs.free()
		}
		return nil, floats
	}
	ctx, pending, extra, extraDeps, nodes := b.rec, b.pending, b.extra, b.extraDeps, b.recCap
	b.rec, b.pending, b.extra, b.extraDeps = nil, nil, nil, nil
	defer releaseGrps(b.takeGrps())
	b.mu.Unlock()
	// A result the model dropped is one until the collector has run: the
	// step would compute it, and keep its memory apart, on every run. Once
	// a recording.
	runtime.GC()

	tl := as(logits)
	// Every result the model still holds is an output, as a flush makes
	// them: a GPU backend fusing two ops skips writing the first one's
	// buffer unless it is flagged one (flushLocked).
	live := []*tensor{tl}
	for _, p := range pending {
		t := p.strong
		if t == nil {
			t = p.wp.Value()
		}
		if t != nil && t != tl {
			live = append(live, t)
		}
	}
	g := C.ggml_new_graph_custom(ctx, C.size_t(nodes), false)
	for _, e := range extra {
		C.ggml_build_forward_expand(g, e)
	}
	for _, t := range live {
		keep(t.t)
		C.ggml_build_forward_expand(g, t.t)
	}
	var candIdx, candVal *C.struct_ggml_tensor
	candN := TopKCandidates
	if candN > 0 && rs.offs != nil && int(tl.t.ne[0]) >= candN && tl.t.ne[2] == 1 && tl.t.ne[3] == 1 {
		// Each row's candN most likely tokens and their logits
		// (MEMDOORLLM_GGML_TOPK): a run may read these instead of every logit.
		V, rows := tl.t.ne[0], tl.t.ne[1]
		candIdx = C.ggml_top_k(ctx, tl.t, C.int(candN)) // ne (candN, rows)
		topKSelected(candIdx)
		candVal = C.ggml_get_rows(ctx, C.ggml_reshape_3d(ctx, tl.t, 1, V, rows), candIdx) // ne (1, candN, rows)
		keep(candIdx)
		keep(candVal)
		C.ggml_build_forward_expand(g, candIdx)
		C.ggml_build_forward_expand(g, candVal)
	}
	var sampled *C.struct_ggml_tensor
	var sset, sring *tensor
	if candIdx != nil && engine.GPUSample && b.sampleIn() && candN <= 1024 {
		// Each row's token drawn on the device, into the token input the
		// next run reads. The settings start zero: a temperature of zero
		// draws the top candidate until a run writes them.
		rows := int(tl.t.ne[1])
		sset, sring = b.replayInput(engine.I32, rows, 8), b.replayInput(engine.I32, rows, SampleWindow)
		setInt32(sset, make([]int32, 8*rows))
		setInt32(sring, make([]int32, SampleWindow*rows))
		vals := C.ggml_reshape_2d(ctx, candVal, C.int64_t(candN), C.int64_t(rows))
		sampled = C.ggml_argmax(ctx, vals)
		sampled.src[1], sampled.src[2], sampled.src[3] = candIdx, sset.t, sring.t
		sampled.op_params[0] = C.int32_t(0x6a73)
		keep(sampled)
		C.ggml_build_forward_expand(g, sampled)
		if d := b.devOf(as(ids)); len(b.devs) < 2 || d < 0 || d == b.cur {
			C.ggml_build_forward_expand(g, C.ggml_cpy(ctx, sampled, as(ids).t))
		} else {
			// The token input is on another device: a run launched ahead
			// writes there the tokens the run before drew (LaunchRows).
			rs.tokSrc, rs.tokDst = sampled, as(ids).t
		}
	}
	posts := map[int][][2]*tensor{}
	for i, nx := range next {
		x := as(nx)
		if x == rs.carry[i] {
			continue // written in place by the step (gdnInPlace)
		}
		if d := b.devOf(rs.carry[i]); len(b.devs) > 1 && d >= 0 && d != b.cur {
			// A carry on another device: its layer's result, copied there
			// after the last graph. On the CPU no tensor names a device
			// (devOf: -1) and the last graph copies it: taken for another
			// device's, the copy was put in no graph, and every replay
			// read the state the recording began with (#558).
			if b.devOf(x) != d {
				panic(fmt.Sprintf("ggml: a carried state of %v computed on device %d for device %d", x.shape, b.devOf(x), d))
			}
			posts[d] = append(posts[d], [2]*tensor{x, rs.carry[i]})
			continue
		}
		src := x.t
		if x.dt != rs.carry[i].dt {
			src = C.ggml_cast(ctx, src, ggmlType(rs.carry[i].dt))
		}
		C.ggml_build_forward_expand(g, C.ggml_cpy(ctx, src, rs.carry[i].t))
	}
	for d := range len(b.devs) {
		if len(posts[d]) > 0 {
			rs.post = append(rs.post, b.postGraph(d, posts[d]))
		}
	}
	b.jitFuse(g)
	noteGraph(g)
	galloc := C.ggml_gallocr_new(b.buft)
	for !C.ggml_gallocr_alloc_graph(galloc, g) {
		C.ggml_gallocr_free(galloc)
		if b.moreRoom() {
			galloc = C.ggml_gallocr_new(b.buft)
			continue
		}
		C.ggml_free(ctx)
		panic("ggml: no room on the device for a recorded decode step")
	}
	b.noteGalloc(galloc, heldSteps)
	b.mu.Lock()
	b.notePeak(g, galloc, nil)
	b.mu.Unlock()
	s := &step{b: b, be: b.be, rs: rs, ctx: ctx, g: g, galloc: galloc, ids: as(ids), logits: tl, vocab: numel(tl.shape)}
	releaseGrps(rs.grps)
	rs.grps = nil
	for _, sg := range rs.segs {
		s.held = append(s.held, sg.held...)
	}
	s.uid = b.staticGraph(g)
	if candIdx != nil {
		s.candIdx, s.candVal, s.candN = candIdx, candVal, candN
	}
	s.probs = candIdx != nil && CandidateProbs
	if sampled != nil {
		s.sampled, s.sampleSet, s.sampleRing = sampled, sset, sring
	}
	s.ids.pin = true
	for _, l := range rs.leaves {
		l.pin = true
	}
	// The recorded results stay nodes of the step's graph: no later flush
	// may take them, and the inputs they read stay with the step.
	s.held = append(append(s.held, extraDeps...), rs.leaves...)
	if timing && len(rs.segs) > 0 {
		// MEMDOORLLM_GGML_TIMING over several devices: the step's parts.
		var parts []string
		for _, sg := range rs.segs {
			if n := int(C.ggml_graph_n_nodes(sg.g)); n < 40 && len(parts) < 4 {
				parts = append(parts, fmt.Sprintf("%d nodes after %d sends (%s)", n, len(sg.sends), opHist(sg.g)))
				continue
			}
			parts = append(parts, fmt.Sprintf("%d nodes after %d sends", int(C.ggml_graph_n_nodes(sg.g)), len(sg.sends)))
		}
		if n := int(C.ggml_graph_n_nodes(g)); n < 40 {
			parts = append(parts, fmt.Sprintf("%d nodes after %d sends (%s)", n, len(rs.sends), opHist(g)))
		} else {
			parts = append(parts, fmt.Sprintf("%d nodes after %d sends", n, len(rs.sends)))
		}
		parts = append(parts, fmt.Sprintf("%d carry graphs", len(rs.post)))
		fmt.Fprintf(os.Stderr, "ggml replay: a step over %d devices: %s\n", len(b.devs), strings.Join(parts, "; "))
		for _, sg := range rs.segs {
			if x := b.foreignReads(sg.g, sg.be); x != "" {
				fmt.Fprintf(os.Stderr, "ggml replay: a part reads another device's memory: %s\n", x)
			}
		}
		if x := b.foreignReads(g, s.be); x != "" {
			fmt.Fprintf(os.Stderr, "ggml replay: the last part reads another device's memory: %s\n", x)
		}
	}
	return s, s.compute()
}

func (s *step) compute() []float32 { return s.computeInto(make([]float32, s.vocab)) }

// computeInto is compute with the logits read into out.
func (s *step) computeInto(out []float32) []float32 {
	t0 := time.Now()
	replayT.t0 = t0
	settle()
	if !s.b.runParts(s.rs.segs, s.rs.sends, s.be, s.g, s.rs.post) {
		panic("ggml: a recorded decode step failed")
	}
	t1 := time.Now()
	s.b.stats.addGraph(int(C.ggml_graph_n_nodes(s.g)), 0, 0, int64(C.ggml_gallocr_get_buffer_size(s.galloc, 0)), 0, t1.Sub(t0))
	ageOwned()
	if s.readSampled {
		n := int(C.ggml_nelements(s.sampled))
		if len(s.tokens) != n {
			s.tokens = make([]int32, n)
		}
		settle()
		C.ggml_backend_tensor_get(s.sampled, unsafe.Pointer(&s.tokens[0]), 0, C.size_t(4*n))
	} else if s.readCands {
		n := int(C.ggml_nelements(s.candIdx))
		if len(s.candIDs) != n {
			s.candIDs, s.candVals = make([]int32, n), make([]float32, n)
		}
		settle()
		C.ggml_backend_tensor_get(s.candIdx, unsafe.Pointer(&s.candIDs[0]), 0, C.size_t(4*n))
		settle()
		C.ggml_backend_tensor_get(s.candVal, unsafe.Pointer(&s.candVals[0]), 0, C.size_t(4*n))
	} else {
		settle()
		C.ggml_backend_tensor_get(s.logits.t, unsafe.Pointer(&out[0]), 0, C.size_t(4*s.vocab))
	}
	if timing {
		// MEMDOORLLM_GGML_TIMING: a replayed step's graph call and its read of
		// the logits, averaged over a hundred steps, with the time between
		// steps (everything outside the two).
		now := time.Now()
		if !replayT.last.IsZero() {
			replayT.gap += t0.Sub(replayT.last)
		}
		replayT.compute, replayT.read, replayT.n, replayT.last = replayT.compute+t1.Sub(t0), replayT.read+now.Sub(t1), replayT.n+1, now
		if replayT.n == 100 {
			fmt.Fprintf(os.Stderr, "ggml replay: 100 steps of %d nodes: graph call %.2f ms, logits read %.2f ms, between steps %.2f ms (inputs %.2f ms)\n",
				int(C.ggml_graph_n_nodes(s.g)), replayT.compute.Seconds()*10, replayT.read.Seconds()*10, replayT.gap.Seconds()*10, replayT.set.Seconds()*10)
			if n := int(C.ggml_graph_n_nodes(s.g)); !histSeen[-n] {
				histSeen[-n] = true
				fmt.Fprintf(os.Stderr, "ggml replay: %d nodes by op: %s\n", n, opHist(s.g))
			}
			replayT = replayTiming{}
		}
	}
	return out
}

type replayTiming struct {
	compute, read, gap, set time.Duration
	n                       int
	last, t0                time.Time
}

var replayT replayTiming

func (s *step) Fits(offset int) bool { return offset < s.rs.limit }

// EndBatchStep ends the recording of a batched step
// (engine.BatchStepReplayer).
func (b *Backend) EndBatchStep(ids, logits engine.Tensor, next []engine.Tensor) (engine.BatchStep, []float32) {
	s, floats := b.EndStep(ids, logits, next)
	if s == nil {
		return nil, floats
	}
	return s.(*step), floats
}

// FitsRows: every row has room in the caches it writes, and replayAhead
// tokens more where a bucket ends it (engine.BatchStep): a step that runs
// out of room is recorded again a few tokens early, at a step of its own
// rather than between a prompt's slices (FitsRowsNow).
func (s *step) FitsRows(offs []int) bool { return fitsUnder(offs, s.rs.soft) }

// FitsRowsNow: every row has room in the caches it writes, the step to run
// now. Between a prompt's slices a step runs only if it replays
// (qwen.RowsWouldReplay); there the room is the caches', not FitsRows'.
func (s *step) FitsRowsNow(offs []int) bool { return fitsUnder(offs, s.rs.limits) }

func fitsUnder(offs, limits []int) bool {
	for j, o := range offs {
		if o >= limits[j] {
			return false
		}
	}
	return true
}

// replayAhead (MEMDOORLLM_GGML_REPLAY_AHEAD=N) is how many tokens before a
// bucket's end a batched step over pooled caches is recorded again with
// the next bucket. At the end itself the steps between a prompt's slices
// are skipped, since a step that records does not run there: every reply
// waited for the whole prompt, 0.37-0.39 s for 0.19 (the 27B, 20 arrivals
// 0.5 s apart, RTX 5090, finding 166). On by default from 2 streams on the
// Qwen3.5 family at 32 (finding 167).
var replayAhead = func() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_REPLAY_AHEAD"))
	return aheadTokens(n)
}()

// aheadTokens is n as replayAhead: 0 for none, less than a bucket.
func aheadTokens(n int) int {
	if n < 0 || n >= replayBucket {
		return 0
	}
	return n
}

// RunRowsOn is RunRows with the rows on (engine.HeldStep); a step recorded
// without RowsOn reads none.
func (s *step) RunRowsOn(toks []int32, offs []int, on []bool) []float32 {
	if s.rs.onB != nil {
		s.rs.on = append(s.rs.on[:0], on...)
	}
	return s.RunRows(toks, offs)
}

// Candidates is how many a row the step was recorded with, 0 for none
// (engine.CandidateStep).
func (s *step) Candidates() int {
	if s.candIdx == nil {
		return 0
	}
	return s.candN
}

// RunRowsCandidates is RunRows reading each row's candidates, not its
// logits (engine.CandidateStep): ids and vals hold n a row, rows one after
// another, in no order. ok false, nothing run, when the step was recorded
// without them.
// RunRowsCandidatesOn is RunRowsCandidates with rows held
// (engine.HeldCandidateStep): a held row's candidates are not to be read.
func (s *step) RunRowsCandidatesOn(toks []int32, offs []int, on []bool) (ids []int32, vals []float32, n int, ok bool) {
	if s.rs.onB != nil {
		s.rs.on = append(s.rs.on[:0], on...)
	}
	return s.RunRowsCandidates(toks, offs)
}

// CandidateProbs (MEMDOORLLM_GGML_TOPK_PROBS=1, with MEMDOORLLM_GGML_TOPK) has a
// recorded batched step also give its candidates' probabilities among
// every token, at each row's temperature: a row that draws with no top-k
// then draws from its candidates (qwen.sampleCandidateProbs), and reads
// its logits only when the draw falls past them. 40 rows of Inkling 2
// Mini's 201,024 logits drawn at a temperature were 12 ms of a 59 ms step
// on the host, behind a 7.68-CPU limit (RTX 5090, 2026-12-07). They are
// computed after a run that needs them, not in every step: the softmax
// over every logit was 0.11 ms of a 40-row step whose rows draw on the
// device or from a top-k (finding 362).
var CandidateProbs = envvar.Getenv("MEMDOORLLM_GGML_TOPK_PROBS") == "1"

// HasProbs is whether the step was recorded with its candidates'
// probabilities (engine.ProbCandidateStep).
func (s *step) HasProbs() bool { return s.probs }

// RunRowsCandidateProbsOn is RunRowsCandidatesOn reading the candidates'
// probabilities as well, at the rows' 1/temperature invT
// (engine.ProbCandidateStep).
func (s *step) RunRowsCandidateProbsOn(toks []int32, offs []int, on []bool, invT []float32, need bool) (ids []int32, vals, probs []float32, n int, ok bool) {
	if !s.probs || len(invT) != len(toks) {
		return nil, nil, nil, 0, false
	}
	if ids, vals, n, ok = s.RunRowsCandidatesOn(toks, offs, on); !ok || !need {
		return ids, vals, nil, n, ok
	}
	return ids, vals, s.candidateProbs(invT), n, true
}

// candidateProbs is the candidates' probabilities among every token of
// the run before, row j's at 1/temperature invT[j]: the logits and the
// candidates copied out of the step's buffer, then the multiply, softmax
// and gather the step recorded before (the same values), in a flush.
func (s *step) candidateProbs(invT []float32) []float32 {
	b := s.b
	V, rows := int(s.logits.t.ne[0]), int(s.logits.t.ne[1])
	k := int(s.candIdx.ne[0])
	if s.probLogits == nil {
		s.probLogits, s.probIdx = b.newFrom(engine.F32, []int{rows, V}, nil, 0), b.newFrom(engine.I32, []int{rows, k}, nil, 0)
		s.probLogits.pin, s.probIdx.pin = true, true
	}
	lg, ix := s.probLogits, s.probIdx
	probSteps++
	settle()
	C.ggml_backend_tensor_copy(s.logits.t, lg.t)
	C.ggml_backend_tensor_copy(s.candIdx, ix.t)
	temp := as(b.FromFloats(invT, rows, 1))
	out := b.op(engine.F32, []int{rows, k}, []*tensor{lg, ix, temp}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		probs := C.ggml_soft_max(ctx, C.ggml_mul(ctx, lg.t, temp.t))
		return C.ggml_reshape_2d(ctx, C.ggml_get_rows(ctx, C.ggml_reshape_3d(ctx, probs, 1, C.int64_t(V), C.int64_t(rows)), ix.t), C.int64_t(k), C.int64_t(rows))
	})
	return b.Floats(out)
}

// RowLogits is row j's logits of the run before (engine.ProbCandidateStep):
// they stay on the device until the next run.
func (s *step) RowLogits(j int) []float32 {
	V := int(s.logits.t.ne[0])
	out := make([]float32, V)
	settle()
	C.ggml_backend_tensor_get(s.logits.t, unsafe.Pointer(&out[0]), C.size_t(4*V*j), C.size_t(4*V))
	return out
}

// Sampled is how many candidates a row's device draw reads, 0 when the
// step draws on the host (engine.SampleStep).
func (s *step) Sampled() int {
	if s.sampled == nil {
		return 0
	}
	return s.candN
}

// RunRowsSampled is RunRows drawing each row's token on the device
// (engine.SampleStep): set and ring are the rows' settings [B, 8] and last
// tokens [B, SampleWindow], written before the run; it returns the tokens.
func (s *step) RunRowsSampled(toks []int32, offs []int, set, ring []int32) ([]int32, bool) {
	if s.sampled == nil || len(set) != 8*len(toks) || len(ring) != SampleWindow*len(toks) {
		return nil, false
	}
	s.fillRun(toks, offs)
	setInt32(s.sampleSet, set)
	setInt32(s.sampleRing, ring)
	s.readSampled = true
	s.computeInto(nil)
	s.readSampled = false
	sampledSteps++
	return s.tokens, true
}

// Piped is whether the step can be launched ahead (engine.PipeStep): it
// draws its tokens on the device, reads its embeddings there, and its
// device has pinned memory and events.
func (s *step) Piped() bool {
	if s.sampled == nil || len(s.rs.segs) > 0 && !splitAsync || len(s.rs.segs) == 0 && s.NeedsTokens() {
		return false
	}
	if s.rs.pipe == nil {
		s.rs.pipe = s.b.newPipeOn(s.be, int(C.ggml_nelements(s.sampled)))
	}
	return s.rs.pipe != nil
}

// NeedsTokens reports that a run launched ahead must be given its tokens
// (qwen.TokenStepper): it reads inputs the host makes of them (embeddings
// read on the host, a model's own token inputs).
func (s *step) NeedsTokens() bool {
	return len(s.rs.embeds) > 0 || len(s.rs.tokIns) > 0
}

// LaunchRows launches a run without waiting for it (engine.PipeStep): the
// rows at offs, their tokens toks (nil: the ones the run before drew, on
// the device), their settings set and ring (nil: as the runs before left
// them, on the device). The inputs are staged and queued on the step's
// stream, the tokens queued back to pinned memory. false, nothing
// launched, when both slots wait to be collected.
func (s *step) LaunchRows(offs []int, toks, set, ring []int32) bool {
	p := s.rs.pipe
	if p == nil || len(p.queue) == len(p.buf) || slices.Contains(p.queue, p.slot) || toks == nil && s.NeedsTokens() {
		return false
	}
	rows := int(C.ggml_nelements(s.sampled))
	if s.rs.onB != nil {
		// Recorded with rows that can be held: a launched run holds none.
		s.rs.on = s.rs.on[:0]
		for range rows {
			s.rs.on = append(s.rs.on, true)
		}
	}
	p.used, p.staging = p.head, true
	clear(p.fed)
	if toks != nil {
		s.rs.setI(s.ids, toks)
		s.ids.host = append(s.ids.host[:0], toks...)
		for _, e := range s.rs.embeds {
			s.rs.setF(e.out, dequantRows(e.w, e.s, e.b, toks, e.groupSize, e.bits))
		}
		for _, in := range s.rs.tokIns {
			s.rs.setF(in.t, in.f(toks, offs))
		}
	}
	if set != nil {
		s.rs.setI(s.sampleSet, set)
		s.rs.setI(s.sampleRing, ring)
	}
	s.rs.fillRows(offs)
	p.staging = false
	if pipeLog {
		fmt.Fprintf(os.Stderr, "pipe: %.3f ms step %p ggml launch, %d rows, %d bytes staged, %d writes not staged, %d in flight before, toks %v, %d embeddings and %d token inputs made on the host\n", float64(time.Since(pipeT0).Microseconds())/1e3, s, rows, p.used-p.head, p.fallbacks, len(p.queue), toks != nil, len(s.rs.embeds), len(s.rs.tokIns))
	}
	p.fallbacks = 0
	tl := time.Now()
	defer func() { pipeTimes.launch += time.Since(tl) }()
	if len(s.rs.segs) > 0 {
		if toks == nil && s.rs.tokDst != nil {
			// The tokens the run before drew, read back to pinned memory
			// behind it on the last device (the head of its slot), written
			// to the token input's device once that run's event is reached:
			// that device waits for this batch's run alone, not for what
			// another batch queued since on the last one (stagedSends).
			to, prev := s.b.beOf(s.rs.tokDst), p.slot^1
			d := s.b.devOfT(s.rs.tokDst)
			if d >= 0 && d < len(p.on[prev]) && p.tokRelay[prev] == nil {
				p.tokRelay[prev] = s.b.newRelay(d)
			}
			if r := p.tokRelay[prev]; r != nil {
				// Relayed to memory the token input's device pinned.
				if !r.run(p.ev[prev], p.on[prev][d], p.base[prev], 4*rows) {
					panic("ggml: a copy between devices refused")
				}
				C.ggml_backend_event_wait(to, r.done)
				C.ggml_backend_tensor_set_async(to, s.rs.tokDst, p.on[prev][d], 0, C.size_t(4*rows))
			} else {
				C.ggml_backend_event_wait(to, p.ev[prev])
				C.ggml_backend_tensor_set_async(to, s.rs.tokDst, p.base[prev], 0, C.size_t(4*rows))
			}
		} else {
			// The run's first part waits for the run before to end: the
			// parts' results it overwrites are read by the later devices
			// from pinned copies made behind that run's parts.
			C.ggml_backend_event_wait(s.rs.segs[0].be, p.ev[p.slot^1])
		}
		if !s.b.launchParts(s.rs.segs, s.rs.sends, s.be, s.g, s.rs.post, p) {
			panic("ggml: a recorded decode step failed")
		}
		// The other devices' streams marked too: a collected run is done
		// on every device, its carries written.
		if p.devEv[p.slot] == nil {
			for _, d := range s.b.devs {
				if d.be != s.be {
					p.devEv[p.slot] = append(p.devEv[p.slot], C.ggml_backend_event_new(C.ggml_backend_get_device(d.be)))
				}
			}
		}
		i := 0
		for _, d := range s.b.devs {
			if d.be != s.be {
				C.ggml_backend_event_record(p.devEv[p.slot][i], d.be)
				i++
			}
		}
	} else if st := C.ggml_backend_graph_compute_async(s.be, s.g); st != C.GGML_STATUS_SUCCESS {
		panic("ggml: a recorded decode step failed")
	}
	C.ggml_backend_tensor_get_async(s.be, s.sampled, p.base[p.slot], 0, C.size_t(4*rows))
	C.ggml_backend_event_record(p.ev[p.slot], s.be)
	p.queue = append(p.queue, p.slot)
	p.slot ^= 1
	sampledSteps++
	return true
}

// Collect waits for the oldest run launched and not collected and returns
// its tokens (engine.PipeStep), nil when none is.
func (s *step) Collect() []int32 {
	p := s.rs.pipe
	if p == nil || len(p.queue) == 0 {
		return nil
	}
	slot := p.queue[0]
	p.queue = p.queue[1:]
	tw := time.Now()
	C.ggml_backend_event_synchronize(p.ev[slot])
	for _, ev := range p.devEv[slot] {
		C.ggml_backend_event_synchronize(ev)
	}
	if pipeLog {
		fmt.Fprintf(os.Stderr, "pipe: %.3f ms step %p collected after %.3f ms, %d in flight left\n", float64(time.Since(pipeT0).Microseconds())/1e3, s, float64(time.Since(tw).Microseconds())/1e3, len(p.queue))
	}
	pipeTimes.wait += time.Since(tw)
	if pipeTimes.n++; pipeLog && pipeTimes.n == 200 {
		fmt.Fprintf(os.Stderr, "pipe: 200 collected, a launch %.2f ms on the host, a collect %.2f ms waited, %d sends written from the host\n",
			float64(pipeTimes.launch.Microseconds())/200e3, float64(pipeTimes.wait.Microseconds())/200e3, p.fedSends)
		p.fedSends = 0
		pipeTimes.launch, pipeTimes.wait, pipeTimes.n = 0, 0, 0
		if pipeRounds++; pipeRounds == 3 {
			sendLogs = 0 // the sends of a launch in the steady state
		}
	}
	rows := int(C.ggml_nelements(s.sampled))
	return append([]int32(nil), unsafe.Slice((*int32)(p.base[slot]), rows)...)
}

// pipeRounds counts the pipe log's reports.
var pipeRounds int

// pipeT0 is when the process began, for the pipe log's times.
var pipeT0 = time.Now()

// pipeTimes is the host's time in launches and in collects' waits
// (pipeLog, every 200 collects).
var pipeTimes struct {
	launch, wait time.Duration
	n            int
}

// Launched is how many runs wait to be collected (engine.PipeStep).
func (s *step) Launched() int {
	if s.rs.pipe == nil {
		return 0
	}
	return len(s.rs.pipe.queue)
}

// sampledSteps counts the steps whose tokens were drawn on the device.
var sampledSteps int

// candidateSteps counts the steps that read candidates, not every logit;
// probSteps the runs that computed their probabilities after (candidateProbs).
var candidateSteps, probSteps int

// ProbSteps is how many runs computed their candidates' probabilities.
func ProbSteps() int { return probSteps }

// CandidateSteps is how many steps read their rows' candidates: for tests.
func CandidateSteps() int { return candidateSteps }

// SampledSteps is how many steps drew their tokens on the device: for tests.
func SampledSteps() int { return sampledSteps }

func (s *step) RunRowsCandidates(toks []int32, offs []int) (ids []int32, vals []float32, n int, ok bool) {
	if s.candIdx == nil {
		return nil, nil, 0, false
	}
	s.fillRun(toks, offs)
	s.readCands = true
	s.computeInto(nil)
	s.readCands = false
	candidateSteps++
	return s.candIDs, s.candVals, s.candN, true
}

// RunRows computes the batched step for toks[j] at offs[j] (engine.BatchStep).
func (s *step) RunRows(toks []int32, offs []int) []float32 {
	s.fillRun(toks, offs)
	if keepRowLogits {
		// The rows' logits are sampled before the next step reads them
		// again (qwen.ParallelSample): 25.7 MB a step at 32 rows of
		// Inkling 2 Mini, otherwise made and cleared each step.
		if s.out == nil {
			s.out = make([]float32, s.vocab)
		}
		return s.computeInto(s.out)
	}
	return s.compute()
}

// TopKCandidates is MEMDOORLLM_GGML_TOPK=N: a recorded batched step also
// computes each row's N most likely tokens and their logits, which a run
// may read instead of every logit (RunRowsCandidates): 20 rows of the 27B's
// 248,320 logits were 19.9 MB read and sampled on the host every step. The
// host draws from them what it draws from every logit when N is at least
// the top-k plus the repetition penalty's window (qwen.candidatesFor): 20 +
// 64 with the 27B's defaults. 0 (unset) computes none.
var TopKCandidates = func() int {
	n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_TOPK"))
	return max(n, 0)
}()

// topKSelect is whether a TOP_K node selects its rows' k largest values
// by a radix select where the backend's ggml does it (scripts/ggml-patches/
// topk-select.py) instead of sorting each row: the same indices, in
// another order. MEMDOORLLM_GGML_TOPK_SELECT=0 sorts, as ggml does.
var topKSelect = envvar.Getenv("MEMDOORLLM_GGML_TOPK_SELECT") != "0"

// topKSelected asks a TOP_K node for the radix select (topKSelect).
func topKSelected(n *C.struct_ggml_tensor) {
	if topKSelect {
		n.op_params[1] = topKMode
	}
}

// topKMode is the radix select's op_params[1]: 8 selects in two stages (a block a chunk of the row, then a
// block a row over the chunks' candidates, topk-two), 1 in one block a row. MEMDOORLLM_GGML_TOPK_TWO=0 is 1.
var topKMode C.int32_t = func() C.int32_t {
	if envvar.Getenv("MEMDOORLLM_GGML_TOPK_TWO") == "0" {
		return 1
	}
	return 8
}()

// topK is the indices of each row's k largest values of x [rows, cols]
// (ggml_top_k), selected or sorted (topKSelect): for the tests.
func (b *Backend) topK(x engine.Tensor, k int, sel bool) engine.Tensor {
	tx := as(x)
	rows := tx.shape[0]
	return b.op(engine.I32, []int{rows, k}, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		n := C.ggml_top_k(ctx, contig(ctx, f32(ctx, tx)), C.int(k))
		if sel {
			n.op_params[1] = topKMode
		}
		return n
	})
}

// keepRowLogits is MEMDOORLLM_PARALLEL_SAMPLE=1's part here (qwen.ParallelSample).
var keepRowLogits = envvar.Getenv("MEMDOORLLM_PARALLEL_SAMPLE") == "1"

func (s *step) Run(tok int32, offset int) []float32 {
	if timing {
		t := time.Now()
		t0 := &replayT.t0
		*t0 = time.Time{}
		defer func() {
			if !t0.IsZero() {
				replayT.set += t0.Sub(t)
			}
		}()
	}
	setInt32(s.ids, []int32{tok})
	s.ids.host = []int32{tok}
	for _, e := range s.rs.embeds {
		setFloat32(e.out, dequantRows(e.w, e.s, e.b, []int32{tok}, e.groupSize, e.bits))
	}
	for _, in := range s.rs.tokIns {
		setFloat32(in.t, in.f([]int32{tok}, []int{offset}))
	}
	s.rs.fill(offset)
	// One conversation's logits are read and sampled before its next step:
	// the megabyte they take is the step's, not a new one a token.
	if s.out == nil {
		s.out = make([]float32, s.vocab)
	}
	return s.computeInto(s.out)
}

func (s *step) Close() {
	if p := s.rs.pipe; p != nil {
		p.free() // waits for a run still on the device
		s.rs.pipe = nil
	}
	for _, sg := range s.rs.segs {
		freeStages(sg.sends)
	}
	freeStages(s.rs.sends)
	if p := s.rs.sync; p != nil {
		p.free()
		s.rs.sync = nil
	}
	if s.sampleSet != nil {
		s.sampleSet.pin, s.sampleRing.pin = false, false
		s.sampleSet.free()
		s.sampleRing.free()
	}
	freeGalloc(s.galloc)
	C.ggml_free(s.ctx)
	s.ids.pin = false
	for _, l := range s.rs.leaves {
		l.pin = false
	}
	s.b.loose.Store(true) // the next Sweep frees them
	s.rs.free()
}

// free releases the inputs; the carried states stay with their caches.
func (rs *recording) free() {
	rs.freeSegments()
	rs.pos.free()
	rs.row.free()
	for _, t := range rs.cols {
		t.free()
	}
	for _, t := range rs.rows {
		t.free()
	}
	for _, t := range rs.masks {
		t.free()
	}
	for _, in := range rs.rel {
		in.idx.free()
		in.hidden.free()
	}
	for _, in := range rs.floats {
		in.t.free()
	}
	for _, in := range rs.tokIns {
		in.t.free()
	}
	if rs.offs != nil {
		rs.posB.free()
		for _, t := range rs.colsB {
			t.free()
		}
		for _, t := range rs.masksB {
			t.free()
		}
		for _, t := range rs.poolCols {
			t.free()
		}
		for _, t := range rs.poolMasks {
			t.free()
		}
		if rs.onB != nil {
			rs.onB.free()
			rs.offB.free()
		}
		for _, in := range rs.rowIns {
			in.t.free()
		}
	}
}

// CutCache is a cache cut back to its first n tokens where they lie: a
// shorter view of the same buffer, which the next append writes at n
// (engine.CacheCutter). The caller lets the longer view go. False for a
// tensor that is not a cache in a buffer of its own: it is sliced.
//
// A slice of a cache is a view of the cache's memory until something gives
// it its own, and a sweep freed that memory with the longer view once the
// session had let it go: the keys kept read as zeros, and a request asked
// again answered other tokens (DeepSeek V4.1 Flash, 2027-01-01).
func (b *Backend) CutCache(cache engine.Tensor, n int) (engine.Tensor, bool) {
	x := as(cache)
	if x.grp == nil || x.grp.base == nil || x.replay || len(x.shape) != 4 || x.cacheLen != x.shape[2] || n <= 0 || n >= x.cacheLen {
		return nil, false
	}
	shape := padTokens(x.shape, n)
	out := &tensor{shape: shape, dt: x.dt, grp: x.grp, cacheLen: n}
	memMu.Lock()
	x.grp.refs++
	memMu.Unlock()
	b.mu.Lock()
	out.t = b.cacheView(x.grp, shape)
	b.mu.Unlock()
	b.track(out)
	return out, true
}

var _ engine.CacheCutter = (*Backend)(nil)

// CacheView is a cache the recorded step read, viewed at n tokens
// (engine.StepReplayer).
func (b *Backend) CacheView(cache engine.Tensor, n int) engine.Tensor {
	x := as(cache)
	if x.grp != nil {
		n -= x.grp.off // n positions are n - off of the cache's tokens
	}
	if !x.replay || x.grp == nil || n > x.grp.cap || n < 0 {
		return cache
	}
	shape := padTokens(x.shape, n)
	out := &tensor{shape: shape, dt: x.dt, grp: x.grp, cacheLen: n}
	memMu.Lock()
	x.grp.refs++
	memMu.Unlock()
	b.mu.Lock()
	out.t = b.cacheView(x.grp, shape)
	b.mu.Unlock()
	b.track(out)
	return out
}
