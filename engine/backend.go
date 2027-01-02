// Package engine defines the backend-agnostic tensor interface that model code
// is written against. The concrete kernel library (MLX-C today) lives behind
// this interface as a swappable implementation, so replacing or adding a
// backend never touches the model forward passes.
//
// The model is graph-building, not eager: op methods RECORD nodes and return
// handles; nothing computes until Eval/Floats forces it. That keeps the
// interface indirection free of per-op cost — the heavy work batches at eval.
package engine

import (
	"time"

	"github.com/guregodevo/memdoorllm/envvar"
)

// DType is the element type of a Tensor.
type DType int

const (
	F32 DType = iota
	F16
	BF16
	I32
	U32
	U8
)

// Tensor is an opaque, lazily-evaluated handle into a backend.
type Tensor interface {
	Shape() []int
}

// HostKeeper moves a tensor's bytes to host memory and back, for what is
// kept but seldom read (a sliding layer's window at a mark). ToHost
// returns nil for a tensor it cannot make again as it was.
type HostKeeper interface {
	ToHost(t Tensor) HostCopy
	FromHost(h HostCopy) Tensor
}

// DeviceMemory reports the device's free bytes, -1 when the backend
// cannot tell (the CPU).
type DeviceMemory interface{ DeviceFree() int64 }

// Reclaimer is a backend that gives its device back what nothing holds now,
// not when the collector finds it, and returns the bytes then free.
type Reclaimer interface{ Reclaim() int64 }

// LayoutMeter is a backend that tells the memory its graphs take: LaidOut is
// the largest since the call before, which asked for it with more.
type LayoutMeter interface{ LaidOut(more bool) int64 }

// ConvUpdater convolves one decode token a row with the row's stored conv
// inputs and shifts them in place, in one op: pool [N, K-1, width] holds the
// stored inputs, x's rows the new ones at x[..., off:off+width], w is the
// conv's [width, K, 1] weight, slots (int32 [B], nil for rows 0..B-1) names
// each row's slot in pool, a negative slot a row to skip; an f32 slots of B
// elements is instead the rows on (1) and the rows to skip (0), row b in
// slot b. A skipped row's result is 0 and its stored inputs stay. The
// result is [B, 1, width], before the
// activation; nil when the backend cannot here, and the caller joins,
// convolves and cuts as before.
type ConvUpdater interface {
	ConvUpdate(pool, x Tensor, off, width int, w, slots Tensor) Tensor
}

// GatedDeltaDecoder runs one decode token a row of a gated delta net layer
// with the scan's inputs prepared in one op and its output finished in
// another, the same values as the separate ops. GatedDeltaDecode: conv
// [B, 1, 2*Hk*D + Hv*D] the conv's output after its SiLU, whole's rows the
// fused projection with the decay's input at offA and the write's at offB,
// state [N >= B, Hv, D, D] (the first B rows of a stack of more), on the
// rows on and held (nil: every row on) -> y [B, 1, Hv, D], the new state
// (state itself when written in place); ok false when the backend cannot
// here. GatedDeltaOutput: silu(z) * RMSNorm(y, w, eps), z at
// offZ of whole's rows -> [1, B, Hv, D]; nil when it cannot.
type GatedDeltaDecoder interface {
	GatedDeltaDecode(conv, whole Tensor, offA, offB int, dtBias, negA, state, on Tensor, Hk, Hv, D int) (y, st Tensor, ok bool)
	GatedDeltaOutput(y, whole Tensor, offZ int, w Tensor, eps float32, Hv, D int) Tensor
}

// GatedDeltaPrompter runs a prompt's tokens through a gated delta net
// layer's conv, SiLU, q and k norm, gates and scan, the conv's inputs read
// where they lie in the fused projection whole: tail the stored conv inputs,
// newTail a buffer of its own the last ones are written into, state the
// recurrent state -> y [1, S, Hv, D] and the new state; ok false when the
// backend cannot here.
type GatedDeltaPrompter interface {
	GatedDeltaPrompt(whole, tail, newTail, w Tensor, offA, offB int, dtBias, negA, state Tensor, Hk, Hv, D int) (y, st Tensor, ok bool)
}

// Zeroer makes a tensor of zeros where the backend keeps it (a memset on the
// device), with no host buffer to fill and copy from (Zeros).
type Zeroer interface {
	Zeros(dt DType, shape ...int) Tensor
}

// Zeros is an f32 tensor of zeros: b's own when it is a Zeroer, else copied
// from host memory. A 27B conversation's first prompt began from 48 zero
// states of 3 MiB, each made in Go and copied to the GPU, ~0.9 ms each
// (RTX 5090, 2026-12-01).
func Zeros(b Backend, shape ...int) Tensor {
	if z, ok := b.(Zeroer); ok {
		return z.Zeros(F32, shape...)
	}
	n := 1
	for _, d := range shape {
		n *= d
	}
	return b.FromFloats(make([]float32, n), shape...)
}

// HostCopy is a tensor's bytes in host memory (HostKeeper).
type HostCopy interface{ Size() int }

// AsyncEvaler is implemented by backends that can schedule evaluation without
// blocking the caller, so the decode loop can build the next step while the GPU
// works on the current one. Optional; callers fall back to Eval.
type AsyncEvaler interface {
	AsyncEval(ts ...Tensor)
}

// RawReader is implemented by backends that can report a tensor's dtype and
// download its raw bytes at native precision. Needed to serialize KV caches
// without a lossy/bloating float32 round trip; pairs with FromRaw on restore.
// Optional capability interface (same pattern as Sweeper/AsyncEvaler).
type RawReader interface {
	DTypeOf(t Tensor) DType
	Bytes(t Tensor) []byte
}

// KVAppender is implemented by backends that write a step's keys or values
// into a buffer kept with spare room, as mlx-lm's KVCache does, instead of
// concatenating a new cache every step: a concatenation copies the whole
// cache, every layer, every token.
type KVAppender interface {
	// AppendKV writes x [B, H, L, D] into buf at token n (axis 2), growing
	// buf when it has no room (buf nil: a new one; then view, if set, is
	// copied in first), and returns the buffer and its first n+L tokens.
	AppendKV(buf, view Tensor, n int, x Tensor) (newBuf, newView Tensor)
}

// CacheCutter is implemented by backends that cut a cache back to a prefix
// where it lies: no copy of what is kept, and the next append writes after
// it in the same buffer.
type CacheCutter interface {
	// CutCache is cache [B, H, L, D] at its first n tokens, the longer one
	// let go by the caller; false when cache is not cut in place.
	CutCache(cache Tensor, n int) (Tensor, bool)
}

// PoolWriter is a pool that writes k [B, Hk, 1, D] at row j's slot idx[j]
// (ints), after the writes before it in the step: where a step's own
// results go other than at its tokens.
type PoolWriter interface {
	WriteAt(k, idx Tensor)
}

// BlockKeyer is a pool of keys [rows, 1, room, D] that keys, in one pass,
// the block of r keys each of a step's rows ends at its token offsets[j]
// (a token at r-1 past a multiple of r): the block's mean, RMS-normed by w
// and eps, rotated over its first ropeDims dimensions (NEOX halves) at the
// block's index times r with base, written over the block's last key,
// after the step's writes before it. Rows whose token ends no block are
// left. False when it cannot, nothing done (Qwen4's Indexer.poolStep).
type BlockKeyer interface {
	KeyBlocks(offsets []int, r int, w Tensor, eps float32, ropeDims int, base float32) bool
}

// RowGatherer is a backend that takes one row of each batch entry: x [B,
// N, M] and idx [B] (ints) -> [B, 1, M], entry j's row idx[j], as f32.
type RowGatherer interface {
	RowsAt(x, idx Tensor) Tensor
}

// MaskedAttention is a prompt chunk's attention under a mask of the keys
// each query reads (an indexer's pick), in one op that holds no scores:
// q [1, H, L, D] over k, v [1, Hk, T, D] and mask [L, T] of 0 and -Inf ->
// [1, H, L, Dv]; ok false where the backend has no such op for these
// shapes, the caller then computing the scores itself. keep is the most
// keys a query reads (an indexer's budget and its unfinished block), 0
// when not known: a backend may then read only the keys a query keeps.
type MaskedAttention interface {
	SDPAMasked(q, k, v Tensor, scale float32, mask Tensor, keep int) (out Tensor, ok bool)
}

// TokenLayout is a backend whose rotation and masked attention read a
// prompt chunk's queries as the projection leaves them, [1, L, H, D], and
// give that layout back: no move to [1, H, L, D] and back, each a copy of
// the queries (AGENTS.md rule 22; llama.cpp rotates and attends so).
// RoPETokens is RoPE (freqs nil) or RoPEFreqs at offset..offset+L;
// SDPAMaskedTokens is MaskedAttention's SDPAMasked -> [1, L, H, Dv].
type TokenLayout interface {
	RoPETokens(x Tensor, dims int, traditional bool, base, scale float32, offset int, freqs Tensor) Tensor
	SDPAMaskedTokens(q, k, v Tensor, scale float32, mask Tensor, keep int) (out Tensor, ok bool)
}

// IndexScorer is a backend with an indexer's scores as one op that holds
// no score a head: L queries q [L, IH, D] over n keys k [n, 1, D] with the
// heads' weights w [1, L, IH] (f32) -> [L, n] (f32), the sum over heads of
// w · relu(q · k) (ggml's lightning indexer, as llama.cpp's DeepSeek V4);
// ok false where the backend's device has no such op.
type IndexScorer interface {
	IndexScores(q, k, w Tensor) (s Tensor, ok bool)
}

// IndexScoresFor is an IndexScorer that says, before a forward, whether
// its device takes queries of heads heads of dim values: what a plan of a
// prompt's memory counts (the op holds no score a head).
type IndexScoresFor interface {
	CanIndexScores(heads, dim int) bool
}

// MaskedAttentionFor says before any node is made whether SDPAMasked has
// an op for L queries of H heads over T keys of kvh heads, d wide: a
// caller that must join or pad its keys for the op does not when there is
// none.
type MaskedAttentionFor interface {
	CanSDPAMasked(H, kvh, L, T, d int) bool
}

// ScoredRouter is a backend whose Route (RelAttention) takes the score of
// a logit by name: idx [1, L, k], the k largest of score(logit) + bias,
// and weights [1, L, k], the score of each chosen logit over the sum of
// its row's chosen, times scale. Nil, nil where it has none.
type ScoredRouter interface {
	RouteScored(logits, bias Tensor, k int, scale float32, kind int) (idx, weights Tensor)
}

// A router's scores (ScoredRouter).
const (
	RouteSigmoid      = 0 // sigmoid(logit)
	RouteSqrtSoftplus = 1 // sqrt(softplus(logit))
)

// StepAttention is a backend with one op for a decode step's attention
// over keys gathered for each row, the values the keys: row j of q
// [1, H, B, d] over keys [B, N, d] under mask [B, N] of 0 and -Inf, with
// the sinks set (SetSinks) -> [B, 1, H, d]. ok false where it has none
// for these shapes (CanSDPAStep says so before any node is made).
type StepAttention interface {
	CanSDPAStep(H, N, d int) bool
	SDPAStep(q, keys Tensor, scale float32, mask Tensor) Tensor
}

// RowAttention is a backend that runs one decode step's attention for B
// conversations as one op (a batched decode step): q [B, H, 1, D] and,
// for conversation j, its cache's keys and values ks[j], vs[j]
// [1, Hk, Lj, D] -> [B, H, 1, Dv], each row over all its keys.
type RowAttention interface {
	SDPARows(q Tensor, ks, vs []Tensor, scale float32) Tensor
	// RoPEPositions is RoPE over x [B, H, L, D], token i at position pos[i].
	RoPEPositions(x Tensor, dims int, traditional bool, base, scale float32, pos []int) Tensor
}

// WindowAttention is a backend whose attention ops read a sliding window:
// each query only the w most recent keys up to its own (Gemma's, Mistral's
// windowed layers). SDPAWindow is SDPA's; SDPARowsWindow is
// RowAttention's.
type WindowAttention interface {
	SDPAWindow(q, k, v Tensor, scale float32, causal bool, w int) Tensor
	SDPARowsWindow(q Tensor, ks, vs []Tensor, scale float32, w int) Tensor
}

// windowCut is the token multiple a prompt's window is cut at: a whole number
// of the store's blocks, and of the 256 keys ggml-cuda's flash attention reads
// at a time, so that a query's keys stay in the tiles they were in.
const windowCut = 256

var cutWindow = envvar.Getenv("MEMDOORLLM_CUT_WINDOW") != "0"

// SetCutWindow sets MEMDOORLLM_CUT_WINDOW from now on and returns the value it
// replaces: for tests and measurements.
func SetCutWindow(on bool) bool {
	old := cutWindow
	cutWindow = on
	return old
}

// WindowFrom is the first of T tokens an attention over the last keep of them
// is given: at most windowCut-1 more than it reads. 0, all of them, for keep 0.
// (MEMDOORLLM_CUT_WINDOW=0: always all of them, the attention masks the rest).
func WindowFrom(T, keep int) int {
	if keep <= 0 || T <= keep || !cutWindow {
		return 0
	}
	return (T - keep) / windowCut * windowCut
}

// WindowPool is a Pool whose attention reads a sliding window: row j only
// the last w of its first lens[j] keys.
type WindowPool interface {
	AttendWindow(q Tensor, lens []int, w int, scale float32) Tensor
}

// SSMScanner is a backend with Mamba-2's selective scan as one op. For each
// row b, head h and token t, with d = softplus(dt[b, t, h]) and g the head's
// group (h / (H/G)):
//
//	S = exp(d * A[h]) S + d * x[b, t, h] ⊗ B[b, t, g]
//	y[b, t, h] = S · C[b, t, g]
//
// x [B, T, H, P], dt [B, T, H] (the bias added, not softplus'd), A [H],
// B and C [B, T, G, N], state [B, H, P, N] f32 -> y [B, T, H, P] and the
// new state. ok is false when the backend cannot run these sizes.
type SSMScanner interface {
	SSMScan(x, dt, A, B, C, state Tensor) (y, newState Tensor, ok bool)
}

// RowRoPE is a backend whose RoPE reads a decode step's rows where the
// projection left them: x [1, B, H, D], row j at position pos[j], with no
// permuted copy on the way in or out.
type RowRoPE interface {
	RoPERows(x Tensor, dims int, traditional bool, base, scale float32, pos []int) Tensor
}

// HeadRoPE is a backend whose RoPE turns the dims values of a head from
// offs on and leaves the others where they are, forward or back (the
// inverse turn): every RoPE made inside rope is that one. A model whose
// rotated values are a head's last ones (DeepSeek V4.1's) is then rotated
// in place, as llama.cpp's graph does (ggml_rope_set_offset,
// ggml_rope_ext_back), where it was moved to the front and back by a slice
// and a concat each way.
type HeadRoPE interface {
	RoPEWithin(offs int, back bool, rope func() Tensor) Tensor
}

// RowRoPEFreqs is RowAttention's and RowRoPE's RoPE with explicit per-dim
// frequencies, as RoPEFreqs (theta_i = pos*scale/freqs[i]): a scaled RoPE
// (Llama 3's, linear) in a batched step.
type RowRoPEFreqs interface {
	RoPEPositionsFreqs(x Tensor, dims int, traditional bool, scale float32, pos []int, freqs Tensor) Tensor
	RoPERowsFreqs(x Tensor, dims int, traditional bool, scale float32, pos []int, freqs Tensor) Tensor
}

// ValueCache is a backend that keeps an attention value cache in a layout of
// its own: AppendValues is Concat along the token axis (2) for it.
type ValueCache interface {
	AppendValues(cache, x Tensor) Tensor
}

// CacheReserver is a backend that makes a key/value cache once, at the size
// the request will reach, instead of growing it while the prompt is read.
type CacheReserver interface {
	// ReserveCache sizes the caches made from now on for tokens positions.
	ReserveCache(tokens int)
}

// StepReplayer is a backend that records a one-token decode step once and
// runs the same graph again for the tokens after it: what changes from
// token to token (the token, its position, where the caches are written,
// how much of them attention reads) is an input of the graph, not its
// shape. ggml implements it on a GPU, where a graph run again is a CUDA
// graph replayed.
type StepReplayer interface {
	// BeginStep starts recording the step at offset. carry are the states
	// the step reads and replaces (a recurrent layer's conv tail and
	// state); each is copied into a buffer of its own, returned in order,
	// that the forward pass reads instead and the step overwrites in place.
	// It returns nil when this backend does not replay now.
	BeginStep(offset int, carry []Tensor) []Tensor
	// EndStep ends the recording. ids is the step's [1] token input,
	// logits its output, next[i] the state that replaces carry[i]. It
	// computes the step and returns its last-position logits, and the step
	// to replay; the step is nil when the recording cannot be replayed (it
	// was computed all the same, and next[i] are the states).
	EndStep(ids, logits Tensor, next []Tensor) (Step, []float32)
	// CacheView is a cache tensor the recorded step read, viewed at n
	// tokens: the cache's real length after the step's runs.
	CacheView(cache Tensor, n int) Tensor
}

// KVPooler is a backend that keeps B conversations' keys and values of one
// attention layer in one buffer while they decode together: a batched
// step's attention for the layer is then a few ops for every row.
type KVPooler interface {
	// PoolKV copies conversation j's keys ks[j] and values vs[j]
	// [1, hk, Lj, d|dv] (nil: none yet) into a pool of room tokens a row.
	// dv 0 is a pool of keys alone: its values are nil in every call.
	PoolKV(ks, vs []Tensor, hk, d, dv, room int) Pool
}

// Pool is B conversations' keys and values of one attention layer.
type Pool interface {
	Rows() int
	Room() int
	// Tensors hold the pool (for Pin/Unpin).
	Tensors() []Tensor
	// Append writes k, v [B, hk, 1, d|dv] at row j's token at[j].
	Append(k, v Tensor, at []int)
	// Attend is attention for q [B, H, 1, d], row j over its first lens[j]
	// keys -> [B, H, 1, dv].
	Attend(q Tensor, lens []int, scale float32) Tensor
	// Row is conversation j's keys and values at n tokens [1, hk, n, ·],
	// as caches of its own.
	Row(j, n int) (k, v Tensor)
}

// PositionsRoPE is RoPE with token i of x [..., L, D] at pos[i], pos an
// I32 tensor [L]: positions a recorded step holds as an input (StepRowInts)
// rather than its own position.
type PositionsRoPE interface {
	RoPEAt(x Tensor, dims int, traditional bool, base, scale float32, pos Tensor) Tensor
}

// MaskedPool is a Pool whose attention takes a mask of its own beside the
// rows' lengths: extra [B, n] is added to row j's mask over its first keys,
// n at least the keys read (an indexer's pick).
type MaskedPool interface {
	AttendMasked(q Tensor, lens []int, scale float32, extra Tensor) Tensor
}

// StridedScorer is a backend that scores q [B, H, D] against rows off,
// off+r, ... (n of them) of each of the first B rows of a pool's keys x
// [rows, 1, room, D], read where they lie: [B, H, n] in f32. An indexer's
// blocks kept in their last slot (qwen35's Indexer.Pooled) scored with no
// copy of them.
type StridedScorer interface {
	StridedScores(q, x Tensor, r, off, n int) Tensor
}

// SlotGatherer is a backend that takes, for each of the first B rows of a
// pool's keys x [rows, 1, room, D], its slots idx [B, m] (ints) of the slots
// off, off+r, ...: [B, m, D] in f32, read where they lie. A step reads the
// few keys it attends over (a window's, an indexer's picks) and no other;
// the slots are a step's input or its own picks, so the step is recorded.
// RoPEAtFreqs is PositionsRoPE's RoPEAt with explicit frequencies (as
// RoPEFreqs): rows rotated at positions that are not the step's own.
type SlotGatherer interface {
	GatherSlots(x Tensor, r, off int, idx Tensor) Tensor
	RoPEAtFreqs(x Tensor, dims int, traditional bool, scale float32, pos, freqs Tensor) Tensor
}

// PlainNorm is a backend with an RMS norm that takes no weight: x over the
// root of its last axis's mean square. A norm the model gives no weight
// was RMSNorm by a weight of ones, a read of the ones and a product by 1 a
// row (AGENTS.md rule 22): the same values.
type PlainNorm interface {
	RMSNormPlain(x Tensor, eps float32) Tensor
}

// HalfSlotGatherer is a SlotGatherer that gives a step's keys as the pools
// hold them, in f16: slots idx [B, m] of the pool keys x, then, when more
// is given, slots picks [B, k] of the slots off, off+r, ... of the pool
// more, side by side [B, m+k, D]. An attention op that reads f16 keys takes
// them without a cast there and back (AGENTS.md rule 22). Nil where it
// cannot.
type HalfSlotGatherer interface {
	StepKeysHalf(x, idx, more Tensor, r, off int, picks Tensor) Tensor
}

// BlockPicker is a backend that picks, of B rows' block scores s [B, nb],
// row j at positions[j], the k highest of its blocks wholly in its past
// (done = (positions[j]+1)/r of them): picks [B, k] (ints) and the
// blocks' scores [B, nb], -Inf for a block not done (a pick of one is
// none). The order among equal scores
// is not set, as an IndexMasker's is. PicksBlocks reports whether a step
// should take this way (PickedPool).
type BlockPicker interface {
	PicksBlocks() bool
	PickBlocks(s Tensor, positions []int, r, k int) (picks, scores Tensor)
	// PicksPrompt reports whether a prompt's chunk takes its mask from
	// PickedMask.
	PicksPrompt() bool
	// PickedMask is the mask [L, T] of 0 and -Inf of L queries at
	// positions over T keys: each query's live picks' blocks of r and
	// its own unfinished block up to itself.
	PickedMask(picks, scores Tensor, positions []int, T, r int) Tensor
}

// PickedPool is a pool whose attention reads, of each row's first lens[j]
// keys, the r of each of its live picks (BlockPicker) and its own
// unfinished block; keep is the most keys a row reads.
type PickedPool interface {
	AttendPicked(q Tensor, lens []int, scale float32, picks, scores Tensor, r, keep int) Tensor
}

// KeptPool is a MaskedPool told keep, the most keys a row's mask leaves:
// an attention that reads only those can be asked to.
type KeptPool interface {
	AttendKept(q Tensor, lens []int, scale float32, extra Tensor, keep int) Tensor
}

// BatchStepReplayer records a decode step of B conversations, one token
// each, once, and runs the same graph again while the conversations and
// their order stay: StepReplayer's contract with a row per conversation.
type BatchStepReplayer interface {
	// BeginBatchStep starts recording the step, row j at offsets[j]; carry
	// as in BeginStep.
	BeginBatchStep(offsets []int, carry []Tensor) []Tensor
	// AppendRow names the row the cache appends that follow write for.
	AppendRow(j int)
	// EndBatchStep ends the recording; ids is the [B] token input, logits
	// [1, B, vocab]. It returns the step (nil when it cannot be replayed)
	// and the logits, B rows of vocab.
	EndBatchStep(ids, logits Tensor, next []Tensor) (BatchStep, []float32)
	CacheView(cache Tensor, n int) Tensor
}

// BatchStep is a recorded decode step of B conversations.
type BatchStep interface {
	// FitsRows reports whether the step can run with row j at offsets[j].
	FitsRows(offsets []int) bool
	// RunRows computes the step for toks[j] at offsets[j] and returns the
	// logits, B rows of vocab. The carried states are updated in place.
	RunRows(toks []int32, offsets []int) []float32
	Close()
}

// RowHolder is a backend whose batched steps can hold rows: a held row is
// computed with the others, its recurrent state kept as it was, its keys
// and values written past its length, where nothing reads them, and its
// logits not read. A batch whose rows never change (a row a slot, held
// while the slot has no reply) keeps its stacks and its recorded step
// while replies come and go.
type RowHolder interface {
	// RowsOn is on [B, 1, 1, 1] (1 for a row that decodes, 0 for a held
	// one) and off, 1 - on, both F32. While a batched step is recorded
	// they are its inputs, written at each run (HeldStep.RunRowsOn).
	RowsOn(on []bool) (onT, offT Tensor)
}

// HeldStep is a recorded batched step that runs with rows held.
type HeldStep interface {
	RunRowsOn(toks []int32, offsets []int, on []bool) []float32
}

// RoomMaker is a backend that asks for room before it fails an allocation.
// f gives up tensors nothing needs more than the allocation (the caches of a
// conversation that waits for its next call) and the backend frees them and
// tries again; f returns none when it has nothing to give, and the
// allocation fails as before. f is called in the middle of a backend call
// and must call nothing of the backend.
type RoomMaker interface {
	OnNoRoom(f func() []Tensor)
}

// RoomCounter is a backend told what RoomMaker's function would give up,
// nothing given up: a prompt's chunks are planned over that room as well
// as the free (ggml PrefillChunk), where the allocations give it up anyway.
type RoomCounter interface {
	OnRoomCount(f func() []Tensor)
}

// RoomKeeper is a backend that gives up what RoomMaker's function gives,
// the least recently used waiting conversation first, until want bytes of
// its device are free: what is about to be allocated finds its room
// without failing first (vLLM frees its cached blocks the same way, before
// it allocates). KeepRoom returns how many it gave up.
type RoomKeeper interface {
	KeepRoom(want int64) int
}

// HostNower is a backend that copies a tensor to host memory from inside
// OnNoRoom's function (RoomMaker), in the middle of one of its own calls:
// ToHostNow records nothing, computes nothing new and takes no lock. It
// returns nil for a tensor it cannot copy there (one not computed yet, a
// view, a Q8_0 cache). HostKeeper.FromHost makes the tensor again.
type HostNower interface {
	ToHostNow(t Tensor) HostCopy
}

// RowWriter is a backend that writes into a row of a tensor in place: a
// conversation joining a batch's stack at its row.
type RowWriter interface {
	// WriteRow copies src [1, ...] into row j of dst [B, ...], now.
	WriteRow(dst Tensor, j int, src Tensor)
}

// RowBatcher runs f with the row writes it makes (RowWriter.WriteRow,
// PoolRowWriter.SetRow) computed together after it, in f's order, instead
// of one at a time.
type RowBatcher interface {
	WriteRowsTogether(f func())
}

// RowsTogether is f's row writes computed together where the backend can
// (RowBatcher), else as they are made.
func RowsTogether(b Backend, f func()) {
	if rb, ok := b.(RowBatcher); ok {
		rb.WriteRowsTogether(f)
		return
	}
	f()
}

// PoolGrower is a Pool that can be given more room: its rows are copied to
// buffers of room tokens a row, and the conversations lent to it stay lent.
// A recorded step that read the pool is ended before. A reply longer than
// the pool was made for then costs the keys and values' copy, not every
// row of every layer taken back and stacked again.
type PoolGrower interface {
	Grow(room int)
}

// PoolRowWriter is a Pool whose row can be written again: a conversation
// joining the pool at its row.
type PoolRowWriter interface {
	// SetRow copies k, v [1, hk, L, d|dv] into row j from its first token, now.
	SetRow(j int, k, v Tensor)
}

// DeltaConvScanner is a backend that runs the Gated DeltaNet recurrence from
// the conv's output: conv [B, T, 2*Hk*D + Hv*D] packs q, k and v per token,
// logG [B, T, Hv] is the log of the decay gate. It does the weightless q/k
// RMSNorm (eps 1e-6), the reference's scale split and GatedDeltaScan in
// fewer nodes than the separate ops; the results are GatedDeltaScan's.
type DeltaConvScanner interface {
	GatedDeltaConvScan(conv, logG, beta, state Tensor, Hk, Hv, D int) (y, newState Tensor)
}

// EmbedRower is a backend that looks rows of an affine-quantized embedding
// up on the device, as llama.cpp does: [numel(ids), in] in f32, the rows
// the host would dequantize. nil where it does not (then the rows are
// gathered and dequantized as before).
type EmbedRower interface {
	EmbedRows(w, scales, biases, ids Tensor, groupSize, bits int) Tensor
}

// CutConvolver is a backend that runs a depthwise causal conv over a conv
// tail [B, K-1, width] and the channels [start, start+width) of a wider input
// y [B, S, W], reading that cut where it lies: cut out first, then joined to
// the tail and transposed, it was three copies of the conv's input a layer of
// a prefill. nil when the backend does not take this path (then cut, join
// and convolve as before). The result is [B, K-1+S-K+1, width], the conv's.
type CutConvolver interface {
	Conv1dDepthwiseOver(tail, y Tensor, start, width int, w Tensor) Tensor
}

// CutSiLUMuler is a backend that computes silu(y[..., start:start+width]) * x,
// x [..., width] laid out as the cut's rows, in one node reading the cut where
// it lies: cut out first, it was a copy of the gate a layer of a prefill. nil
// when the backend does not take this path.
type CutSiLUMuler interface {
	SiLUMulCut(y Tensor, start, width int, x Tensor) Tensor
}

// GatedSwiGLU is a backend that computes silu(x[..., :n]) * x[..., n:] on
// a fused gate and up projection [..., 2n] in one node, reading the halves
// where they are: splitting them first copied both out (the 27B's prefill).
type GatedSwiGLU interface {
	SwiGLU(x Tensor) Tensor
}

// PrefillChunker is a backend with a prefill window of its own: how many
// tokens of a prompt of tokens it reads in one forward when nothing else
// says (0: no preference).
type PrefillChunker interface {
	PrefillChunk(tokens int) int
}

// PrefillReplanner is a PrefillChunker told each chunk of a prompt as it
// is read, n tokens, the prompt then at ctx of its tokens: the size of the
// next chunk, from what the prompt's chunks took (0: no change).
type PrefillReplanner interface {
	PrefillChunkRead(n, ctx, tokens int) int
}

// Step is a recorded decode step.
type Step interface {
	// Fits reports whether the step can run at offset (its caches' room).
	Fits(offset int) bool
	// Run computes the step for tok at offset and returns its logits, good
	// until the next Run. The carried states are updated in place.
	Run(tok int32, offset int) []float32
	// Close frees the step's graph; the caches and states stay.
	Close()
}

// GatedGatherer is a backend that runs an MoE layer's gate and up
// projections as one: silu(x @ gateᵀ) * (x @ upᵀ) over the experts idx
// chooses, the arguments of GatherQuantMatmul for each (transposed). nil
// when it does not take the shapes or is off; the caller runs the two.
type GatedGatherer interface {
	GatherQuantGated(x, gw, gs, gb, uw, us, ub, idx Tensor, groupSize, bits int) Tensor
}

// NativeGated is a backend that builds an MoE layer's gate and up
// projections of natively stored weights (NativeWeights) and their gated
// product as llama.cpp's graph has them: two products of one input by one
// set of ids, then the gated-linear op, one after the other, which a
// backend may run as one kernel (ggml-cuda's fusion). clamp > 0 is DeepSeek
// V4's clamped SwiGLU, 0 silu(gate)·up. The shape of GatherWeightMatmul's
// result; nil when it does not take the weights or is off.
type NativeGated interface {
	GatherWeightGated(x, gate, up, ids Tensor, clamp float32) Tensor
}

// StreamMixer is a backend with ops for a model's hyper-connection streams
// (Qwen4's GatedResidual), as llama.cpp's graph of it uses them.
type StreamMixer interface {
	// StreamMix is the mean over hc streams of xn times sigmoid(gate),
	// both [.., rows, hc*d]: [.., rows, d]. nil when the op is off.
	StreamMix(xn, gate Tensor, hc int) Tensor
	// StreamCombine adds a sublayer's output x [.., rows, d] to each
	// stream of h [.., rows, hc*d] by twice the sigmoid of its weight:
	// stream k's is scaled[.., rows, at+k], scaled [.., rows, n] with
	// at+hc <= n. nil when the op is off.
	StreamCombine(h, x, scaled Tensor, at, hc int) Tensor
	// NormWeightBroadcasts reports that RMSNorm's weight may be of any
	// shape that broadcasts to x, not the last axis only.
	NormWeightBroadcasts() bool
}

// SinkhornMixer is a backend with ops for hyper-connections whose streams
// are mixed by a Sinkhorn-normalized matrix (DeepSeek V4.1's), as
// llama.cpp's graph of them uses (ggml_dsv4_hc_comb, _pre, _post). Each
// returns nil when the op is off or does not take these shapes.
type SinkhornMixer interface {
	// SinkComb is the matrix [rows, hc, hc] (source, destination) of raw
	// [.., rows, (2+hc)*hc]: its last hc*hc values times scale[2] plus
	// base's, a softmax over each source's destinations plus eps, then
	// each destination's sum and each source's brought to 1 in turn, iters
	// times. scale is 3 values, base (2+hc)*hc.
	SinkComb(raw, scale, base Tensor, eps float32, iters, hc int) Tensor
	// SinkRead is the streams h [.., rows, hc*d] added by the weights pre
	// [.., rows, hc]: [.., rows, d], f32.
	SinkRead(h, pre Tensor, hc int) Tensor
	// SinkWrite is each stream's share of x [.., rows, d] by post
	// [.., rows, hc] plus the streams h mixed by comb (SinkComb's): f32,
	// of h's shape.
	SinkWrite(h, x, post, comb Tensor, hc int) Tensor
}

// TokenInputs is a backend whose recorded step takes inputs the model
// makes of the step's tokens on the host.
type TokenInputs interface {
	// StepTokenFloats is a tensor of shape holding f(toks, offs), which a
	// recorded step fills again with f of each run's tokens and their
	// positions: one conversation's tokens from offs[0] on, or, in a
	// batched step, row j's token at offs[j]. f is called once a run; a
	// row held by a step is given its token again at the same position.
	StepTokenFloats(toks []int32, offs []int, f func(toks []int32, offs []int) []float32, shape ...int) Tensor
}

// DevicePlacer is a backend that holds several devices (the GPUs of one
// machine): a model split by layers names the device of each layer before
// it loads it and before it runs it, and what the layer makes there (its
// weights, its cache) stays there. A result read on another device is
// copied across by the backend.
type DevicePlacer interface {
	Devices() int
	PlaceOn(device int)
}

// DeviceFollower is a DevicePlacer that names a device by a tensor it
// holds: what is made next with no input to place it (zeros, a stack its
// rows are written into) goes to the device of the rows it will hold.
type DeviceFollower interface {
	PlaceWith(t Tensor)
}

// PlaceWith makes the device holding t the current one, where b holds
// several (DeviceFollower); nothing otherwise.
func PlaceWith(b Backend, t Tensor) {
	if f, ok := b.(DeviceFollower); ok && t != nil {
		f.PlaceWith(t)
	}
}

// StepLimiter is a backend whose step being recorded can be told the
// offset it holds below: past it the model's forward is another graph.
type StepLimiter interface {
	StepLimit(limit int)
}

// Sweeper is implemented by backends that need manual array lifecycle (e.g. a
// cgo backend over MLX). Backends with GC-managed memory (a pure-Go backend)
// simply don't implement it; callers use it opportunistically.
//
// Usage per decode step: Pin the survivors (weights are PinAll'd once; the new
// KV caches each step), Unpin the replaced ones, then Sweep frees the rest.
type Sweeper interface {
	// PinAll pins everything created so far (used once after weight load).
	PinAll()
	// Pin marks tensors to survive the next Sweep.
	Pin(ts ...Tensor)
	// Unpin clears the pin on tensors so the next Sweep frees them.
	Unpin(ts ...Tensor)
	// Sweep frees all tracked, unpinned tensors.
	Sweep()
}

// Freer is implemented by backends that can free specific tensors immediately,
// mid-forward, without a global Sweep. MoE expert offloading uses this to drop a
// layer's materialized expert stacks before building the next layer's, so peak
// memory stays at one layer instead of accumulating all of them until the
// per-step Sweep. Optional; callers fall back to letting Sweep reclaim them.
type Freer interface {
	// Free immediately releases the given tensors (no-op on pinned ones).
	Free(ts ...Tensor)
}

// NodeZeroer makes zeros as a node of the graph that reads them: no
// buffer of their own and no upload. Nil where the backend does not; the
// caller then makes them as a leaf.
type NodeZeroer interface {
	ZerosNode(shape ...int) Tensor
}

// TransposeCaster transposes x and casts it to dt in one copy: the cast
// reads x through a permuted view. Nil where the backend does not; the
// caller then transposes and casts. The values are Cast(Transpose(x)).
type TransposeCaster interface {
	TransposeCast(x Tensor, dt DType, axes ...int) Tensor
}

// ViewSlicer is a backend whose slice of a result it computes can stay a
// strided view when the values are not together: a cut of a joint
// projection's last axis, read by operations that take strides.
type ViewSlicer interface {
	// SliceView is Slice, a view where it can be; nil where it cannot,
	// and the caller calls Slice.
	SliceView(x Tensor, axis, start, end int) Tensor
}

// RowScatterer is implemented by backends that can replace selected leading-
// axis rows of a stacked tensor in one fused op. MoE expert slot caches use it
// to land a token's missed experts into persistent [slots, ...] tensors — one
// scatter per tensor instead of per-row updates or concat chains, which is
// what keeps the op count flat as the cache fills. Optional; callers fall back
// to rebuilding transient stacks per token.
type RowScatterer interface {
	// ScatterRows returns dst with dst[indices[i]] = updates[i] along axis 0.
	// updates is [len(indices), ...] with trailing dims equal to dst's.
	ScatterRows(dst Tensor, indices []int32, updates Tensor) Tensor
}

// RelTokensAttention is a RelAttention that reads a prompt's queries and
// writes its output token by token, the layout the projections around the
// attention use: RelAttend's rows with no copy into the heads' order and
// back.
type RelTokensAttention interface {
	// RelAttendTokens is RelAttend for q [1, L, H, D], L > 1, returning
	// [1, L, H*D]; nil where it cannot, and the caller calls RelAttend.
	RelAttendTokens(q, k, v, rel, relProj, sinks Tensor, pos, window int, scale, relScale float32) Tensor
}

// RelAttention is a backend that runs a one-token decode step of Inkling 2's
// attention as one operation over caches it reads in place, so that the
// step can be recorded once and run again (StepReplayer): what moves with
// the position is an input the backend writes, not the graph's shape.
type RelAttention interface {
	// RelAttend is the attention of the query at position pos, q
	// [1, H, 1, D], over the keys and values k, v [1, G, T, D] of the
	// positions up to pos: all of them, or the last ones left by
	// TrimFront. relScale times rel [1, 1, H, d_rel] times relProj
	// [d_rel, R+1] is the query's bias for each head at distances 0..R-1,
	// then the bias of every distance from R on; sinks [1, 1, H] is the
	// logit that joins each head's softmax and takes its share away.
	// window bounds how far back the query sees (0: everything). It
	// returns [1, H, 1, D], or nil when the caches cannot be read this way
	// and the caller computes the attention itself.
	RelAttend(q, k, v, rel, relProj, sinks Tensor, pos, window int, scale, relScale float32) Tensor
	// TrimFront is cache [1, G, T, D] without its first drop tokens, as a
	// cache of its own: the buffer it lived in goes once nothing holds it.
	// The backend keeps count of the position its first token has.
	TrimFront(cache Tensor, drop int) Tensor
	// AppendValuesT is Concat along the token axis (2) for a value cache
	// kept in the layout RelAttend reads.
	AppendValuesT(cache, x Tensor) Tensor
	// StepFloats is a tensor of shape holding f(pos), which a recorded
	// step computes again for each position it runs at.
	StepFloats(pos int, f func(pos int) []float32, shape ...int) Tensor
	// PrefillFit is the largest prefill window, of 64 to 2,048 tokens by
	// doubling, whose forward fits in half of the memory the device has
	// free once the prompt's tokens are cached at perCached bytes each,
	// when a chunk token costs perToken bytes and perContext more for each
	// token of the context. 0 when the backend has no count to offer.
	PrefillFit(perToken, perContext, perCached int64, tokens int) int
	// L2Clip shrinks each row of x (over the last axis) whose L2 norm is
	// above threshold down to it.
	L2Clip(x Tensor, threshold float32) Tensor
	// L2Unit is L2Clip divided by threshold: a row of norm threshold or
	// more comes out of norm 1.
	L2Unit(x Tensor, threshold float32) Tensor
	// RMS is RMSNorm with no weight.
	RMS(x Tensor, eps float32) Tensor
	// DepthMix mixes each token's states stack [1, L, S, D] once per query
	// of queryT [D, Q]: a softmax over the states of their scores against
	// the query, scaled by 1/sqrt(D), weighs them -> [1, L, Q, D].
	DepthMix(stack, queryT Tensor) Tensor
	// DepthMixRMS is DepthMix of blocks [1, L, B, D] followed by RMS(x, eps)
	// of x [1, L, D], or nil where the backend has no fused form for it.
	DepthMixRMS(blocks, x Tensor, eps float32, queryT Tensor) Tensor
	// RelAttendFresh is RelAttend for the prompts of B conversations of n
	// tokens each, none with keys before them, in one operation: q [1,
	// B*n, H, D] (clipped, scaled), k, v [1, B*n, G, D], rel [1, B*n, H,
	// d_rel], sinks [1, B*n, H], conversation j's tokens at j*n.., each at
	// positions 0..n-1 and reading its own keys. It returns [1, B*n, H*D]
	// float32, nil where the backend has no such operation.
	RelAttendFresh(q, k, v, rel, relProj, sinks Tensor, B, window int, scale, relScale float32) Tensor
	// WeightedSum is the sum over k of y [1, L, k, D] times w [1, L, k]
	// -> [1, L, D].
	WeightedSum(y, w Tensor) Tensor
	// ConvTaps is one position of a short causal convolution with its
	// residual: window [1, C, K] holds, per channel, the last K inputs
	// (the newest last), taps [C, K, 1] the filter. The result is
	// (input + sum over the taps) / sqrt(K+1), [1, 1, C]. With dyn
	// [1, 1, H*K] and static [H, C/H, K], the filter of head h's channels
	// is static plus dyn's K values for h, both indexed by lag (0 the
	// newest), and the result is divided by sqrt(2K+1). Nil when the
	// filter is not a weight. A window of B rows [B, C, K] (with dyn
	// [1, B, H*K]) gives B positions [1, B, C], row j filtered by window j.
	ConvTaps(window, taps Tensor) Tensor
	// ShiftIn is window [1, C, K] with its oldest input dropped and x
	// [1, 1, C] as its newest; [B, C, K] and x [1, B, C] for B rows.
	ShiftIn(window, x Tensor) Tensor
	ConvTapsDyn(window, static, dyn Tensor) Tensor
	// ConvAdd is a prompt's short convolution with what follows it: x
	// [1, L, C] float32, L tokens in rows of n (one conversation a row),
	// filtered by w [C, K, 1] over each token's K-1 inputs before it and
	// itself, the sum added to x and multiplied by scale, then added to
	// plus [1, L, C] when it is not nil -> [1, L, C]. tail [1, K-1, C] is
	// the inputs before the first token, for one row; nil, they are zeros,
	// as before every row's first token. Nil where the backend has no such
	// operation: Conv1dDepthwise over the inputs joined, Add and ScalarMul
	// give the same.
	ConvAdd(x, w, tail, plus Tensor, n int, scale float32) Tensor
	// ConvAddDyn is ConvAdd for one row with a filter each token chooses:
	// the taps of channel h*D+d at token t are static [H, D, K] plus dyn
	// [1, L, H*K] at (t, h), both newest first; the products are summed
	// newest first. Nil where the backend has no such operation: the
	// slices, Mul and Add of each tap give the same.
	ConvAddDyn(x, static, dyn, tail Tensor, scale float32) Tensor
	// Route is an MoE router's choice from logits [1, L, E] and bias [E]:
	// idx [1, L, k], the k largest of sigmoid(logit) + bias, the largest
	// first, and weights [1, L, k], the sigmoid of each chosen logit over
	// the sum of its row's chosen, times scale. Nil, nil where the backend
	// has no such operation: TopK and RouteWeights give the same.
	Route(logits, bias Tensor, k int, scale float32) (idx, weights Tensor)
	// RouteWeights is scores [1, L, E] at idx [1, L, k], divided by their
	// sum and multiplied by scale -> [1, L, k].
	RouteWeights(scores, idx Tensor, scale float32) Tensor
	// PairRows asks that the stack of experts w [E, 2I, in], whose output
	// rows alternate between two projections, give the first projection's
	// I rows and then the second's: a token's halves are then two views.
	// It is asked before the stack's first use; false when it is too late
	// or the backend keeps the rows as they are.
	PairRows(w Tensor) bool
	// CappedSwiGLU is tanh(gate/gateCap)*sigmoid(gate)*tanh(up/upCap) for
	// gu [1, L, k, 1, 2I] holding gate's I values then up's for each of k
	// rows (PairRows) -> [1, L, k, 1, I].
	CappedSwiGLU(gu Tensor, gateCap, upCap float32) Tensor
	// GateMix mixes h and message, both [1, 1, D]: with s their two
	// weightless RMS norms side by side times downT [2D, rank],
	// h*(1 - tanh(s·forgetT)) + message*tanh(s·admitT), forgetT and admitT
	// [rank, D]. Nil when the three are not weights.
	GateMix(h, message, downT, forgetT, admitT Tensor, eps float32) Tensor
	// GateMixRows is GateMix for L tokens and n inputs at once, each input
	// with gates of its own: h is [1, L, n, D], or [1, L, D] for one input
	// shared by all; messages [1, L, n, D]; downT, forgetT and admitT hold
	// the n gates' weights -> [1, L, n, D]. Nil when they are not weights.
	GateMixRows(h, messages Tensor, downT, forgetT, admitT []Tensor, eps float32) Tensor
}

// HeldReader is a backend that counts its device buffers by what they
// hold (weights, caches, pools, results), with "device used" the device's
// memory in use, so a run can set what it held against a plan.
type HeldReader interface{ HeldBy() map[string]int64 }

// BatchPeaker reports the largest batch of results a backend laid out since
// ResetBatchPeak: the device memory one forward's intermediates took.
type BatchPeaker interface {
	ResetBatchPeak()
	BatchPeak() int64
}

// PeakReader says what the largest batch of results held at its peak: the
// bytes of the results alive together then, by the op that made them,
// with "buffer" the batch's buffer (past their sum, its fragmentation).
// BatchPeakOps is the largest since ResetBatchPeak, with a line naming its
// largest results; ForwardPeak the largest since the backend opened.
// ForwardSizes counts every batch since the backend opened by its
// buffer's bytes (counts[i] at most bounds[i], the last past them all), and
// BatchSizes is those since ResetBatchPeak in a sketch: their p50 and p99.
// TraceSites names the code that recorded each result, for BatchPeakOps.
type PeakReader interface {
	BatchPeakOps() (map[string]int64, string)
	ForwardPeak() map[string]int64
	ForwardSizes() (bounds, counts []int64, sum int64)
	BatchSizes() QuantileSketch
	TraceSites(on bool)
}

// ExpertSummer sums a mixture's experts: the sum over k of y [1, L, K, D]
// times w [1, L, K] -> [1, L, D], as the products and then their rows
// added in turn (ggml-cuda's one kernel for 2 to 15 experts). It returns
// nil where the backend has no such operation for these shapes, and the
// caller sums as before.
type ExpertSummer interface {
	ExpertSum(y, w Tensor) Tensor
}

// LoopOps is implemented by backends that carry the operations the looped
// Inkling 2 decoder needs beyond Backend: the L2 clip of its queries and
// keys, the lookup of its relative-position bias, and experts stored in
// MLX's nvfp4 and mxfp8 formats. MLX has them; a model that needs them
// refuses to load on a backend that does not.
// IndexMasker makes an indexer's mask of keys on the device: from L
// queries' block scores s [L, nb], query l at positions[l] reads the
// k highest of the blocks of r tokens wholly in its past, ties to the
// lower index, and its own unfinished block up to itself -> [L, T] of 0
// and -Inf. No score is read back to the host.
type IndexMasker interface {
	IndexMask(s Tensor, positions []int, T, r, k int) Tensor
}

type LoopOps interface {
	// Sqrt is the elementwise square root.
	Sqrt(x Tensor) Tensor

	// Div is the elementwise quotient a / b (with broadcasting).
	Div(a, b Tensor) Tensor

	// Minimum is the elementwise minimum (with broadcasting).
	Minimum(a, b Tensor) Tensor

	// TopK returns the indices of the k largest values along the last axis,
	// in no particular order.
	TopK(x Tensor, k int) Tensor

	// TakeAlong gathers from a along axis by indices, which has a's rank and
	// broadcasts against it on the other axes.
	TakeAlong(a, indices Tensor, axis int) Tensor

	// GatherModeMatmul is GatherQuantMatmul for experts quantized in a mode
	// with no zero points ("nvfp4", "mxfp4", "mxfp8"): w and scales are
	// stacked [E, out, in] over experts, x is [..., 1, 1, in] and the result
	// is rhsIndices.shape + [1, out].
	GatherModeMatmul(x, w, scales, rhsIndices Tensor, groupSize, bits int, mode string) Tensor
}

// Sinks is a backend whose attention adds a learned sink logit a query
// head (gpt-oss): each head's softmax runs over its keys and that logit,
// whose share is dropped. SetSinks(s), s f32 [H], applies to the attention
// ops built after it; nil for none.
type Sinks interface {
	SetSinks(s Tensor)
}

// NativeWeights holds a weight on the device in a type a GGUF file stores
// it in, bytes as the file has them, and multiplies by it there: nothing is
// decoded or packed again. GGUFWeight's typ is the file's number for the
// type, shape row-major ([out, in] or [experts, out, in]); a weight of two
// dimensions is read by LinearW. GatherWeightMatmul is the experts' matmul
// over a stack it loaded, or a dense one ([experts, out, in] f32), as
// LoopOps.GatherModeMatmul is over a stack it packed.
type NativeWeights interface {
	GGUFWeight(typ int, raw []byte, shape ...int) (Tensor, error)
	GatherWeightMatmul(x, w, ids Tensor) Tensor
}

// DenseLinear is x @ wᵀ for a dense weight w [out, in] as a checkpoint
// keeps it (f32, f16 or bf16): read in place, no transposed copy.
type DenseLinear interface {
	LinearW(x, w Tensor) Tensor
}

// GroupedLinear is a projection in groups as one op: x [.., rows, groups*in]
// and w [groups*out, in], group g's rows its out rows one after another,
// give [.., rows, groups*out], group g of x by group g of w, as
// llama.cpp's graph takes DeepSeek V4's wo_a (one ggml_mul_mat over the
// groups). nil when the op is off or does not take these.
type GroupedLinear interface {
	LinearGroups(x, w Tensor, groups int) Tensor
}

// MaxPooler is the highest of each k values in a row: x [L, n], n a
// multiple of k -> [L, n/k], in one op. A group of -Inf alone gives -Inf or
// f32's lowest.
type MaxPooler interface {
	MaxPool(x Tensor, k int) Tensor
}

// Rectifier is relu(x), in one op.
type Rectifier interface {
	ReLU(x Tensor) Tensor
}

// ReluSquarer is relu(x)², Nemotron-H's MLP activation (relu2).
type ReluSquarer interface {
	ReluSquared(x Tensor) Tensor
}

// XIELUer is xIELU, Apertus's MLP activation, from its checkpoint's raw
// parameters: with ap = softplus(alphaP) and an = beta + softplus(alphaN),
// ap·x² + beta·x where x > 0, else (expm1(min(x, eps)) − x)·an + beta·x.
type XIELUer interface {
	XIELU(x Tensor, alphaN, alphaP, beta, eps float32) Tensor
}

// ClampedSwiGLU is gpt-oss's SwiGLU as one op: g = min(gate, limit),
// u = clamp(up, -limit, limit), (u + 1) · g · σ(alpha · g).
type ClampedSwiGLU interface {
	SwiGLUClamped(gate, up Tensor, alpha, limit float32) Tensor
}

// SwiGLUClamper is DeepSeek V4's clamped SwiGLU as one op (ggml_swiglu_clamp,
// as llama.cpp's graph takes it): silu(min(gate, limit)) · up, up within
// ±limit. nil when the op is off.
type SwiGLUClamper interface {
	SwiGLUClamp(gate, up Tensor, limit float32) Tensor
}

// ScaledExperts is GatherModeMatmul with each expert's own scale applied in
// the product: expertScale is float32 [E], the row routed to expert e is
// multiplied by expertScale[e]. Nil where the backend's format takes no
// such scale.
type ScaledExperts interface {
	GatherModeMatmulScaled(x, w, scales, expertScale, rhsIndices Tensor, groupSize, bits int, mode string) Tensor
}

// Backend records a tensor graph and evaluates it. Implementations wrap a
// kernel library; model code depends only on this interface.
//
// It starts minimal and grows one op at a time as the forward-pass ladder
// climbs (embedding -> RMSNorm -> RoPE -> attention -> MLP -> ...).
type Backend interface {
	// Version reports the underlying kernel library version (smoke signal).
	Version() string

	// FromFloats creates an f32 tensor from host data with the given shape.
	FromFloats(data []float32, shape ...int) Tensor

	// FromInt32 creates an i32 tensor (e.g. token ids / gather indices).
	FromInt32(data []int32, shape ...int) Tensor

	// FromRaw creates a tensor of the given dtype directly from packed bytes
	// (used to load weights from safetensors without a Go-side decode).
	FromRaw(dt DType, raw []byte, shape ...int) Tensor

	// Add records an elementwise sum and returns the result handle.
	Add(a, b Tensor) Tensor

	// Concat joins a and b along the given axis (KV-cache growth).
	Concat(a, b Tensor, axis int) Tensor

	// Slice keeps [start:end] along axis (KV-cache truncation, last-position
	// selection), full extent on the other dims.
	Slice(x Tensor, axis, start, end int) Tensor

	// Eval forces evaluation of the given tensors, materializing the graph so
	// far so it doesn't grow unbounded across decode steps.
	Eval(ts ...Tensor)

	// Mul records an elementwise product (with broadcasting).
	Mul(a, b Tensor) Tensor

	// SiLU applies the SiLU/swish activation x * sigmoid(x).
	SiLU(x Tensor) Tensor

	// RMSNorm applies x / sqrt(mean(x^2)+eps) * weight (fused kernel).
	RMSNorm(x, weight Tensor, eps float32) Tensor

	// LayerNorm applies standard layer normalization with weight + bias.
	LayerNorm(x, weight, bias Tensor, eps float32) Tensor

	// Erf is the elementwise error function (for exact GELU).
	Erf(x Tensor) Tensor

	// Mean averages over the given axis (axis removed).
	Mean(x Tensor, axis int) Tensor

	// RoPE applies rotary position embedding to the last `dims` features of x,
	// using position offset..offset+seq along the second-to-last axis.
	RoPE(x Tensor, dims int, traditional bool, base, scale float32, offset int) Tensor

	// RoPEFreqs is RoPE with explicit per-dim frequencies (base ignored) — used
	// for llama3 rope scaling.
	RoPEFreqs(x Tensor, dims int, traditional bool, scale float32, offset int, freqs Tensor) Tensor

	// Reshape returns x viewed with a new shape (same element count).
	Reshape(x Tensor, shape ...int) Tensor

	// Transpose permutes x's axes by the given order.
	Transpose(x Tensor, axes ...int) Tensor

	// SDPA is fused scaled-dot-product attention over [B, heads, L, dim]
	// tensors (GQA when q has more heads than k/v); causal applies a causal
	// mask.
	SDPA(q, k, v Tensor, scale float32, causal bool) Tensor

	// MatMul is batched matrix multiply with NumPy-style broadcasting.
	MatMul(a, b Tensor) Tensor

	// Tanh applies elementwise hyperbolic tangent.
	Tanh(x Tensor) Tensor

	// Exp applies the elementwise natural exponential.
	Exp(x Tensor) Tensor

	// Sigmoid applies the elementwise logistic function 1/(1+exp(-x)).
	Sigmoid(x Tensor) Tensor

	// Softplus applies log(1+exp(x)) (numerically stable).
	Softplus(x Tensor) Tensor

	// Conv1dDepthwise is a depthwise 1-D convolution over x [B, L, C] with
	// weight [C, K, 1] (one filter per channel, groups == C), stride 1, no
	// padding -> [B, L-K+1, C]. The Gated DeltaNet front-end conv; callers
	// prepend their own causal state/zeros to x.
	Conv1dDepthwise(x, w Tensor) Tensor

	// GatedDeltaScan runs the gated delta-rule recurrence over T steps in one
	// fused pass (the qwen3_5 linear-attention core): per step and value head,
	//   state = state * g_t
	//   delta = (v_t - state·k_t) * beta_t
	//   state = state + delta ⊗ k_t
	//   y_t   = state·q_t
	// Shapes (all f32): q,k [B,T,Hk,Dk] — Hk key heads serve Hv value heads by
	// adjacent repetition (head hv uses hv/(Hv/Hk)) — v [B,T,Hv,Dv], g and
	// beta [B,T,Hv], state [B,Hv,Dv,Dk]. Returns y [B,T,Hv,Dv] and the final
	// state. A step's ops are tiny and sequential, so a graph-level loop costs
	// thousands of nodes per prefill chunk; the fused pass is one node.
	GatedDeltaScan(q, k, v, g, beta, state Tensor) (y, newState Tensor)

	// Softmax is a numerically-precise softmax along axis.
	Softmax(x Tensor, axis int) Tensor

	// ExpandDims inserts a size-1 axis at the given position.
	ExpandDims(x Tensor, axis int) Tensor

	// Gelu is the tanh-approximation GELU activation.
	Gelu(x Tensor) Tensor

	// ScalarMul / ScalarAdd apply x*v and x+v (broadcast scalar).
	ScalarMul(x Tensor, v float32) Tensor
	ScalarAdd(x Tensor, v float32) Tensor

	// Cast converts x to the given dtype.
	Cast(x Tensor, dt DType) Tensor

	// TakeAxis gathers slices of a along the given axis by integer indices
	// (row gather for embeddings when axis == 0).
	TakeAxis(a, indices Tensor, axis int) Tensor

	// Dequantize reconstructs a float tensor from MLX affine-quantized
	// (weight, scales, biases) with the given group size and bit width.
	Dequantize(w, scales, biases Tensor, groupSize, bits int) Tensor

	// QuantMatmul computes x @ w (w affine-quantized). With transpose=true it
	// treats w as [out, in] (the QuantizedLinear convention) -> [..., out].
	QuantMatmul(x, w, scales, biases Tensor, transpose bool, groupSize, bits int) Tensor

	// GatherQuantMatmul is the batched MoE expert matmul: w/scales/biases are
	// stacked [E, out, in] over experts; rhsIndices selects which expert applies
	// to each row. Output shape is rhsIndices.shape + [out]. This is the fused
	// op (MLX gather_qmm) that runs all of a layer's active experts in one call
	// instead of one QuantMatmul per expert.
	GatherQuantMatmul(x, w, scales, biases, rhsIndices Tensor, transpose bool, groupSize, bits int) Tensor

	// Floats evaluates t (forcing the graph) and copies its data out.
	Floats(t Tensor) []float32

	// Argmax returns the index of the max along axis (axis removed).
	Argmax(x Tensor, axis int) Tensor

	// Ints evaluates t and copies it out as int32 (small index tensors).
	Ints(t Tensor) []int32

	// Close releases backend-level resources (e.g. the default stream).
	Close()
}

// RelCells is a RelRows backend that keeps the keys and values of every
// row of a batch as cells the rows share (llama.cpp's kv_rows): a row
// holds the cells of the tokens it has and no more, and a longer reply
// takes cells, not a pool made again. A store is a pool of one row, read
// and written in runs by RelPoolRow and RelPoolSetRow at row 0.
type RelCells interface {
	// CellsOn reports whether stores of heads of D can be made here.
	CellsOn(D int) bool
	// RelCells makes an empty store of cells cells, [1, G, cells, D].
	RelCells(G, D, cells int) (kc, vc Tensor)
	// RelCellsWrite writes k and v [1, B, G, D], row j's at the cell
	// cells holds for it (I32 [B]).
	RelCellsWrite(kc, vc, k, v, cells Tensor)
	// RelAttendCells is RelAttendPool where cells (I32 [B, n]) is the
	// cell of each of row j's n slots.
	RelAttendCells(q, kc, vc, rel, relProj, sinks, idx, hidden, cells Tensor, scale, relScale float32) Tensor
	// RelReadCells is RelAttendCells for a read of n tokens a conversation,
	// the n queries of conversation j in one pass over its cells. q
	// [B*n, H, 1, D], rel [B*n, 1, H, d_rel], sinks [B*n, 1, H]; cells
	// (I32 [B, m]) the cell of each of conversation j's m slots, hidden
	// (F32 [B, n, 1, m]) -inf where a query does not see a slot, idx (I32
	// [B*n, m]) the column of relProj a query takes for each slot.
	RelReadCells(q, kc, vc, rel, relProj, sinks, idx, hidden, cells Tensor, n int, scale, relScale float32) Tensor
	// RelCellsRow is the runs of cells (first cell, length), one after
	// the other, as a key and a value cache whose first token is at
	// position first.
	RelCellsRow(kc, vc Tensor, runs [][2]int, first int) (k, v Tensor)
}

// RelRows is a backend that decodes B conversations of a relative-bias
// attention (Inkling 2's) in one operation a layer: the B conversations'
// keys and values of the layer are rows of one pool, each row's next token
// at the same slot, so that the distance from the query to a slot is the
// same for every row and one gather of the bias serves them all. The
// short convolutions' windows of the B rows are one [B, C, K] tensor
// (RelAttention's ShiftIn, ConvTaps and ConvTapsDyn take B rows).
type RelRows interface {
	// RelPool makes a pool of B rows of room slots and copies conversation
	// j's keys ks[j] and values vs[j] [1, G, Lj, D] (nil: none) into row j
	// at slots at-Lj..at-1. kp holds the keys [B, G, room, D] and vp the
	// values, kept as RelAttendPool reads them.
	RelPool(ks, vs []Tensor, at, room int) (kp, vp Tensor)
	// RelPoolWrite writes k and v [1, B, G, D] at the slot slot holds
	// (I32 [1]) of every row. cols (I32 [B*G*D]) are the value elements
	// of the slot: slot + room*i.
	RelPoolWrite(kp, vp, k, v, slot, cols Tensor)
	// RelAttendPool is RelAttend for B queries, row j's over the slots
	// from..to-1 of row j of the pool: q [B, H, 1, D], rel [B, 1, H,
	// d_rel], sinks [B, 1, H]; idx (I32 [to-from]) is each slot's column
	// of relProj, the same for every row, and hidden (F32 [B, 1, 1,
	// to-from]) 0 where row j's query sees the slot, -inf where it does
	// not. It returns [B, H, 1, D].
	RelAttendPool(q, kp, vp, rel, relProj, sinks, idx, hidden Tensor, from, to int, scale, relScale float32) Tensor
	// RelPoolRow is row j's slots from..to-1 as a key and a value cache of
	// their own, whose first token is at position first; nil, nil when
	// the range is empty. A slot past the pool's room is at its place mod
	// room (a ring).
	RelPoolRow(kp, vp Tensor, j, from, to, first int) (k, v Tensor)
	// RelPoolSetRow writes k and v [1, G, n, D] into row j of a pool at the
	// slots end-n..end-1, each at its place mod room, now: a conversation
	// joining a batch's row while the other rows stay.
	RelPoolSetRow(kp, vp, k, v Tensor, j, end int)
	// PadRows reports whether a batched step computed as usual reads the
	// slots a recorded one reads, the bucket's: the two then give the same
	// bits whichever ran. Off, a sliding layer reads from its window's
	// start, as a step of one conversation does.
	PadRows() bool
	// StepRowInts and StepRowFloats are f(offsets) as a tensor of shape;
	// in a recorded batched step (BatchStepReplayer), an input the step
	// fills with f of the offsets of each run.
	StepRowInts(offsets []int, f func(offsets []int) []int32, shape ...int) Tensor
	StepRowFloats(offsets []int, f func(offsets []int) []float32, shape ...int) Tensor
}

// KernelPlan is a site's tuned kernel at a bucket of tokens a call: the
// kernel a step runs there ("ggml" for ggml's own) and its time and
// ggml's, in microseconds a call, as the tuner measured them on this card.
type KernelPlan struct {
	Site       string
	Tokens     int
	Kernel     string
	US, GGMLUS float64
}

// BandwidthReader measures the bytes a second a device reads its memory
// at, over a buffer of the bytes given: ANALYZE's ceiling of a step.
type BandwidthReader interface {
	ReadBandwidth(bytes int64) float64
}

// KernelTuner is a backend whose kernels are tuned on the card (the JIT):
// JITTuneAll tunes what the forwards met, to the end, and gives every plan.
type KernelTuner interface {
	JITTuneAll(limit time.Duration) []KernelPlan
}

// DenseGatherer is the MoE expert matmul for weights kept dense (bf16 or
// f16 as stored, or a checkpoint's block-scaled fp8 weights decoded to bf16
// at load) on a backend that is not NativeWeights, whose GatherWeightMatmul
// takes a dense stack too: w is [E, out, in], x is the rows
// [..lead.., A, 1, in] (A one vector shared by the K slots, or one per
// slot), rhsIndices [..lead.., K] the expert each slot takes -> [..lead..,
// K, 1, out].
type DenseGatherer interface {
	GatherDenseMatmul(x, w, rhsIndices Tensor) Tensor
}
