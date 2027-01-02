//go:build ggml

// Package ggml is memdoorllm's third backend: the engine's tensor interface on
// ggml, llama.cpp's tensor library, linked from its prebuilt releases
// (scripts/fetch-ggml.sh). It is what makes a CUDA flavor possible: the same
// Go code runs on ggml's CPU backend here, and on Metal or CUDA by loading
// that device's library, because every op is a ggml graph node and ggml
// owns the kernels.
//
// Ops record nodes into a shared context and nothing runs until something
// needs a value: Eval, a readback, or a full context flushes the recorded
// nodes as ONE graph into ONE buffer that the batch shares (refcounted, so a
// tensor keeps its batch alive and no more), and every computed node is
// then detached from its sources so later graphs see a leaf with data. The
// engine's Pin/Unpin/Sweep protocol (engine.Sweeper, what MLX uses) frees
// a step's temporaries deterministically; weak references let the garbage
// collector cover code paths that never sweep. Affine 4-bit weights (MLX's
// layout) are repacked once into ggml's Q4_1, whose block is the same
// formula (scale*q + min), so quantized matmuls run on ggml's quantized
// kernels rather than through a dequantized copy.
package ggml

/*
#cgo CFLAGS: -I${SRCDIR}/third_party/macos-arm64/include -I${SRCDIR}/third_party/ubuntu-x64/include -I${SRCDIR}/third_party/ubuntu-arm64/include
#cgo darwin,arm64 LDFLAGS: -L${SRCDIR}/third_party/macos-arm64/lib -lggml -lggml-base -lggml-cpu -Wl,-rpath,${SRCDIR}/third_party/macos-arm64/lib
#cgo linux,amd64 LDFLAGS: -L${SRCDIR}/third_party/ubuntu-x64/lib -lggml -lggml-cpu -lggml-base -Wl,-rpath,${SRCDIR}/third_party/ubuntu-x64/lib
#cgo linux,arm64 LDFLAGS: -L${SRCDIR}/third_party/ubuntu-arm64/lib -lggml -lggml-cpu -lggml-base -Wl,-rpath,${SRCDIR}/third_party/ubuntu-arm64/lib
#cgo linux LDFLAGS: -lstdc++ -lm
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

// memdoorllm_acc_f32 asks f32 accumulation of every product of an f16
// matrix among t and the nodes it reads, depth deep, that asks for none.
static void memdoorllm_acc_f32(struct ggml_tensor * t, int depth) {
    if (t == NULL || depth < 0) {
        return;
    }
    if (t->op == GGML_OP_MUL_MAT && t->src[0] != NULL && t->src[0]->type == GGML_TYPE_F16 &&
            ggml_prec_get_acc(t) != GGML_PREC_F32) {
        ggml_prec_set_acc(t, GGML_PREC_F32);
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        memdoorllm_acc_f32(t->src[i], depth - 1);
    }
}

static struct ggml_context * memdoorllm_ctx(size_t mem) {
	struct ggml_init_params p = { mem, NULL, true };
	return ggml_init(p);
}
// memdoorllm_repack_buft is the CPU backend's weight-repacking buffer type
// (CPU_REPACK), or NULL: a weight placed in it is laid out once, when it is
// set, for the tiled int8 matmul kernels of this CPU.
static ggml_backend_buffer_type_t memdoorllm_repack_buft(ggml_backend_t be) {
	ggml_backend_dev_t dev = ggml_backend_get_device(be);
	if (dev == NULL) return NULL;
	ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
	ggml_backend_dev_get_extra_bufts_t fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
	if (fn == NULL) return NULL;
	for (ggml_backend_buffer_type_t * l = fn(dev); l != NULL && *l != NULL; l++) {
		if (strcmp(ggml_backend_buft_name(*l), "CPU_REPACK") == 0) return *l;
	}
	return NULL;
}
// memdoorllm_dev_free is the free memory of be's device, 0 when it has none to name.
static int64_t memdoorllm_dev_free(ggml_backend_t be) {
	ggml_backend_dev_t dev = ggml_backend_get_device(be);
	if (dev == NULL) return 0;
	size_t free = 0, total = 0;
	ggml_backend_dev_memory(dev, &free, &total);
	return (int64_t) free;
}
// memdoorllm_dev_total is the memory of be's device, 0 when it has none to name.
static int64_t memdoorllm_dev_total(ggml_backend_t be) {
	ggml_backend_dev_t dev = ggml_backend_get_device(be);
	if (dev == NULL) return 0;
	size_t free = 0, total = 0;
	ggml_backend_dev_memory(dev, &free, &total);
	return (int64_t) total;
}
static void memdoorllm_dequant_q4k(const void * x, float * y, int64_t k) {
	ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(x, y, k);
}
// memdoorllm_dequant is ggml's own decoding of k values of a quantized type.
static void memdoorllm_dequant(int type, const void * x, float * y, int64_t k) {
	ggml_get_type_traits((enum ggml_type) type)->to_float(x, y, k);
}
// memdoorllm_op_hist writes the graph's node count per op, most frequent first
// ("MUL_MAT 520 ADD 410 ..."), for MEMDOORLLM_GGML_TIMING.
static void memdoorllm_op_hist(struct ggml_cgraph * g, char * out, size_t cap) {
	int n[GGML_OP_COUNT] = {0};
	for (int i = 0; i < ggml_graph_n_nodes(g); i++) n[ggml_graph_node(g, i)->op]++;
	size_t at = 0; out[0] = 0;
	for (;;) {
		int best = -1;
		for (int o = 0; o < GGML_OP_COUNT; o++) if (n[o] > 0 && (best < 0 || n[o] > n[best])) best = o;
		if (best < 0 || at + 48 > cap) break;
		at += snprintf(out + at, cap - at, "%s %d ", ggml_op_name((enum ggml_op) best), n[best]);
		n[best] = 0;
	}
}
// memdoorllm_keep marks t as a result that outlives its graph. A view has no
// memory of its own: the allocator frees its source once the view's last
// reader in the graph has run, unless the source is marked too.
static void memdoorllm_keep(struct ggml_tensor * t) {
	for (; t != NULL; t = t->view_src) ggml_set_output(t);
}
// memdoorllm_copy_hist writes, for the graph's copy nodes (CPY, CONT), how many
// there are of each kind: the op, the op of what it copies, the two types
// and the shape ("CONT<PERMUTE f32>f32 128x16x1x1 48; ..."), for
// MEMDOORLLM_GGML_TIMING.
static void memdoorllm_copy_hist(struct ggml_cgraph * g, char * out, size_t cap) {
	enum { K = 96 };
	static char key[K][96]; int n[K]; int used = 0;
	for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
		struct ggml_tensor * t = ggml_graph_node(g, i);
		if (t->op != GGML_OP_CPY && t->op != GGML_OP_CONT) continue;
		struct ggml_tensor * s = t->src[0];
		char k[96];
		snprintf(k, sizeof k, "%s<%s %s>%s %lldx%lldx%lldx%lld", ggml_op_name(t->op), ggml_op_name(s->op), ggml_type_name(s->type), ggml_type_name(t->type),
			(long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
		int j = 0;
		for (; j < used; j++) if (strcmp(key[j], k) == 0) break;
		if (j == used) { if (used == K) continue; strcpy(key[used], k); n[used++] = 0; }
		n[j]++;
	}
	size_t at = 0; out[0] = 0;
	for (;;) {
		int best = -1;
		for (int j = 0; j < used; j++) if (n[j] > 0 && (best < 0 || n[j] > n[best])) best = j;
		if (best < 0 || at + 120 > cap) break;
		at += snprintf(out + at, cap - at, "%s %d; ", key[best], n[best]);
		n[best] = 0;
	}
}
static struct ggml_tensor * memdoorllm_new(struct ggml_context * c, enum ggml_type t, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
	return ggml_new_tensor_4d(c, t, ne0, ne1, ne2, ne3);
}
// memdoorllm_group_sums is the sums of x (ne in, ...) over each group of gs
// inputs: ne (in/gs, ...).
static struct ggml_tensor * memdoorllm_group_sums(struct ggml_context * c, struct ggml_tensor * x, int64_t gs) {
	if (!ggml_is_contiguous(x)) x = ggml_cont(c, x);
	int64_t in = x->ne[0], rest = ggml_nelements(x) / in;
	struct ggml_tensor * sums = ggml_sum_rows(c, ggml_reshape_3d(c, x, gs, in / gs, rest));
	return ggml_reshape_4d(c, sums, in / gs, x->ne[1], x->ne[2], x->ne[3]);
}
// memdoorllm_affine8_input is x (ne in, ...) followed by spread times its group
// sums: what an 8-bit affine weight's code columns and offset columns
// multiply (affine8). spread is F32, ne (in/gs, extra).
static struct ggml_tensor * memdoorllm_affine8_input(struct ggml_context * c, struct ggml_tensor * x, struct ggml_tensor * spread, int64_t gs) {
	if (!ggml_is_contiguous(x)) x = ggml_cont(c, x);
	return ggml_concat(c, x, ggml_mul_mat(c, spread, memdoorllm_group_sums(c, x, gs)), 0);
}
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
	"weak"

	"github.com/guregodevo/memdoorllm/engine"
)

// Backend is one ggml backend (CPU, or the device MEMDOORLLM_GGML_DEVICE names)
// behind the engine's interface. One generation at a time, as the others.
type Backend struct {
	// ropeOffs and ropeBack are RoPEWithin's, for the RoPE being made.
	ropeOffs int
	ropeBack bool
	// graphPeak is GraphPeak's: the largest layout since it was read.
	graphPeak int64
	// recGen counts the recording contexts: a tensor's view is of one.
	recGen uint64
	// spreads are affine8's spread matrices, by the number of groups.
	spreads map[int]*tensor
	// devs are the devices of a backend that holds several, cur the one
	// recorded on, whose be, buft and constants the fields here are
	// (devices.go); nil with one device. crossed counts the results copied
	// between them; threads is the CPU's.
	devs         []device
	cur          int
	crossed      int
	warnedPinned bool
	threads      int
	be           C.ggml_backend_t
	buft         C.ggml_backend_buffer_type_t
	// repack is the CPU's weight-repacking buffer type, nil on a device:
	// where a dense 4-bit weight goes as Q4_K (see q4K).
	repack C.ggml_backend_buffer_type_t
	// accF32: every product of an f16 matrix in f32 (SetAccF32).
	accF32 bool
	// scoresF32: attention's q·k in f32 (SetScoresF32).
	scoresF32 bool
	// fp4Q8: the FP4 experts' input quantized to 8 bits, not 4
	// (fp4InputQ8); keepAffine8: an 8-bit affine weight kept as 8 bits
	// (SetAffine8).
	fp4Q8, keepAffine8 bool
	// aff8 counts the 8-bit weights kept as affine8 and as f16, each by
	// the input it first multiplies (affine8Reads).
	aff8 affine8Tally
	// softcap caps the attention's scores, c·tanh(s/c) (SetAttnSoftcap).
	softcap float32
	// sinks is a sink logit a query head, f32 [H], for the attention ops
	// built until it is set again (SetSinks); nil for none.
	sinks *tensor
	// cpu is whether the backend runs on the cores.
	cpu bool
	// cp copies the marks to host memory on a stream of its own (hostcopy.go).
	cp    *copier
	cpOff bool // the copier was looked for once (made or not)
	// recCap is the node capacity rec was made with (newRec).
	recCap int
	// flash is whether attention is ggml's fused flash attention (SDPA);
	// else the value cache is kept transposed (AppendValues).
	flash bool
	// gdnOnce, gdnInPlaceOK: whether the gated delta net writes its state
	// in place here (gdnInPlace), found once.
	gdnOnce    sync.Once
	gdnChecked bool
	// convOnce, convPatched: whether ggml-cuda has the conv update mode
	// (convUpdatePatched).
	convOnce    sync.Once
	convPatched bool
	// gdnFuseOnce, gdnFusePatched: whether ggml-cuda has the fused decode
	// ops (scripts/ggml-patches/gdn-decode.py).
	gdnFuseOnce      sync.Once
	gdnFusePatched   bool
	gdnFuseHolds     bool                         // the patch takes the rows on and held (memdoorllm_gdn_decode_v2)
	gdnPromptPatched bool                         // scripts/ggml-patches/gdn-prompt.py is in
	gdnMMAPatched    bool                         // scripts/ggml-patches/gdn-mma.py is in
	samplePatched    bool                         // scripts/ggml-patches/sample.py is in
	cellIns          map[cellInputsOf]*cellInputs // cellStore: a recorded step's inputs, shared by its layers
	laidOut          int64                        // the largest graph laid out since LaidOut, kept while metering
	metering         bool
	rowsHeld         int                    // WriteRowsTogether: row writes wait for one flush
	rowsFreed        []*tensor              // WriteRowsTogether: freed after its flush
	rowsToHost       []hostAfterRows        // WriteRowsTogether: copied to host after its flush
	noRoom           func() []engine.Tensor // OnNoRoom
	roomCount        func() []engine.Tensor // OnRoomCount
	convSkips        bool                   // the patch skips rows (memdoorllm_conv_update_v2)
	convPlus         bool                   // the window mode adds a residual (memdoorllm_conv_update_v4)
	convWindows      bool                   // the patch shifts windows of K inputs (memdoorllm_conv_update_v3)
	gdnInPlaceOK     bool
	// kvQ8 is MEMDOORLLM_KV=q8_0, read at New: the caches that can be are Q8_0
	// (cacheType).
	kvQ8 bool
	// reserved is the positions a cache is made for (ReserveCache).
	reserved int
	// reservedFree is the device's free memory when the reservation was
	// made, which reservedSpare cuts it by: read once, so that the keys'
	// and the values' buffers of one layer, made one after the other, get
	// the same room. Read at each buffer, the values' was 32 tokens
	// shorter; it filled first and moved, and a step read keys and values
	// of two lengths (an abort at 11,168 tokens, 2026-11-27).
	reservedFree int64
	// cacheTokenBytes is a conversation's cache bytes a token, all its
	// caches together (SetCacheTokenBytes); 0 when not given.
	cacheTokenBytes int64
	name            string
	mu              sync.Mutex

	rec     *C.struct_ggml_context // the recording context: nodes not yet computed
	pending []pendingRef           // their results, in order, held weakly
	// extra are nodes the next flush must run before the results: the
	// writes of new keys and values into a cache's spare room, which no
	// result depends on through the graph. extraDeps keeps what they read.
	extra     []*C.struct_ggml_tensor
	extraDeps []*tensor
	// extraGrps are the caches the writes go into, a reference each
	// (holdGrp) until the graph is laid out and run: a conversation's
	// caches dropped between the write and the flush freed the buffer
	// under it, and the copy wrote into freed memory (a SIGSEGV in the
	// driver, Qwen4's tiny model reading prompts together, 2026-12-18).
	extraGrps []*batch
	// tracked is every tensor made since Open, weakly: Sweep frees the ones
	// that are alive and not pinned; a collected one needs nothing.
	tracked map[weak.Pointer[tensor]]struct{}
	// loose is whether a tensor was made, or unpinned, since the last
	// Sweep: with none, a Sweep has nothing to free and walks no tracked
	// tensor (0.37 ms a step with 15,696 pinned, 40 rows of Inkling 2 Mini,
	// RTX 5090, 2026-12-11).
	loose atomic.Bool
	// sweeping is set while Sweep flushes: the batch holds only the pinned
	// results, Sweep frees the others after it. Without it, a flush over
	// reuseAbove ran the collector to learn the same: 7 ms a flush with 20
	// conversations of the 27B in memory, and 33 to 48 flushes moved the
	// rows of each conversation that joined a batch (RTX 5090, 2026-12-01).
	sweeping bool
	flushes  int
	// lastBatch is what the last flush's batch took on the device, and how
	// many of its results were held: what a test of the reuse reads.
	// batchPeak is the largest batch laid out since ResetBatchPeak
	// (engine.BatchPeaker).
	batchPeak  C.size_t
	batchParts PeakParts
	// traceSites names the code that recorded each result (TraceSites),
	// for what a peak held.
	traceSites atomic.Bool
	// forwardSizes counts every batch laid out by its buffer's bytes
	// (ForwardSizes, BatchSizes).
	forwardSizes sizeHist
	// forwardPeak is the largest batch since the backend opened and what
	// it held at its peak (ForwardPeak).
	forwardPeak struct {
		size  C.size_t
		parts PeakParts
	}
	// reuseGalloc is a batch's graph allocator askRoom took back from the
	// late frees, its graph computed, for the next layout (takeLateGalloc).
	reuseGalloc C.ggml_gallocr_t
	// padBatch is room the next layout takes past its graph's, for the
	// growth of a prompt's next chunks (askRoom).
	padBatch  int64
	lastBatch struct {
		bytes   C.size_t
		results int
		held    int
	}
	// chunk measures a prompt chunk's forward (PrefillChunk): the tokens
	// of the chunk asked for, the largest batch laid out since, and what a
	// token took in the largest chunk measured (its tokens and bytes).
	chunk struct {
		asked, askedCtx int
		peak            int64
		// grow is how many growths a new batch of this prompt takes
		// room for (askRoom, padBatch).
		grow int
		// lo and hi are what a token took in the prompts of the fewest
		// and the most tokens measured: their line is what a context
		// token adds (chunkFit) until slope is measured.
		lo, hi chunkPoint
		// cpeak is the largest layout since the prompt's last chunk was
		// read (PrefillChunkRead); run is the first chunk of its size in
		// the prompt, at ctx tokens; slope is what a context token adds
		// to a chunk token, measured between two chunks of one size of one
		// prompt (slopeOK), so a chunk's share that no token adds is not
		// counted as one.
		cpeak   int64
		run     chunkPoint
		runN    int
		slope   int64
		slopeOK bool
		// readN is the largest chunk read: a prompt's next chunk grows to
		// no size not read yet (PrefillChunkRead).
		readN int
	}
	// askNeed is the layout askRoom planned for this flush, 0 when it
	// did not: the bytes it needs, where a freed batch's buffer taken
	// again (reuseBatch) or padded (padBatch) is larger.
	askNeed int64
	// Small constants every layer re-asks for: the RoPE positions of a step
	// and the causal mask of a shape. Uploaded once, pinned.
	positions map[[2]int]*tensor
	masks     map[[4]int]*tensor
	masksMade int64 // the bytes of the masks made since the last Sweep
	// seqIDs are 0..n-1 by n, the states ssm_scan reads (SSMScan).
	seqIDs map[int]*tensor
	// lagOrder holds, per (heads, kernel), the index that puts a dynamic
	// convolution's taps in the window's order (ConvTapsDyn).
	lagOrder map[[2]int]*tensor
	// lagOrderRows is lagOrder for B rows, per (heads, kernel, rows).
	lagOrderRows map[[3]int]*tensor
	// caps holds, per (width, gate cap, up cap), the inverses of the caps
	// CappedSwiGLU multiplies both halves by.
	caps map[[3]float32]*tensor
	// zeros holds a sink logit of zero per head count (zeroSinks).
	zeros     map[int]*tensor
	minusOnes map[int]*tensor // a row of n -1s (relFlashParts' sink row)
	// freshIdxs holds RelAttendFresh's bias indices and masks.
	freshIdxs map[[3]int]*tensor
	// zeroIdx is B zeros as I32 by B: the rows a gather takes one row B
	// times by (relFlashPoolAttend).
	zeroIdx map[int]*tensor
	unit    *tensor // unitScale
	// relRows holds a chunk's attention inputs for the pass that made them.
	relRows map[[6]int]*relRows
	relPass [2]int
	// relPassHeld, when set, is the pass every attention belongs to
	// (HoldRelPass); relPassHolds counts the holds, to name each.
	relPassHeld  [2]int
	relPassHolds int
	// rec0 is the decode step being recorded (replay.go), nil otherwise.
	rec0 *recording
	// stats are the graphs computed since TakeStats (stats.go).
	stats Stats
}

// A flush records at most this many results before computing: a decode
// step is one graph, and a graph is one blocking compute with the GPU idle
// while the next is recorded. At 512 a step of the Qwen3.8-27B hybrid
// (about 2,600 results, 5,200 nodes) was six graphs: 13.5 tok/s steady on an
// A6000, 17.5 as one graph (2026-11-24). MEMDOORLLM_GGML_FLUSH overrides; 8,192
// on Inkling 2 on CUDA (memdoorllm's defaults.go), where each flush of a
// prompt is also a collection (reuseAbove).
var flushEvery = func() int {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_FLUSH")); err == nil && n > 0 {
		return n
	}
	return 4096
}()

// spreadAbove is the batch buffer size from which a flush considers moving
// its held results out (flushLocked). At 256 MiB a prompt of 15,049 tokens
// on one RTX 3090 beside Qwen4-35B's 20.9 GB of weights kept every batch of
// its last 256-token chunk whole, 88 to 228 MiB each, for the states the
// next chunk reads: 2,066 MiB of batches with 60 MiB held in them, and the
// prompt found no room at 6,400 tokens (#488).
const spreadAbove = 64 << 20

// maxNodes bounds one recording context (results and intermediates): a
// result is about two nodes, so flushEvery results leave room to spare.
const maxNodes = 32768

// batchNodes bounds the context a batched step is recorded in: the whole
// step is one graph, and 32 rows of the 27B are about 24,000 nodes.
const batchNodes = 65536

// newRec makes the recording context, the larger one while a batched step
// is recorded. Called with b.mu held.
func (b *Backend) newRec() {
	n := maxNodes
	if rs := b.rec0; rs != nil && rs.offs != nil {
		n = batchNodes
	}
	b.rec = newCtx(C.size_t(C.ggml_tensor_overhead())*C.size_t(n) + C.ggml_graph_overhead_custom(C.size_t(n), false))
	b.recCap = n
	b.recGen++
}

// New opens a GPU backend when a device library is found and a device
// answers, else the CPU one. The library is looked for beside the binary or
// in ../lib/memdoorllm (the CUDA release, as extracted or as install.sh places
// it), else next to the CPU one in the source tree (a build from source).
// With MEMDOORLLM_GGML_DEVICE unset that is CUDA's (libggml-cuda): every fast
// path's default was measured on an NVIDIA GPU, and a user who sets nothing
// on one gets it (it was the CPU, 2026-12-03). MEMDOORLLM_GGML_DEVICE=gpu also
// tries Metal (libggml-metal, unmeasured); =cpu keeps the CPU.
func New() *Backend {
	b := &Backend{kvQ8: kvSetting(), keepAffine8: affine8On, fp4Q8: fp4InputQ8}
	if libs := deviceLibs(envvar.Getenv("MEMDOORLLM_GGML_DEVICE")); len(libs) > 0 {
		for _, lib := range libs {
			if path := deviceLib(lib); path != "" {
				p := C.CString(path)
				C.ggml_backend_load(p)
				C.free(unsafe.Pointer(p))
			}
		}
		b.be = C.ggml_backend_init_by_type(C.GGML_BACKEND_DEVICE_TYPE_GPU, nil)
		b.flash = b.be != nil && flashOnGPU()
	}
	if b.be == nil {
		b.be = C.ggml_backend_cpu_init()
		b.cpu = true
		b.flash = flashOnCPU()
		threads := runtime.NumCPU()
		if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_THREADS")); err == nil && n > 0 {
			threads = n
		}
		C.ggml_backend_cpu_set_n_threads(b.be, C.int(threads))
		b.threads = threads
		if envvar.Getenv("MEMDOORLLM_GGML_REPACK") != "0" {
			b.repack = C.memdoorllm_repack_buft(b.be)
		}
	}
	b.buft = C.ggml_backend_get_default_buffer_type(b.be)
	b.name = C.GoString(C.ggml_backend_name(b.be))
	b.tracked = map[weak.Pointer[tensor]]struct{}{}
	b.positions = map[[2]int]*tensor{}
	b.masks = map[[4]int]*tensor{}
	b.seqIDs = map[int]*tensor{}
	if n := deviceCount(); n > 1 {
		b.addDevices(n)
	}
	if !b.cpu {
		jitDevice.Lock()
		jitDevice.be = b.be
		jitDevice.Unlock()
	}
	return b
}

// deviceLib is the first place a device library is found, "" when nowhere.
// deviceLibs are the device libraries New loads for a MEMDOORLLM_GGML_DEVICE
// value: CUDA's when unset, Metal's as well for gpu, none for cpu.
func deviceLibs(device string) []string {
	switch strings.ToLower(device) {
	case "":
		return []string{"libggml-cuda.so"}
	case "gpu":
		return []string{"libggml-metal.dylib", "libggml-cuda.so"}
	}
	return nil
}

func deviceLib(lib string) string {
	var exe string
	if p, err := os.Executable(); err == nil {
		if p, err = filepath.EvalSymlinks(p); err == nil {
			exe = filepath.Dir(p)
		}
	}
	return firstFile(lib, releaseLibDirs(exe), libDir())
}

// releaseLibDirs are where a release keeps the libraries of the binary in
// exe: beside it, then ../lib/memdoorllm.
func releaseLibDirs(exe string) []string {
	if exe == "" {
		return nil
	}
	return []string{exe, filepath.Join(exe, "..", "lib", "memdoorllm")}
}

func firstFile(name string, dirs []string, last string) string {
	for _, dir := range append(dirs, last) {
		p := filepath.Join(dir, name)
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

func libDir() string {
	_, file, _, _ := runtime.Caller(0)
	dir := file[:strings.LastIndex(file, "/")] + "/third_party/"
	switch runtime.GOOS + "-" + runtime.GOARCH {
	case "darwin-arm64":
		return dir + "macos-arm64/lib"
	case "linux-amd64":
		return dir + "ubuntu-x64/lib"
	default:
		return dir + "ubuntu-arm64/lib"
	}
}

func (b *Backend) Version() string { return "ggml-" + b.name }

// jitDevice is the first GPU's backend, while one is open: JIT modules
// load into its context (jitBuild).
var jitDevice struct {
	sync.Mutex
	be C.ggml_backend_t
}

// jitDeviceCurrent makes the first GPU current on the calling thread, the
// thread locked by the caller.
func jitDeviceCurrent() {
	jitDevice.Lock()
	defer jitDevice.Unlock()
	if jitDevice.be != nil {
		C.ggml_backend_synchronize(jitDevice.be)
	}
}

func (b *Backend) Close() {
	first := b.be
	if len(b.devs) > 0 {
		first = b.devs[0].be // b.be is the current device's
	}
	jitDevice.Lock()
	if jitDevice.be == first {
		jitDevice.be = nil
	}
	jitDevice.Unlock()
	b.mu.Lock()
	defer b.mu.Unlock()
	b.flushLocked()
	settle()
	for wp := range b.tracked {
		if t := wp.Value(); t != nil {
			t.free()
		}
	}
	b.tracked = map[weak.Pointer[tensor]]struct{}{}
	jitForgetFreed()
	memMu.Lock()
	drainOwned(b.buft)
	memMu.Unlock()
	for i := range b.devs {
		if i != b.cur {
			drainOwned(b.devs[i].buft)
			C.ggml_backend_free(b.devs[i].be)
		}
	}
	b.devs = nil
	if b.be != nil {
		C.ggml_backend_free(b.be)
		b.be = nil
	}
}

// ---- tensors ----

// tensor is one ggml tensor in its own buffer. shape is memdoorllm's row-major
// shape; ggml's ne is the same list reversed (ne0 innermost).
type tensor struct {
	t *C.struct_ggml_tensor
	// native: a weight in a type a GGUF stores, its bytes the file's
	// (GGUFWeight): dt does not say its type, and ggml decodes its rows.
	native bool
	ctx    *C.struct_ggml_context  // a leaf's own context and buffer …
	buf    C.ggml_backend_buffer_t //
	grp    *batch                  // … or the batch a computed result lives in
	deps   []*tensor               // the inputs a recorded node reads, held until it is computed
	// via holds what a pending input reads, through that input's own holder
	// rather than the input itself (which may be a temporary the model
	// drops): a residual chain shares its ancestry by reference, not by copy
	// (a copied list doubled every layer and ate 64 GB of host memory on
	// the 27B, 2026-10-26).
	via   *depHolder
	shape []int
	dt    engine.DType
	where string     // the op's call site, kept when tracing or checking
	quant *quantCall // set on a QuantMatmul result: what a dump needs to replay it
	// picked, on a mask PickedMask made: the picks it was made from, for
	// an attention that reads each group of queries' picked keys only
	// (SDPAMasked, sdpaPicked).
	picked *pickedSrc
	q4     *tensor // the Q4_1 repack of a packed weight, built once
	// offCols, on an 8-bit weight's Q8_0 codes: the columns after the codes
	// that hold its per-group offsets (affine8), 0 for any other tensor.
	offCols int
	// sums is this tensor followed by what an 8-bit weight's offset columns
	// multiply (affine8Input), for groups of sumsGS values along its last
	// axis: made for the first 8-bit weight that multiplies it and read by
	// the others (q, k and v share an input; so do gate and up).
	sums   *tensor
	sumsGS int
	f32w   *tensor // a small bf16 weight's f32 copy (f32Weight)
	// view is the strided view of a result this tensor is the copy of (a
	// cut of its last axis, lazySlices), in the recording viewGen: a reader
	// whose kernel takes strides reads it where it lies (inPlace), and a
	// copy nobody reads is not computed.
	view    *C.struct_ggml_tensor
	viewGen uint64
	// aliasOf: a weight read in another shape over its own memory
	// (reshapedWeight); transposeOf: a 2D weight's transpose as a view,
	// which MatMul reads as the weight (Transpose).
	aliasOf, transposeOf *tensor
	// across is this result's copy on device acrossDev (acrossLocked).
	across    *tensor
	acrossDev int
	// loaded: pinned by PinAll, a weight of the load; a state the model
	// pins after each step (Pin) is not one, whatever isWeight says.
	loaded bool
	// ofLoaded: computed from weights of the load alone (a cast, a norm's
	// f32 copy): pinned (Pin), it is one too.
	ofLoaded bool
	// made holds what was made of a weight once and is kept with it, by
	// what it is for: its transpose for a matmul, a convolution's taps.
	// Each lives as long as it is held: by the weight or by a node that
	// reads it.
	made map[string]*tensor
	// pairRows: a stack of experts whose repack takes the even output rows
	// first, then the odd ones (PairRows).
	pairRows bool
	// off is the position of the first token of a cache cut by TrimFront
	// and not yet in a buffer of its own (firstPos).
	off int
	// input: a recorded step writes it before each run; never a weight.
	input bool
	pin   bool // survives Sweep
	freed bool
	// copying counts the copies to host memory queued on the copy stream
	// that still read this tensor (hostcopy.go); a free meanwhile is done
	// when they have run (freeLater).
	copying   int
	freeLater bool
	// gathered: rows of this packed weight were taken (the embedding), so
	// its words stay after the repack; a weight only ever multiplied keeps
	// the Q4_1 copy alone.
	gathered bool
	// hostRows are rows of a gathered weight read to the host, kept when
	// rowsKept (MEMDOORLLM_GGML_HOST_ROWS): row id -> words, scales, biases.
	hostRows   map[int32]*hostRow
	hostRowsMu sync.Mutex
	dropped    bool // the words are gone: only QuantMatmul may use it now
	pooled     bool // buf came from ownPool and goes back to it
	// piece: the tensor's memory is piece pieceAt of a slab (slab.go), buf nil.
	piece   *slab
	pieceAt int
	replay  bool // a cache view a recorded step reads, padded to its bucket
	// host holds a small I32 leaf's values (token ids, made from Go), and
	// gather marks rows taken from a leaf at such ids: Dequantize reads
	// those rows of the weight itself instead of reading the graph back.
	host     []int32
	gather   *gatherRef
	cacheLen int  // a cache view: tokens in use along the token axis
	q8       bool // a copy of a Q8_0 cache, kept Q8_0 (kv8)

	// jitRoute is an MoE layer's expert ids made into each expert's token
	// list once (jitmoe.go), shared by the layer's gathered matmuls.
	jitRoute *tensor
}

type quantCall struct{ groupSize, bits int }

// batch is one flushed graph's context and buffer, shared by its results and
// released when the last of them goes.
type batch struct {
	ctx    *C.struct_ggml_context
	buf    C.ggml_backend_buffer_t // a cache's or a pool's buffer
	pooled bool                    // buf is given back to ownPool, not freed (cachePool)
	galloc C.ggml_gallocr_t        // the graph allocator that laid the batch out, owning its buffer
	// leaves: the leaves over its results, of a recorded step's segment on
	// one of several devices (sealLocked): later graphs read them.
	leaves *C.struct_ggml_context
	refs   int
	// A cache buffer: base is the f16 tensor holding the whole capacity,
	// every cache tensor a view of a prefix of it; Pin leaves it in place.
	base *C.struct_ggml_tensor
	cap  int // capacity along the token axis
	// vt is a value cache laid out tokens innermost, the way attention's
	// v·scores reads it (AppendValues); its views are permuted back.
	vt bool
	// off is the position of the cache's first token: 0, or what TrimFront
	// has dropped before it.
	off int
}

// memMu guards the refcounts and the buffer pool that finalizers touch from
// their own goroutine while the engine records and flushes.
var memMu sync.Mutex

// ownPool keeps the buffers own gave survivors once they are freed, by
// buffer type and size, for the next ones: a decode step pins the same
// caches every token, and a buffer of its own per cache per token is a
// device allocation and a free each (cudaMalloc and cudaFree, which
// synchronize), 4.6 s of the 27B's 19.9 s over 272 tokens on an H100,
// 2026-11-22. At most ownPoolMax bytes are kept; past it a buffer is freed.
// A buffer no survivor took for ownPoolAge graphs is freed too: the sizes
// a prompt's survivors take (its convolutions' inputs, a cache copied out)
// come back only with a prompt of the same length, and kept to the cap
// they were 54% of what 4 conversations of the tiny Inkling held, 46%
// at 32 (TestGGMLMeasureMemory). Guarded by memMu.
var ownPool = struct {
	free  map[ownKey][]ownBuf
	bytes C.size_t
}{free: map[ownKey][]ownBuf{}}

type ownKey struct {
	buft C.ggml_backend_buffer_type_t
	size C.size_t
}

// ownBuf is a kept buffer and the graph count when it was given back.
type ownBuf struct {
	buf C.ggml_backend_buffer_t
	at  int64
}

func ownPoolMax() C.size_t {
	if cachePool() {
		return 4 << 30 // a prompt's caches, freed while the next prompts are read
	}
	return 1 << 30
}

// ownPoolAge is how many graphs (flushes and runs of a recorded step) a
// kept buffer waits to be taken again before it is freed: a decode step's
// survivors come back the next step.
const ownPoolAge = 64

// graphs counts the graphs computed (flushes and runs of a recorded
// step), the clock of the kept buffers' age.
var graphs atomic.Int64

// Graphs is the graphs computed since the process began: a forward that
// reads nothing back to the host is one.
func Graphs() int64 { return graphs.Load() }

// GraphPeak is the most working memory a graph was laid out in since the
// last call, 0 when none was: what a forward takes of the device beside
// what it keeps.
func (b *Backend) GraphPeak() int64 {
	n := b.graphPeak
	b.graphPeak = 0
	return n
}

// takeOwned is a buffer of size from the pool, else a new one; nil when
// the device has no room. Called with memMu held.
func (b *Backend) takeOwned(buft C.ggml_backend_buffer_type_t, size C.size_t) C.ggml_backend_buffer_t {
	k := ownKey{buft, size}
	if l := ownPool.free[k]; len(l) > 0 {
		buf := l[len(l)-1].buf
		ownPool.free[k] = l[:len(l)-1]
		ownPool.bytes -= size
		b.relabel(buf, heldSurvivors)
		return buf
	}
	buf := C.ggml_backend_buft_alloc_buffer(buft, size)
	b.noteBuf(buf, heldSurvivors)
	return buf
}

// giveOwned puts a freed survivor's buffer back. Called with memMu held.
func giveOwned(buf C.ggml_backend_buffer_t) {
	size := C.ggml_backend_buffer_get_size(buf)
	if ownPool.bytes+size > ownPoolMax() {
		freeBuf(buf)
		return
	}
	k := ownKey{C.ggml_backend_buffer_get_type(buf), size}
	ownPool.free[k] = append(ownPool.free[k], ownBuf{buf, graphs.Load()})
	ownPool.bytes += size
}

// ageOwned counts a graph and, every few, frees the kept buffers that
// waited ownPoolAge graphs. Takes memMu.
func ageOwned() {
	now := graphs.Add(1)
	if now%(ownPoolAge/4) != 0 {
		return
	}
	memMu.Lock()
	defer memMu.Unlock()
	for k, l := range ownPool.free {
		kept := l[:0]
		for _, o := range l {
			if now-o.at > ownPoolAge {
				freeBuf(o.buf)
				ownPool.bytes -= k.size
			} else {
				kept = append(kept, o)
			}
		}
		if len(kept) == 0 {
			delete(ownPool.free, k)
		} else {
			ownPool.free[k] = kept
		}
	}
}

// drainOwned frees the pooled buffers of buft. Called with memMu held.
func drainOwned(buft C.ggml_backend_buffer_type_t) {
	for k, l := range ownPool.free {
		if k.buft != buft {
			continue
		}
		for _, o := range l {
			freeBuf(o.buf)
			ownPool.bytes -= k.size
		}
		delete(ownPool.free, k)
	}
}

// release drops one reference; called with memMu held.
func (g *batch) release() {
	g.refs--
	if g.refs > 0 {
		return
	}
	if g.buf != nil {
		if g.pooled {
			giveOwned(g.buf)
		} else {
			freeBuf(g.buf)
		}
	}
	if g.galloc != nil {
		freeGalloc(g.galloc)
	}
	if g.ctx != nil {
		freeCtx(g.ctx, "a batch's context")
	}
	if g.leaves != nil {
		freeCtx(g.leaves, "a segment's leaves")
	}
	g.buf, g.galloc, g.ctx, g.leaves = nil, nil, nil, nil
}

// pendingRef is a recorded, not yet computed result: its node in the
// recording context, and the result itself weakly, so the flush can tell a
// temporary the model has dropped from a result it still holds. In check
// mode every result is held, to be read back after the compute.
type pendingRef struct {
	node   *C.struct_ggml_tensor
	wp     weak.Pointer[tensor]
	strong *tensor
	bytes  C.size_t
	site   string // MEMDOORLLM_GGML_PROF: the backend method that recorded it
}

// reuseAbove is the batch size, in bytes, from which a flush asks the
// collector which results are still held before laying the batch out: a
// collection costs a millisecond, which a decode step's small batch does
// not pay and a prefill chunk's hundreds of megabytes do
// (MEMDOORLLM_GGML_REUSE_ABOVE, in MiB, overrides).
var reuseAbove = func() C.size_t {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_REUSE_ABOVE")); err == nil && n >= 0 {
		return C.size_t(n) << 20
	}
	return 64 << 20
}()

// depHolder is what a pending result keeps alive for the nodes that read
// it: its direct inputs and, by reference, the holders of its own pending
// inputs. Reachable from the result and from every pending node that reads
// it, until the flush that computes them.
type depHolder struct {
	deps []*tensor
	via  []*depHolder
}

// pendingInput reports whether a tensor is a recorded result not yet
// computed: it has no memory of its own that a dependency would keep alive,
// its node lives in the recording context.
func pendingInput(t *tensor) bool {
	return t.grp == nil && t.ctx == nil && t.buf == nil && t.t != nil && t.t.data == nil
}

func (t *tensor) Shape() []int { return append([]int(nil), t.shape...) }

// free releases what the tensor holds; a recorded, never computed node has
// nothing of its own yet and is left to its flush. Idempotent.
func (t *tensor) free() {
	memMu.Lock()
	defer memMu.Unlock()
	if t.copying > 0 {
		t.freeLater = true
		return
	}
	if t.freed || t.grp == nil && t.ctx == nil && t.buf == nil && t.piece == nil && t.q4 == nil && t.f32w == nil {
		return
	}
	t.freed = true
	if t.grp != nil {
		t.grp.release()
		t.grp = nil
	}
	if t.dropped {
		t.t = nil
	}
	if t.buf != nil {
		if t.pooled {
			giveOwned(t.buf)
		} else {
			freeingWhere = fmt.Sprintf("%v made at %s", t.shape, t.where)
			freeBuf(t.buf)
			freeingWhere = ""
		}
		t.buf, t.pooled = nil, false
	}
	if t.piece != nil {
		giveSurvivor(nil, t.piece, t.pieceAt)
		t.piece = nil
	}
	if t.ctx != nil {
		freeCtx(t.ctx, fmt.Sprintf("a tensor's context %v %s", t.shape, t.where))
		t.ctx = nil
	}
	if t.q4 != nil {
		q := t.q4
		t.q4 = nil
		memMu.Unlock()
		q.free()
		memMu.Lock()
	}
	t.sums = nil
	// What was made of a weight is let go, not freed: an op takes it as an
	// input of its own (the gate mix's stacked halves), and a graph still
	// read it when its weight was collected. Its finalizer frees it once
	// nothing holds it. Freeing it here was a use after free under a
	// compute on 4 CPU threads (AddressSanitizer): the gate mix test failed
	// 36 runs of 200 (finding 414).
	t.made = nil
	if t.f32w != nil {
		w := t.f32w
		t.f32w = nil
		memMu.Unlock()
		w.free()
		memMu.Lock()
	}
	t.deps, t.via = nil, nil
}

func as(t engine.Tensor) *tensor { return t.(*tensor) }

func numel(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// ne is ggml's dimension list for a memdoorllm shape: the same list reversed
// (ne0 innermost). ggml has four dimensions; a memdoorllm shape with more (the
// MoE gather's [lead…, K, 1, out]) folds its leading dims into ne3, which
// is right for every elementwise op and reshape, the only ops such tensors
// meet.
func ne(shape []int) [4]C.int64_t {
	out := [4]C.int64_t{1, 1, 1, 1}
	if len(shape) > 4 {
		lead := 1
		for _, d := range shape[:len(shape)-3] {
			lead *= d
		}
		shape = append([]int{lead}, shape[len(shape)-3:]...)
	}
	for i, d := range shape {
		out[len(shape)-1-i] = C.int64_t(d)
	}
	return out
}

func ggmlType(dt engine.DType) C.enum_ggml_type {
	switch dt {
	case engine.F16:
		return C.GGML_TYPE_F16
	case engine.BF16:
		return C.GGML_TYPE_BF16
	case engine.I32, engine.U32:
		return C.GGML_TYPE_I32
	case engine.U8:
		return C.GGML_TYPE_I8
	default:
		return C.GGML_TYPE_F32
	}
}

const ctxMem = 64 * 1024 // tensors and graph metadata, no data (no_alloc)

// newFrom allocates a tensor of dt/shape in its own buffer and fills it.
func (b *Backend) newFrom(dt engine.DType, shape []int, raw unsafe.Pointer, size int) *tensor {
	ctx := newCtx(ctxMem)
	n := ne(shape)
	t := C.memdoorllm_new(ctx, ggmlType(dt), n[0], n[1], n[2], n[3])
	buf := b.allocCtx(ctx)
	if buf == nil {
		C.ggml_free(ctx)
		panic(fmt.Sprintf("ggml: no room on the device for a leaf of %v", shape))
	}
	b.noteBuf(buf, heldLeaves)
	logAlloc("leaf", C.ggml_nbytes(t), shape)
	if size > 0 {
		// A leaf's buffer is new: no graph still computing reads or writes
		// it, so its copy waits for none on a GPU (ggml-cuda copies and
		// waits on a stream of its own), and the host records on while
		// the GPU computes (lateFree). MEMDOORLLM_GGML_LEAF_SETTLE=1 waits.
		if b.cpu || leafSettle {
			settle()
		}
		C.ggml_backend_tensor_set(t, raw, 0, C.size_t(size))
	}
	out := &tensor{t: t, ctx: ctx, buf: buf, shape: append([]int(nil), shape...), dt: dt}
	b.track(out)
	b.mu.Lock()
	if b.rec0 != nil {
		b.rec0.leaves = append(b.rec0.leaves, out)
	}
	b.mu.Unlock()
	return out
}

// leafSettle is MEMDOORLLM_GGML_LEAF_SETTLE=1: a new leaf's copy waits for
// a flush still computing (newFrom).
var leafSettle = envvar.Getenv("MEMDOORLLM_GGML_LEAF_SETTLE") == "1"

// Zeros is a tensor of zeros made on the device: a memset, no host copy
// (engine.Zeroer).
func (b *Backend) Zeros(dt engine.DType, shape ...int) engine.Tensor {
	t := b.newFrom(dt, shape, nil, 0)
	if b.cpu || leafSettle {
		// A new buffer: on a GPU no graph computing reads it (newFrom).
		settle()
	}
	C.ggml_backend_tensor_memset(t.t, 0, 0, C.ggml_nbytes(t.t))
	return t
}

// newWeight is a pinned weight of a ggml type (a repacked quantized one),
// filled from raw.
func (b *Backend) newWeight(typ C.enum_ggml_type, shape []int, raw []byte, what string) *tensor {
	ctx := newCtx(ctxMem)
	n := ne(shape)
	t := C.memdoorllm_new(ctx, typ, n[0], n[1], n[2], n[3])
	buf := C.ggml_backend_alloc_ctx_tensors(ctx, b.be)
	if buf == nil {
		C.ggml_free(ctx)
		panic(fmt.Sprintf("ggml: no room on the device for the %s %v", what, shape))
	}
	b.noteBuf(buf, heldWeights)
	logAlloc(what, C.ggml_nbytes(t), shape)
	settle()
	C.ggml_backend_tensor_set(t, unsafe.Pointer(&raw[0]), 0, C.size_t(len(raw)))
	return &tensor{t: t, ctx: ctx, buf: buf, shape: shape, dt: engine.F16, pin: true}
}

// dropPacked frees what a repacked weight was made from once the repack
// holds it: its packed words and, with them, its scales and zero points
// (nil for none), which nothing reads after. The repack of a stack of
// experts kept its scales twice, in the repack and as they were loaded:
// 1.3 GB of an RTX 5090's memory on Inkling 2 Mini (2026-11-28). A weight
// whose rows are gathered (the embedding) keeps all of them.
func (b *Backend) dropPacked(tw *tensor, rest ...*tensor) {
	if tw.gathered || tw.buf == nil {
		return
	}
	for _, t := range append([]*tensor{tw}, rest...) {
		if t == nil || t.buf == nil || t.gathered || t.grp != nil {
			continue
		}
		freeBuf(t.buf)
		freeCtx(t.ctx, fmt.Sprintf("a packed weight's source %v", t.shape))
		t.buf, t.ctx, t.t, t.dropped = nil, nil, nil, true
		if w := t.f32w; w != nil {
			t.f32w = nil
			w.free()
		}
	}
}

// track registers a tensor for Sweep (weakly) and for the collector.
func (b *Backend) track(t *tensor) {
	if (freeLog || ctxCheck) && t.where == "" {
		if ctxCheck {
			t.where = stackNames(8)
		} else {
			_, file, line, _ := runtime.Caller(2)
			t.where = fmt.Sprintf("%s:%d", file[strings.LastIndex(file, "/")+1:], line)
		}
	}
	runtime.SetFinalizer(t, func(x *tensor) {
		if freeLog && !x.freed {
			fmt.Fprintf(os.Stderr, "ggml finalizer: %v %s cache=%v grp=%v\n", x.shape, x.where, x.cacheLen, x.grp != nil)
		}
		x.free()
	})
	b.mu.Lock()
	b.tracked[weak.Make(t)] = struct{}{}
	b.mu.Unlock()
	b.loose.Store(true)
}

func (b *Backend) FromFloats(data []float32, shape ...int) engine.Tensor {
	if len(data) == 0 {
		return b.newFrom(engine.F32, shape, nil, 0)
	}
	return b.newFrom(engine.F32, shape, unsafe.Pointer(&data[0]), len(data)*4)
}

func (b *Backend) FromInt32(data []int32, shape ...int) engine.Tensor {
	if len(data) == 0 {
		return b.newFrom(engine.I32, shape, nil, 0)
	}
	t := b.newFrom(engine.I32, shape, unsafe.Pointer(&data[0]), len(data)*4)
	if len(data) <= maxHostIDs {
		t.host = append([]int32(nil), data...)
	}
	return t
}

// maxHostIDs is the most token ids a leaf keeps on the host for gathers.
const maxHostIDs = 4096

// gatherRef is rows of a leaf weight taken at ids the host knows.
type gatherRef struct {
	src, ids *tensor
}

// leafRow is row r of a 2-D leaf as float32s, read from the device.
func leafRow(src *tensor, r int) []float32 {
	cols := src.shape[len(src.shape)-1]
	switch src.dt {
	case engine.I32, engine.U32:
		v := make([]int32, cols)
		settle()
		C.ggml_backend_tensor_get(src.t, unsafe.Pointer(&v[0]), C.size_t(r)*C.size_t(src.t.nb[1]), C.size_t(4*cols))
		out := make([]float32, cols)
		for i, x := range v {
			out[i] = math.Float32frombits(uint32(x)) // the words, bit for bit
		}
		return out
	case engine.F16, engine.BF16:
		v := make([]uint16, cols)
		settle()
		C.ggml_backend_tensor_get(src.t, unsafe.Pointer(&v[0]), C.size_t(r)*C.size_t(src.t.nb[1]), C.size_t(2*cols))
		out := make([]float32, cols)
		for i, h := range v {
			if src.dt == engine.BF16 {
				out[i] = math.Float32frombits(uint32(h) << 16)
			} else {
				out[i] = f16tof32(h)
			}
		}
		return out
	}
	out := make([]float32, cols)
	settle()
	C.ggml_backend_tensor_get(src.t, unsafe.Pointer(&out[0]), C.size_t(r)*C.size_t(src.t.nb[1]), C.size_t(4*cols))
	return out
}

// dequantRows is rows of an affine-quantized leaf (words, scales, biases)
// dequantized on the host, one row after the other. A row asked for twice
// is read from the device once, and the rows of a prompt are dequantized on
// every core: read and dequantized one at a time, a 1,530-token prompt of
// the 27B spent 0.3 s here.
func dequantRows(w, sc, bi *tensor, rows []int32, groupSize, bits int) []float32 {
	valsPerWord := 32 / bits
	P := w.shape[len(w.shape)-1]
	in := P * valsPerWord
	out := make([]float32, len(rows)*in)
	type src struct{ words, s, b []float32 }
	first := make(map[int32]int, len(rows)) // a row's first place in rows
	var uniq []int                          // the places read from the device
	srcs := make([]src, len(rows))
	for i, r := range rows {
		if _, ok := first[r]; ok {
			continue
		}
		first[r] = i
		uniq = append(uniq, i)
		if hr := w.keptRow(sc, bi, r); hr != nil {
			srcs[i] = src{hr.words, hr.s, hr.b}
			continue
		}
		srcs[i] = src{leafRow(w, int(r)), leafRow(sc, int(r)), leafRow(bi, int(r))}
	}
	one := func(i int) {
		dequantRow(out[i*in:(i+1)*in], srcs[i].words, srcs[i].s, srcs[i].b, groupSize, bits)
	}
	if workers := min(runtime.NumCPU(), len(uniq)/8); workers > 1 {
		var wg sync.WaitGroup
		for k := 0; k < workers; k++ {
			wg.Add(1)
			go func(k int) {
				defer wg.Done()
				for u := k; u < len(uniq); u += workers {
					one(uniq[u])
				}
			}(k)
		}
		wg.Wait()
	} else {
		for _, i := range uniq {
			one(i)
		}
	}
	for i, r := range rows {
		if f := first[r]; f != i {
			copy(out[i*in:(i+1)*in], out[f*in:(f+1)*in])
		}
	}
	return out
}

// rowsKept is MEMDOORLLM_GGML_HOST_ROWS=1: an embedding row read to the host
// stays there, and the next prompt with that token reads nothing from the
// device. Each read waited for the GPU to finish the prompt before: the next
// prompt's graph was not built beside it (finding 211).
func rowsKept() bool { return envvar.Getenv("MEMDOORLLM_GGML_HOST_ROWS") == "1" }

// hostRow is a quantized row as dequantRows reads it.
type hostRow struct{ words, s, b []float32 }

// keptRow is row r of the weight w with its scales and biases, read from the
// device once and kept on w; nil when rowsKept is off.
func (w *tensor) keptRow(sc, bi *tensor, r int32) *hostRow {
	if !rowsKept() {
		return nil
	}
	w.hostRowsMu.Lock()
	defer w.hostRowsMu.Unlock()
	if hr := w.hostRows[r]; hr != nil {
		return hr
	}
	if w.hostRows == nil {
		w.hostRows = map[int32]*hostRow{}
	}
	hr := &hostRow{leafRow(w, int(r)), leafRow(sc, int(r)), leafRow(bi, int(r))}
	w.hostRows[r] = hr
	return hr
}

// dequantRow is one row's values, q*scale + bias a group: out has a value
// for each of the words' packed codes.
func dequantRow(out, words, s, bb []float32, groupSize, bits int) {
	valsPerWord := 32 / bits
	mask := uint32((1 << bits) - 1)
	if groupSize%valsPerWord != 0 {
		for j := range out {
			q := (math.Float32bits(words[j/valsPerWord]) >> uint((j%valsPerWord)*bits)) & mask
			out[j] = float32(q)*s[j/groupSize] + bb[j/groupSize]
		}
		return
	}
	wordsPerGroup := groupSize / valsPerWord
	for g := 0; g*groupSize < len(out); g++ {
		sg, bg := s[g], bb[g]
		o := out[g*groupSize:]
		for wi, word := range words[g*wordsPerGroup : min((g+1)*wordsPerGroup, len(words))] {
			u := math.Float32bits(word)
			for k := 0; k < valsPerWord; k++ {
				o[wi*valsPerWord+k] = float32((u>>uint(k*bits))&mask)*sg + bg
			}
		}
	}
}

func (b *Backend) FromRaw(dt engine.DType, raw []byte, shape ...int) engine.Tensor {
	if len(raw) == 0 {
		return b.newFrom(dt, shape, nil, 0)
	}
	return b.newFrom(dt, shape, unsafe.Pointer(&raw[0]), len(raw))
}

// ---- eager graph execution ----

// op records the node fn makes in the recording context; nothing runs until
// a flush. The inputs are held by the result until then, so a temporary only
// the closure referred to stays alive for the compute. The node must not be
// a view (wrap views in cont).
func (b *Backend) op(dt engine.DType, shape []int, inputs []*tensor, fn func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor) *tensor {
	for _, in := range inputs {
		if in != nil {
			b.f32Weight(in)
		}
	}
	b.mu.Lock()
	if trace {
		_, file, line, _ := runtime.Caller(1)
		var ins []string
		for _, in := range inputs {
			if in != nil {
				ins = append(ins, fmt.Sprintf("%v/%d", in.shape, in.dt))
			}
		}
		fmt.Fprintf(os.Stderr, "ggml op %s:%d %s -> %v at %s\n", file[strings.LastIndex(file, "/")+1:], line, strings.Join(ins, " "), shape, modelSite())
	}
	var moved []crossing
	if len(b.devs) > 1 {
		moved = b.placeLocked(inputs)
	}
	if b.rec == nil {
		b.newRec()
	}
	node := fn(b.rec)
	if b.accF32 {
		C.memdoorllm_acc_f32(node, 6)
	}
	restore(moved)
	if ctxCheck {
		noteNodeSite(node, stackNames(4))
	} else if copiesOn {
		noteNodeSite(node, modelSite())
	}
	out := &tensor{t: node, shape: append([]int(nil), shape...), dt: dt}
	if len(b.devs) > 1 {
		out.ofLoaded = ofLoaded(inputs)
	}
	for _, m := range moved {
		out.deps = append(out.deps, m.cp) // the copy the node reads, until it is computed
	}
	if check {
		_, file, line, _ := runtime.Caller(1)
		out.where = fmt.Sprintf("%s:%d", file[strings.LastIndex(file, "/")+1:], line)
	}
	for _, in := range inputs {
		// A dependency keeps an input's memory until this node is computed.
		// An input that is itself pending has none yet, its node lives in
		// the same context: holding it would keep a dropped temporary alive
		// and make the flush give it memory of its own. What it reads is
		// held in its place: a pending input's own dependencies, so the
		// leaf at the bottom of a chain the model dropped stays until the
		// chain is computed (freed under the graph on the 27B's load, 2026-10-26).
		if in == nil {
			continue
		}
		if check || !pendingInput(in) {
			out.deps = append(out.deps, in)
		} else {
			if out.via == nil {
				out.via = &depHolder{}
			}
			if in.via == nil {
				in.via = &depHolder{deps: in.deps}
			}
			out.via.via = append(out.via.via, in.via)
		}
	}
	if out.via != nil {
		out.via.deps = out.deps
	}
	ref := pendingRef{node: node, wp: weak.Make(out), bytes: C.ggml_nbytes(node)}
	if check {
		ref.strong = out
	}
	if prof || b.traceSites.Load() {
		ref.site = profSite()
	}
	b.pending = append(b.pending, ref)
	full := (len(b.pending) >= flushEvery || prof) && b.rec0 == nil
	if full {
		b.flushHeld()
	}
	b.mu.Unlock()
	b.track(out)
	for _, m := range moved {
		if m.fresh {
			b.track(m.cp)
		}
	}
	return out
}

// flushLocked computes every recorded node as one graph into one buffer the
// batch shares, then detaches the results: a computed node still pointing at
// its sources would make a later graph walk (and recompute) the whole
// history across every earlier context. Called with b.mu held.
func (b *Backend) flushLocked() {
	if (len(b.pending) == 0 && len(b.extra) == 0) || b.rec == nil {
		return
	}
	if b.rec0 != nil {
		b.rec0.spoilAt("a flush mid-step", ", from "+callers()) // a readback: the step is computed as it comes
		b.runSealed(b.rec0)                                     // what other devices recorded before it
	}
	ctx, pending := b.rec, b.pending
	b.rec, b.pending = nil, nil
	t0 := time.Now()
	// Which results does the model still hold? Those are the batch's
	// outputs and get memory of their own; a result nothing holds is a
	// temporary, consumed inside this graph or by nothing, and ggml's graph
	// allocator lets the temporaries share memory in the order they die.
	// Every result used to get its own: a 32-token prefill chunk of the 27B
	// hybrid held 2.2 GB of them until the chunk's sweep, on an L4 with
	// 3 GB to spare beside the weights (2026-10-26).
	var total C.size_t
	for _, p := range pending {
		total += p.bytes
	}
	// A sweep's flush knows what is held without the collector: Sweep frees
	// every result not pinned right after it, so those are temporaries.
	if !check && !b.sweeping && total >= reuseAbove {
		runtime.GC()
	}
	live := make([]*tensor, 0, len(pending))
	var aliased map[*tensor]bool // results whose memory is another tensor's
	for _, p := range pending {
		t := p.strong
		if t == nil {
			t = p.wp.Value()
		}
		if t != nil && (check || !b.sweeping || t.pin) {
			live = append(live, t)
			// A backend's op fusion (ggml-cuda folds a SiLU into the
			// multiply after it, a matmul into the add after it) skips
			// writing a fused node's own buffer unless it is flagged an
			// output; without the flag the 30B MoE read never-written
			// memory as its activations.
			keep(p.node)
			if viewOfLeaf(t.t) {
				if aliased == nil {
					aliased = map[*tensor]bool{}
				}
				aliased[t] = true
			}
			if viewOfResult(t.t) {
				// A strided view of a result of this graph (SliceView)
				// that the model still holds: the copy that gives it
				// memory of its own takes only the same layout, so it is
				// made contiguous here. Without it a long forward that
				// flushed while one was held aborted the process
				// (GGML_ASSERT(ggml_are_same_layout), finding 260).
				t.t = C.ggml_cont(ctx, t.t)
				keep(t.t)
			}
		}
	}
	g := C.ggml_new_graph_custom(ctx, C.size_t(b.recCap), false)
	extra, extraDeps := b.extra, b.extraDeps
	b.extra, b.extraDeps = nil, nil
	defer releaseGrps(b.takeGrps())
	if ctxCheck {
		roots := append([]*C.struct_ggml_tensor(nil), extra...)
		for _, t := range live {
			roots = append(roots, t.t)
		}
		checkFreedSrcs(roots)
	}
	for _, e := range extra {
		C.ggml_build_forward_expand(g, e) // first in the graph: the cache writes
	}
	for _, t := range live {
		C.ggml_build_forward_expand(g, t.t) // a dropped result nothing reads is not computed at all
	}
	b.jitFuse(g)
	noteGraph(g)
	t1 := time.Now()
	b.askNeed = 0
	b.askRoom(g)
	tAsk := time.Now()
	galloc := b.reuseGalloc
	b.reuseGalloc = nil
	if galloc == nil {
		galloc = C.ggml_gallocr_new(b.buft)
	}
	if pad := b.padBatch; pad > 0 {
		b.padBatch = 0
		roomy := C.ggml_get_mem_size(ctx)-C.ggml_used_mem(ctx) > 2*C.ggml_tensor_overhead()
		if free := b.quickFree(); roomy && free > pad+askRoomMargin+int64(b.lastBatch.bytes) {
			// A leaf no node reads: its bytes are laid out in the batch
			// and never computed (askRoom, padBatch).
			C.ggml_build_forward_expand(g, C.ggml_new_tensor_1d(ctx, C.GGML_TYPE_I8, C.int64_t(pad)))
		}
	}
	laid := allocGraph(galloc, g)
	if !laid {
		// What the device holds for results nobody holds any more is
		// freed by finalizers after a collection, and freed survivors'
		// buffers wait in the pool to be taken again: both are given
		// back before the layout is tried once more. 20 conversations of
		// the 27B on an RTX 5090 failed a batch of 62 results while rows
		// moved, at 31 of 32 GB (2026-11-30).
		// Each try takes a new allocator: one whose buffer failed lays
		// the graph out again over no buffer (a SIGSEGV on an RTX 5090,
		// 2026-12-01).
		// The layout is tried after each round of the reclaim: the first
		// frees a prompt read's batch, which is what the next read of
		// the same length needs, and the three rounds took 17 ms of a
		// 1,139-token read of Inkling 2 Mini (finding 269).
		before := b.devFree()
		rounds := 0
		for !laid && rounds < reclaimRounds {
			C.ggml_gallocr_free(galloc)
			b.reclaimRound()
			rounds++
			galloc = C.ggml_gallocr_new(b.buft)
			laid = allocGraph(galloc, g)
		}
		fmt.Fprintf(os.Stderr, "ggml: no room for a batch of %d results: %.1f MiB free after a reclaim of %d rounds, %.1f before; the largest nodes: %s; %s\n",
			len(pending), float64(b.devFree())/(1<<20), rounds, float64(before)/(1<<20), largestNodes(g, 4), b.Resident())
		if !laid && edgeRoom > 0 && b.devFree() < edgeRoom {
			// The reclaim left the device full: the next allocation
			// fails as this one did, and a reclaim is six collections.
			// A waiting conversation is given up now for the room.
			C.ggml_gallocr_free(galloc)
			b.moreRoom()
			galloc = C.ggml_gallocr_new(b.buft)
			laid = allocGraph(galloc, g)
		}
	}
	for !laid {
		C.ggml_gallocr_free(galloc)
		if b.moreRoom() {
			// A waiting conversation was given up for the room (OnNoRoom).
			galloc = C.ggml_gallocr_new(b.buft)
			laid = allocGraph(galloc, g)
			continue
		}
		// Out of device memory. Computing the graph over unallocated
		// tensors was a SIGSEGV that took the server down; the server
		// recovers the panic and answers the next request.
		C.ggml_free(ctx)
		panic(fmt.Sprintf("ggml: no room on the device for a batch of %d results, %d of them held (%.1f MiB without reuse)", len(pending), len(live), float64(total)/(1<<20)))
	}
	tLaid := time.Now()
	if ctxCheck {
		checkFreedData(g)
	}
	b.lastBatch.bytes, b.lastBatch.results, b.lastBatch.held = C.ggml_gallocr_get_buffer_size(galloc, 0), len(pending), len(live)
	b.graphPeak = max(b.graphPeak, int64(b.lastBatch.bytes))
	b.notePeak(g, galloc, pending)
	if b.chunk.asked > 0 || b.metering {
		need := b.askNeed
		if need == 0 {
			need = int64(b.lastBatch.bytes) // a new allocator, nothing padded
		}
		// And the batches beside it: a slice of a chunk is laid out while
		// the slice before holds its results. A 32k prompt of Qwen4-35B-A3B
		// in chunks of 1,024 asked 1,019 MiB beside a slice's 810 MiB and
		// found no room (RTX 3090, 2026-12-23).
		need += b.liveBatches(galloc)
		// And the chunk's masks, which are leaves and not in the graph.
		need += b.masksMade
		b.laidOut = max(b.laidOut, need)
		if b.chunk.asked > 0 {
			b.chunk.peak = max(b.chunk.peak, need)
			b.chunk.cpeak = max(b.chunk.cpeak, need)
		}
	}
	b.noteGalloc(galloc, heldBatches)
	b.logResident()
	ageOwned()
	if memLog {
		logAlloc(fmt.Sprintf("batch of %d results, %d held, %.1f MiB without reuse", len(pending), len(live), float64(total)/(1<<20)), b.lastBatch.bytes, nil)
	}
	t2 := time.Now()
	var st C.enum_ggml_status
	if asyncFlush && !prof && !check && len(b.devs) < 2 {
		settle()
		tWait := time.Now()
		st = C.ggml_backend_graph_compute_async(b.be, g)
		launched(b.be)
		if flushLog {
			ms := func(a, z time.Time) float64 { return float64(z.Sub(a).Microseconds()) / 1000 }
			now := time.Now()
			fmt.Fprintf(os.Stderr, "ggml flush: %d nodes, recorded %.1f ms after the last, build %.1f, room %.1f (its layout %.1f, its wait %.1f), layout %.1f (allocGraph %.1f), wait %.1f, launch %.1f ms\n",
				int(C.ggml_graph_n_nodes(g)), ms(lastFlush, t0), ms(t0, t1), ms(t1, tAsk), float64(askPlan.Microseconds())/1000, float64(askWait.Microseconds())/1000, ms(tAsk, t2), ms(tAsk, tLaid), ms(t2, tWait), ms(tWait, now))
			lastFlush, askPlan, askWait = now, 0, 0
			if C.ggml_graph_n_nodes(g) > 1000 {
				fmt.Fprintf(os.Stderr, "ggml flush: batch %.1f MiB, %.1f MiB free; %s\n", float64(b.lastBatch.bytes)/(1<<20), float64(b.quickFree())/(1<<20), largestNodes(g, 8))
			}
		}
	} else {
		st = C.ggml_backend_graph_compute(b.be, g)
	}
	if prof && len(pending) == 1 {
		C.ggml_backend_synchronize(b.be)
		e := profAcc[pending[0].site]
		e.n, e.dur, e.bytes = e.n+1, e.dur+time.Since(t2), e.bytes+int64(pending[0].bytes)
		profAcc[pending[0].site] = e
	}
	runtime.KeepAlive(extraDeps)
	b.stats.addGraph(int(C.ggml_graph_n_nodes(g)), len(pending), len(live), int64(b.lastBatch.bytes), int64(total), time.Since(t2))
	if check {
		for _, p := range live {
			if p.dt != engine.F32 {
				continue
			}
			n := numel(p.shape)
			vals := make([]float32, n)
			if n > 0 {
				settle()
				C.ggml_backend_tensor_get(p.t, unsafe.Pointer(&vals[0]), 0, C.size_t(n*4))
			}
			bad := 0
			for _, v := range vals {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					bad++
				}
			}
			if bad > 0 {
				fmt.Fprintf(os.Stderr, "ggml check: %d of %d values NaN/Inf in a result of %s %v\n", bad, n, p.where, p.shape)
				var at []int
				for i, v := range vals {
					if (math.IsNaN(float64(v)) || math.IsInf(float64(v), 0)) && len(at) < 12 {
						at = append(at, i)
					}
				}
				fmt.Fprintf(os.Stderr, "ggml check:   first bad indices %v (node type %d, op %d, contiguous %v)\n", at, int(p.t._type), int(p.t.op), bool(C.ggml_is_contiguous(p.t)))
				for _, d := range p.deps {
					if d != nil && d.dt == engine.F32 && d.t != nil && d.t.data != nil {
						dv := make([]float32, numel(d.shape))
						if len(dv) > 0 {
							settle()
							C.ggml_backend_tensor_get(d.t, unsafe.Pointer(&dv[0]), 0, C.size_t(len(dv)*4))
						}
						maxAbs, dbad := 0.0, 0
						for _, v := range dv {
							f := float64(v)
							if math.IsNaN(f) || math.IsInf(f, 0) {
								dbad++
							} else if math.Abs(f) > maxAbs {
								maxAbs = math.Abs(f)
							}
						}
						var atv []float32
						for _, i := range at {
							if i < len(dv) {
								atv = append(atv, dv[i])
							}
						}
						fmt.Fprintf(os.Stderr, "ggml check:   input %v: %d NaN/Inf, max |v| %.4g, values at the bad indices %v\n", d.shape, dbad, maxAbs, atv)
					}
				}
				if p.quant != nil {
					b.dumpQuantCall(p)
				}
				os.Exit(3)
			}
		}
	}
	if timing {
		t3 := time.Now()
		fmt.Fprintf(os.Stderr, "ggml flush: %d results, %d held, %d nodes, %s build, %s alloc, %s compute\n",
			len(pending), len(live), int(C.ggml_graph_n_nodes(g)), t1.Sub(t0).Round(10*time.Microsecond), t2.Sub(t1).Round(10*time.Microsecond), t3.Sub(t2).Round(10*time.Microsecond))
		if n := int(C.ggml_graph_n_nodes(g)); n > 500 && !histSeen[n] {
			histSeen[n] = true
			fmt.Fprintf(os.Stderr, "ggml flush: %d nodes by op: %s\n", n, opHist(g))
		}
	}
	grp := &batch{ctx: ctx, galloc: galloc, refs: len(live)}
	// Results nobody holds any more are freed by their finalizers, and
	// their batches with them; the collector runs on heap pressure, which
	// a few thousand small Go objects never give it, so it is asked every
	// few flushes: without this a step's every intermediate stayed on the
	// device until the engine's sweep (1.4 GB on the 30B MoE at a 6k-token
	// prompt, in allocations that fragmented the L4's heap).
	b.flushes++
	if gcEvery > 0 && b.flushes%gcEvery == 0 {
		if gcSync {
			runtime.GC()
		} else {
			go runtime.GC()
		}
	}
	for _, p := range pending {
		p.node.op = C.GGML_OP_NONE
		for i := range p.node.src {
			p.node.src[i] = nil
		}
		p.node.view_src = nil
		p.node.flags = 0
	}
	for _, t := range live {
		t.grp = grp
		if aliased[t] {
			// A view of memory this graph did not make (a cut of a cache:
			// the draft layer's keys cut back after its proposal) is given
			// none: its values stay in the tensor it views, which its
			// dependencies hold. Let go, that cache's buffer was freed by
			// its finalizer and the next append copied from freed memory
			// (cudaMemcpyAsync: invalid argument, #507).
			continue
		}
		t.deps, t.via = nil, nil
	}
	// A batch's buffer is the graph's peak, and it stays whole while one
	// result in it is held. Where the results held are under half of it
	// and what the rest wastes is more than a sixteenth of the device's
	// free memory, they move to buffers of their own and the batch goes: a prompt chunk of Inkling
	// 2 is three batches, each a few GB at its peak for under a tenth of
	// that held, and the three did not fit together (RTX 5000 Ada 32 GB,
	// 2026-11-27).
	if st == C.GGML_STATUS_SUCCESS && len(live) > 0 && b.lastBatch.bytes >= spreadAbove {
		var held C.size_t
		for _, t := range live {
			held += C.ggml_nbytes(t.t)
		}
		if waste := int64(b.lastBatch.bytes - min(held, b.lastBatch.bytes)); 2*held < b.lastBatch.bytes && 16*waste > b.devFree() {
			for _, t := range live {
				b.ownLocked(t)
			}
		}
	}
	if len(live) == 0 {
		// Nothing holds a result: the batch (its context, the allocator's
		// buffer) has no tensor to be released by and goes now.
		grp.refs = 1
		memMu.Lock()
		grp.release()
		memMu.Unlock()
	}
	if st != C.GGML_STATUS_SUCCESS {
		panic(fmt.Sprintf("ggml: compute failed (%d)", int(st)))
	}
}

// askRoom makes room for g's layout before it is tried, when the device is
// low (rule 19): the layout's size is measured by an allocator of its own
// (ggml_gallocr_reserve_n_size allocates nothing), and while the device has
// less free the kept buffers are freed, then what nobody holds is
// collected once, then waiting conversations are given up (KeepRoom). The
// layout was tried first and failed: at 40 streams of the 27B, 64 to 80
// failed cudaMalloc calls of 520-560 MiB in a run of every load, each
// followed by up to three rounds of six collections (finding 384).
// MEMDOORLLM_GGML_ASK_ROOM=0: tried first, as before.
func (b *Backend) askRoom(g *C.struct_ggml_cgraph) {
	if !askRoomOn || b.cpu || failAllocs > 0 {
		return
	}
	free := b.quickFree()
	if free >= askRoomBelow {
		return
	}
	tp := time.Now()
	m := C.ggml_gallocr_new(b.buft)
	var size C.size_t
	C.ggml_gallocr_reserve_n_size(m, g, nil, nil, &size)
	C.ggml_gallocr_free(m)
	askPlan = time.Since(tp)
	b.askNeed = int64(size)
	want := int64(size) + askRoomMargin
	if free >= want {
		return
	}
	if lateBytes() > 0 {
		// The graph computing ends, then what was freed while it computed
		// is: the host recorded this graph meanwhile (lateFree). A freed
		// batch whose buffer holds this layout lays it out (reuseBatch).
		tw := time.Now()
		if reuseBatch {
			var short int64
			most := int64(math.MaxInt64)
			if free < edgeRoom {
				// A buffer far larger than the layout is what the next
				// allocation lacks: read on in chunks of 256, a prompt kept
				// the 475 MiB of its chunks of 512 for layouts of 285, and
				// a result of 63 MiB found no room beside it (RTX 3090,
				// 2026-12-25).
				most = int64(size) * 5 / 4
			}
			b.reuseGalloc, short = takeLateGalloc(int64(size), most)
			if short > 0 && short < int64(size)/2 {
				// The batch before was this layout's but shorter: a prompt's
				// chunks grow with the context they read (~9 MB a chunk of
				// 1,024 tokens at 20k-32k of Qwen4-35B-A3B). The new batch
				// takes room for the next growths, twice as many each time
				// it is short again in this prompt (PrefillChunk), so a
				// prompt allocates a few times, not at every chunk.
				b.chunk.grow = max(1, 2*b.chunk.grow)
				b.padBatch = short * int64(b.chunk.grow)
			}
		} else {
			settle()
		}
		askWait = time.Since(tw)
		if b.reuseGalloc != nil {
			b.noteAsk("a freed batch's buffer taken again", free, want)
			return
		}
		if b.quickFree() >= want {
			b.noteAsk("late frees freed", free, want)
			return
		}
	}
	memMu.Lock()
	drainOwned(b.buft)
	memMu.Unlock()
	if b.quickFree() >= want {
		b.noteAsk("kept buffers freed", free, want)
		return
	}
	b.reclaimRound()
	if b.quickFree() >= want {
		b.noteAsk("a collection", free, want)
		return
	}
	b.noteAsk(fmt.Sprintf("%d conversations given up", b.KeepRoom(want)), free, want)
}

// noteAsk prints what askRoom did, with MEMDOORLLM_GGML_MEMLOG=1.
func (b *Backend) noteAsk(what string, free, want int64) {
	if memLog {
		fmt.Fprintf(os.Stderr, "ggml: room asked for a layout of %.1f MiB with %.1f free: %s, %.1f free now\n",
			float64(want-askRoomMargin)/(1<<20), float64(free)/(1<<20), what, float64(b.quickFree())/(1<<20))
	}
}

// flushLog is MEMDOORLLM_GGML_FLUSH_LOG=1: each asynchronous flush's times
// (the host's recording since the last, the build, askRoom, the layout,
// the wait for the graph before, the launch) on stderr.
var flushLog = envvar.Getenv("MEMDOORLLM_GGML_FLUSH_LOG") == "1"

// lastFlush is when the last logged flush returned (flushLog); askPlan
// and askWait what askRoom's layout and its wait for the device took.
var (
	lastFlush        time.Time
	askPlan, askWait time.Duration
)

// askRoomOn is MEMDOORLLM_GGML_ASK_ROOM (on unless 0).
var askRoomOn = envvar.Getenv("MEMDOORLLM_GGML_ASK_ROOM") != "0"

// askRoomBelow is the free device memory under which a layout's size is
// measured first; askRoomMargin what is asked past it, for the temporaries
// ggml-cuda takes while it computes and the survivors' copies.
const (
	askRoomBelow  = 2 << 30
	askRoomMargin = 64 << 20
)

// allocGraph lays out g's tensors in galloc's buffer; false when the
// device has no room.
func allocGraph(galloc C.ggml_gallocr_t, g *C.struct_ggml_cgraph) bool {
	if failAllocs > 0 {
		failAllocs--
		return false
	}
	return bool(C.ggml_gallocr_alloc_graph(galloc, g))
}

// reclaimRounds is how many rounds a reclaim takes at most: a freed result
// can free what it held.
const reclaimRounds = 3

// reclaimRound gives the device back what nothing holds: a collection, the
// finalizers it queued run, and the pool of freed survivors' buffers
// emptied. Called with b.mu held, never memMu (the finalizers take it).
func (b *Backend) reclaimRound() {
	settle() // and the late frees
	runtime.GC()
	done := make(chan struct{})
	mark := new([16]byte)
	runtime.SetFinalizer(mark, func(*[16]byte) { close(done) })
	mark = nil
	runtime.GC()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
	}
	memMu.Lock()
	drainOwned(b.buft)
	memMu.Unlock()
}

// edgeRoom is the free device memory under which a reclaim is followed by
// giving up a waiting conversation (MEMDOORLLM_EDGE_ROOM_MB, 0 for never).
// A reclaim that leaves less is repeated at the next allocation: a burst of
// 40 prompts of Inkling 2 Mini reclaimed 397 times, with 4 to 14 MiB free,
// and each conversation took 265 ms to join its row for 28 (RTX 5090).
var edgeRoom = func() int64 {
	if n, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_EDGE_ROOM_MB")); err == nil && n >= 0 {
		return int64(n) << 20
	}
	return 256 << 20
}()

// OnNoRoom sets what gives up tensors when an allocation finds no room
// (engine.RoomMaker).
func (b *Backend) OnNoRoom(f func() []engine.Tensor) { b.noRoom = f }

// OnRoomCount sets what lists the tensors OnNoRoom's function would give up
// (engine.RoomCounter).
func (b *Backend) OnRoomCount(f func() []engine.Tensor) { b.roomCount = f }

var _ engine.RoomCounter = (*Backend)(nil)

// givable is the device bytes OnNoRoom's function would give up: each
// tensor's own buffer, a batch's when every reference to it is given up,
// else the tensor's own bytes (a piece of a shared buffer).
func (b *Backend) givable() int64 {
	if b.roomCount == nil || b.cpu {
		return 0
	}
	ts := b.roomCount()
	memMu.Lock()
	defer memMu.Unlock()
	var n int64
	refs := map[*batch]int{}
	for _, t := range ts {
		x, ok := t.(*tensor)
		if !ok || x == nil || x.freed {
			continue
		}
		switch {
		case x.buf != nil:
			n += int64(C.ggml_backend_buffer_get_size(x.buf))
		case x.grp != nil:
			if refs[x.grp]++; refs[x.grp] == x.grp.refs {
				if x.grp.buf != nil {
					n += int64(C.ggml_backend_buffer_get_size(x.grp.buf))
				}
				if x.grp.galloc != nil {
					n += int64(C.ggml_gallocr_get_buffer_size(x.grp.galloc, 0))
				}
			}
		case x.t != nil:
			n += int64(C.ggml_nbytes(x.t))
		}
	}
	return n
}

// KeepRoom gives up what OnNoRoom's function gives until want bytes of the
// device are free (engine.RoomKeeper); how many it gave up.
func (b *Backend) KeepRoom(want int64) int {
	if b.cpu || want <= 0 {
		return 0
	}
	n := 0
	for b.devFree() < want && b.moreRoom() {
		n++
	}
	return n
}

var _ engine.RoomKeeper = (*Backend)(nil)

// moreRoom frees what OnNoRoom's function gives up, and the buffers kept
// for reuse with it; false when it gives nothing.
func (b *Backend) moreRoom() bool {
	if b.noRoom == nil {
		return false
	}
	ts := b.noRoom()
	if len(ts) == 0 {
		return false
	}
	for _, t := range ts {
		if x, ok := t.(*tensor); ok && x != nil {
			x.pin = false
			x.free()
		}
	}
	memMu.Lock()
	drainOwned(b.buft)
	memMu.Unlock()
	return true
}

// allocCtx allocates ctx's tensors on the device, again after the buffers
// kept for reuse are freed, after a collection of what nobody holds, then
// after each thing OnNoRoom's function gives up; nil when there is still no
// room. askRoom's order: a burst of 40 on one RTX 3090 failed a join's key
// and value pool with nothing waiting to give up, and the engine failed
// its 13 replies (#488).
func (b *Backend) allocCtx(ctx *C.struct_ggml_context) C.ggml_backend_buffer_t {
	try := func() C.ggml_backend_buffer_t {
		if failCtxAllocs > 0 {
			failCtxAllocs--
			return nil
		}
		return C.ggml_backend_alloc_ctx_tensors(ctx, b.be)
	}
	buf := try()
	if buf == nil && freeLate() {
		buf = try()
	}
	if buf == nil && b.drainKept() {
		buf = try()
	}
	if buf == nil && !b.cpu {
		b.reclaimRound()
		buf = try()
	}
	for buf == nil && b.moreRoom() {
		buf = try()
	}
	return buf
}

// failCtxAllocs is how many of allocCtx's allocations fail as on a full
// device: for tests.
var failCtxAllocs int

// drainKept frees the buffers kept for reuse on b's device (ownPool), the
// first room an allocation takes (rule 19), as askRoom does: they hold
// nothing. moreRoom freed them only after a waiting conversation was given
// up, and with none waiting the cache pool's kept 4 GiB stayed: at 40
// streams of Qwen4 the key and value pool found no room, a panic (finding
// 392). True when there were any.
func (b *Backend) drainKept() bool {
	memMu.Lock()
	defer memMu.Unlock()
	before := ownPool.bytes
	drainOwned(b.buft)
	return ownPool.bytes < before
}

// failAllocs is how many graph layouts fail as on a full device: for tests.
var failAllocs int

// FailAllocs makes the next n graph layouts fail as on a full device: for
// the engine's tests of what it does with no room.
func (b *Backend) FailAllocs(n int) { failAllocs = n }

// flush computes whatever is recorded (a readback, Eval, Sweep need it).
func (b *Backend) flush() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.flushLocked()
}

// flushHeld is flushLocked for a caller that unlocks b.mu itself after: a
// panic (no room on the device) releases the lock with it, so the server
// that recovers it can still use the backend.
func (b *Backend) flushHeld() {
	defer func() {
		if r := recover(); r != nil {
			b.mu.Unlock()
			panic(r)
		}
	}()
	b.flushLocked()
}

// dumpQuantCall writes a NaN-producing QuantMatmul's input and weight
// (x, words, scales, biases, shapes) under /tmp/memdoorllm-nan, for
// TestDumpedQuantMatmul to replay on each backend.
func (b *Backend) dumpQuantCall(p *tensor) {
	if len(p.deps) < 5 {
		return
	}
	x, w, sc, bi := p.deps[0], p.deps[2], p.deps[3], p.deps[4]
	if w.t == nil {
		fmt.Fprintln(os.Stderr, "ggml check: the weight's words were dropped; no dump")
		return
	}
	dir := "/tmp/memdoorllm-nan"
	_ = os.MkdirAll(dir, 0o755)
	write := func(name string, v any) {
		f, err := os.Create(dir + "/" + name)
		if err != nil {
			return
		}
		defer f.Close()
		_ = binary.Write(f, binary.LittleEndian, v)
	}
	write("x.f32", b.Floats(x))
	write("w.u32", b.Ints(w))
	write("scales.f32", b.Floats(sc))
	write("biases.f32", b.Floats(bi))
	meta := fmt.Sprintf(`{"x":%v,"w":%v,"scales":%v,"group_size":%d,"bits":%d}`, jsonInts(x.shape), jsonInts(w.shape), jsonInts(sc.shape), p.quant.groupSize, p.quant.bits)
	_ = os.WriteFile(dir+"/meta.json", []byte(meta), 0o644)
	fmt.Fprintf(os.Stderr, "ggml check: dumped the call to %s (%s)\n", dir, meta)
}

func jsonInts(v []int) string {
	parts := make([]string, len(v))
	for i, d := range v {
		parts[i] = fmt.Sprint(d)
	}
	return "[" + strings.Join(parts, ",") + "]"
}

// trace (MEMDOORLLM_GGML_TRACE=1) prints every op as it is recorded; timing
// (MEMDOORLLM_GGML_TIMING=1) prints what each flush cost.
var (
	trace  = envvar.Getenv("MEMDOORLLM_GGML_TRACE") == "1"
	timing = envvar.Getenv("MEMDOORLLM_GGML_TIMING") == "1"
	// histSeen is the graph sizes whose op counts timing already printed.
	histSeen = map[int]bool{}
	// check (MEMDOORLLM_GGML_CHECK=1) reads every result back after each flush
	// and stops at the first NaN or Inf, naming the op that made it.
	check = envvar.Getenv("MEMDOORLLM_GGML_CHECK") == "1"
)

// modelSite is the first caller outside this package, file:line: the
// model's line that asked for the op being traced. A step's nodes are
// counted by it before a kernel is written (playbook 6.14).
func modelSite() string {
	pc := make([]uintptr, 16)
	frames := runtime.CallersFrames(pc[:runtime.Callers(3, pc)])
	for {
		f, more := frames.Next()
		if !strings.Contains(f.Function, "/ggml.") {
			return fmt.Sprintf("%s:%d", f.File[strings.LastIndex(f.File, "/")+1:], f.Line)
		}
		if !more {
			return "?"
		}
	}
}

// devFree is the free memory of the backend's device in bytes, 0 when it
// names none.
func (b *Backend) devFree() int64 {
	late := lateBytes()
	if free, ok := b.cudaFree(); ok {
		return free + late
	}
	return int64(C.memdoorllm_dev_free(b.be)) + late
}

// leastFree is the free bytes of the device with the fewest.
func (b *Backend) leastFree() int64 {
	least := int64(-1)
	for i, d := range b.devs {
		f, ok := int64(0), false
		if fastFree() {
			f, ok = b.cudaFreeOn(i)
		}
		if !ok {
			f = int64(C.memdoorllm_dev_free(d.be))
		}
		if least < 0 || f < least {
			least = f
		}
	}
	return least
}

// DeviceTotal is the device's memory in bytes, -1 on the CPU; the devices'
// sum over several (MEMDOORLLM_GGML_DEVICES), as the model's layers and
// their caches are spread over them.
func (b *Backend) DeviceTotal() int64 {
	if b.cpu {
		return -1
	}
	if len(b.devs) > 1 {
		var n int64
		for _, d := range b.devs {
			n += int64(C.memdoorllm_dev_total(d.be))
		}
		return n
	}
	return int64(C.memdoorllm_dev_total(b.be))
}

// f32 is x as an F32 node in ctx (a cast when it is not).
// contig is x, copied only when it is not contiguous: a cont node copies
// even a contiguous tensor, and the batched recurrent state the scan reads
// is about 100 MB a layer at 32 conversations of the 27B.
func contig(ctx *C.struct_ggml_context, x *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	if C.ggml_is_contiguous(x) {
		return x
	}
	return C.ggml_cont(ctx, x)
}

func f32(ctx *C.struct_ggml_context, x *tensor) *C.struct_ggml_tensor {
	if x.dt == engine.F32 {
		return x.t
	}
	if x.f32w != nil {
		return x.f32w.t
	}
	return C.ggml_cast(ctx, x.t, C.GGML_TYPE_F32)
}

// keep marks t, and what it is a view of, as outliving its graph.
func keep(t *C.struct_ggml_tensor) { C.memdoorllm_keep(t) }

// viewOfResult reports whether n is a view, not contiguous, of a node a
// graph computes: a slice of a result along an inner axis. A view of a
// leaf (a pool, a weight) reads memory that stays.
func viewOfResult(n *C.struct_ggml_tensor) bool {
	if n == nil || n.view_src == nil || bool(C.ggml_is_contiguous(n)) {
		return false
	}
	src := n.view_src
	for src.view_src != nil {
		src = src.view_src
	}
	return src.op != C.GGML_OP_NONE
}

// viewOfLeaf reports whether n is a view of memory that is not this
// graph's: its root a leaf (a cache, a weight, a result already computed).
func viewOfLeaf(n *C.struct_ggml_tensor) bool {
	if n == nil || n.view_src == nil {
		return false
	}
	src := n.view_src
	for src.view_src != nil {
		src = src.view_src
	}
	return src.op == C.GGML_OP_NONE
}

// opHist is the graph's node count per op, most frequent first.
// largestNodes names the n largest nodes of g, op, shape and MiB: what a
// batch that did not fit asked for.
func largestNodes(g *C.struct_ggml_cgraph, n int) string {
	type node struct {
		op    string
		shape [4]int64
		bytes int64
	}
	var all []node
	var sum int64
	for i := 0; i < int(C.ggml_graph_n_nodes(g)); i++ {
		t := C.ggml_graph_node(g, C.int(i))
		if t.view_src != nil {
			continue
		}
		nb := int64(C.ggml_nbytes(t))
		sum += nb
		all = append(all, node{C.GoString(C.ggml_op_desc(t)), [4]int64{int64(t.ne[0]), int64(t.ne[1]), int64(t.ne[2]), int64(t.ne[3])}, nb})
	}
	slices.SortFunc(all, func(a, c node) int { return int(c.bytes - a.bytes) })
	var out []string
	for _, x := range all[:min(n, len(all))] {
		out = append(out, fmt.Sprintf("%s %v %.0f MiB", x.op, x.shape, float64(x.bytes)/(1<<20)))
	}
	return fmt.Sprintf("%s (%.0f MiB in all nodes, before reuse)", strings.Join(out, ", "), float64(sum)/(1<<20))
}

func opHist(g *C.struct_ggml_cgraph) string {
	var buf [4096]C.char
	C.memdoorllm_op_hist(g, &buf[0], 4096)
	ops := C.GoString(&buf[0])
	C.memdoorllm_copy_hist(g, &buf[0], 4096)
	return ops + "\n  copies: " + C.GoString(&buf[0])
}

// Eval computes everything recorded so far; the engine calls it once per
// decode step with the step's survivors.
func (b *Backend) Eval(ts ...engine.Tensor) { b.flush() }

// AsyncEval is Eval here (ggml's compute is synchronous on the CPU; a GPU
// backend queues it).
func (b *Backend) AsyncEval(ts ...engine.Tensor) { b.flush() }

// ---- the engine's lifetime protocol (engine.Sweeper) ----

// ResetBatchPeak starts BatchPeak again (engine.BatchPeaker). It runs
// nothing recorded: what is pending counts in the next phase, and a
// forward left half recorded by one out of room is not run again here.
func (b *Backend) ResetBatchPeak() {
	b.mu.Lock()
	b.batchPeak, b.batchParts = 0, PeakParts{}
	b.forwardSizes.recent.Reset()
	b.mu.Unlock()
}

// BatchPeak is the largest batch of results laid out since ResetBatchPeak,
// in bytes (engine.BatchPeaker).
func (b *Backend) BatchPeak() int64 {
	b.flush()
	b.mu.Lock()
	defer b.mu.Unlock()
	return int64(b.batchPeak)
}

// PinAll pins everything made so far: the weights, after the load.
func (b *Backend) PinAll() {
	b.flush()
	b.mu.Lock()
	defer b.mu.Unlock()
	for wp := range b.tracked {
		if t := wp.Value(); t != nil {
			t.pin, t.loaded = true, true
		} else {
			delete(b.tracked, wp)
		}
	}
}

// Pin marks survivors (the KV caches, the logits) and moves each out of
// its batch into a buffer of its own: a batch holds every intermediate of
// its graph, and a survivor that stayed in it would keep hundreds of
// megabytes alive for a step or longer (the 30B MoE ran the L4 out of
// memory loading its last experts while the caches held the prefill's
// batches). The copy is device to device and the caches are small.
func (b *Backend) Pin(ts ...engine.Tensor) {
	for _, t := range ts {
		if t == nil {
			continue
		}
		x := as(t)
		x.pin = true
		x.loaded = x.loaded || x.ofLoaded
		if timing && len(b.devs) > 1 && x.where == "" {
			x.where = pinSite()
		}
		if x.grp == nil && (x.t == nil || x.t.data != nil) {
			continue // a leaf or a result with its own buffer: own does nothing
		}
		b.own(x)
	}
}

// own gives a batched result its own buffer. Anything recorded against the
// old node is computed first, so no pending graph refers to it after.
func (b *Backend) own(x *tensor) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if x.grp == nil && x.t != nil && x.t.data == nil {
		if engine.MoveRows && b.rec0 == nil && b.ownPending(x) {
			return
		}
		b.flushLocked() // pending: computed now, into a batch
	} else if x.grp != nil && x.grp.base == nil && b.rec0 == nil && (len(b.pending) > 0 || len(b.extra) > 0) {
		// A result computed before what is pending: the pending nodes may
		// read it where it lies, in its batch, which its move lets go. On
		// two devices a layer's rows are computed when the model passes to
		// the next device and read by the layers there; the logits pinned
		// first and copied at the flush (ownPending) left those readers
		// pending while the rows moved, and the flush read a freed batch
		// (DeepSeek V4.1's rows on the store of cells, two CPU devices).
		b.flushLocked()
	}
	b.ownLocked(x)
}

// ownPending gives a result not computed yet its own buffer now and records
// the copy into it, to run first in the next flush (MEMDOORLLM_MOVE_ROWS=1).
// The result leaves the batch's results: its node is a temporary of the
// flush, read once by the copy, so the batch does not hold it. Rows taken
// back from a batch's stacks (qwen.Release) were otherwise held three
// times at once: in the stacks, in one batch of every row, and in the
// buffers own copied them to (14 rows of the 27B: 3.1 GB each, a 32 GB
// RTX 5090 out of memory at 16 streams, memdoorllm#95). False, with nothing
// changed, when the result is not pending here or there is no room.
// Called with b.mu held.
func (b *Backend) ownPending(x *tensor) bool {
	i := len(b.pending) - 1
	for i >= 0 && b.pending[i].node != x.t {
		i--
	}
	if i < 0 {
		return false
	}
	ctx := newCtx(ctxMem)
	n := ne(x.shape)
	t := C.memdoorllm_new(ctx, x.t._type, n[0], n[1], n[2], n[3])
	size := C.ggml_backend_buft_get_alloc_size(b.buft, t)
	memMu.Lock()
	buf, addr, sl, at := b.takeSurvivor(size)
	memMu.Unlock()
	logAlloc("survivor, copied at the flush", size, x.shape)
	if buf == nil {
		C.ggml_free(ctx)
		return false
	}
	if C.ggml_backend_tensor_alloc(buf, t, addr) != C.GGML_STATUS_SUCCESS {
		memMu.Lock()
		giveSurvivor(buf, sl, at)
		memMu.Unlock()
		C.ggml_free(ctx)
		return false
	}
	b.extra = append(b.extra, sited(C.ggml_cpy(b.rec, x.t, t)))
	b.extraDeps = append(b.extraDeps, &tensor{deps: x.deps, via: x.via}) // what the node reads, until the flush
	b.pending[i].wp, b.pending[i].strong = weak.Pointer[tensor]{}, nil
	x.t, x.ctx, x.deps, x.via = t, ctx, nil, nil
	x.setSurvivor(buf, sl, at)
	return true
}

// FlushOwned computes the copies ownPending recorded: a caller that pinned
// rows taken back from a batch calls it once after the last, so every copy
// runs in one flush and nothing reads a row before it is written.
func (b *Backend) FlushOwned() { b.flush() }

// ownLocked is own for a computed result. Called with b.mu held.
func (b *Backend) ownLocked(x *tensor) {
	if x.grp == nil || x.t == nil || x.grp.base != nil {
		return // a leaf, or a cache view: both already own their memory
	}
	if d := b.devOf(x); len(b.devs) > 1 && d >= 0 && d != b.cur {
		b.onDeviceOf(x, func() { b.ownLocked(x) })
		return
	}
	ctx := newCtx(ctxMem)
	n := ne(x.shape)
	t := C.memdoorllm_new(ctx, x.t._type, n[0], n[1], n[2], n[3])
	if !bool(C.ggml_is_contiguous(x.t)) || !bool(C.ggml_are_same_shape(x.t, t)) {
		// A copy needs the same layout; the result stays in its batch.
		if timing {
			fmt.Fprintf(os.Stderr, "ggml: a result of %v (ne %d %d %d %d, contiguous %v, op %s) stays in its batch on device %d\n",
				x.shape, x.t.ne[0], x.t.ne[1], x.t.ne[2], x.t.ne[3], bool(C.ggml_is_contiguous(x.t)), C.GoString(C.ggml_op_desc(x.t)), b.devOf(x))
		}
		C.ggml_free(ctx)
		return
	}
	size := C.ggml_backend_buft_get_alloc_size(b.buft, t)
	memMu.Lock()
	buf, addr, sl, at := b.takeSurvivor(size)
	memMu.Unlock()
	logAlloc("survivor", size, x.shape)
	if buf == nil {
		C.ggml_free(ctx)
		return // no room for the copy: it stays in its batch
	}
	if C.ggml_backend_tensor_alloc(buf, t, addr) != C.GGML_STATUS_SUCCESS {
		memMu.Lock()
		giveSurvivor(buf, sl, at)
		memMu.Unlock()
		C.ggml_free(ctx)
		return
	}
	// ggml copies only between equal strides, an axis of one's too, which
	// ggml_is_contiguous passes over: the cut of a single row keeps the stride
	// of the rows it was cut from. That stride addresses nothing, so the copy
	// is given t's.
	src := *x.t
	src.nb = t.nb
	if asyncFlush {
		C.ggml_backend_tensor_copy_async(b.be, b.be, &src, t) // after the flush, on its stream
		launched(b.be)
	} else {
		settle()
		C.ggml_backend_tensor_copy(&src, t)
	}
	runtime.KeepAlive(x)
	memMu.Lock()
	x.grp.release()
	memMu.Unlock()
	x.grp, x.t, x.ctx = nil, t, ctx
	// Its memory is its own now: what a view of another tensor's held for
	// it (the flush kept it, aliased) goes, as a copy's source may once the
	// copy is queued (a free waits for the device, or is late).
	x.deps, x.via = nil, nil
	x.setSurvivor(buf, sl, at)
}

// setSurvivor records the memory takeSurvivor gave x: its own buffer, or a
// piece of a slab.
func (x *tensor) setSurvivor(buf C.ggml_backend_buffer_t, s *slab, i int) {
	if s != nil {
		x.buf, x.pooled, x.piece, x.pieceAt = nil, false, s, i
		return
	}
	x.buf, x.pooled = buf, true
}

func (b *Backend) Unpin(ts ...engine.Tensor) {
	for _, t := range ts {
		if t != nil {
			as(t).pin = false
			b.loose.Store(true)
		}
	}
}

// Sweep frees every tracked tensor that is not pinned: a step's temporaries.
func (b *Backend) Sweep() {
	b.mu.Lock()
	b.sweeping = true
	func() {
		defer func() { b.sweeping = false; b.mu.Unlock() }()
		b.flushLocked()
		b.dropMasks()
	}()
	if prof {
		profPrint()
	}
	if !b.loose.Swap(false) {
		return // nothing made or unpinned since the last Sweep
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	// What a pinned result still reads where it lies is kept with it: a
	// cut of a cache is a view of the cache's memory until it has its own
	// (flushLocked, aliased), and the longer cache, which its session let
	// go at the cut, was freed here under it. The keys kept then read as
	// zeros or as what took their place: a request asked again answered
	// other tokens (DeepSeek V4.1 Flash, 2027-01-01).
	// Its inputs alone, and theirs: once computed a result reads nothing
	// else, and what its pending inputs read (via) is a whole forward's
	// temporaries.
	var held map[*tensor]bool
	var hold func(ds []*tensor)
	hold = func(ds []*tensor) {
		for _, d := range ds {
			if d != nil && !held[d] {
				if held == nil {
					held = map[*tensor]bool{}
				}
				held[d] = true
				hold(d.deps)
			}
		}
	}
	for wp := range b.tracked {
		if t := wp.Value(); t != nil && !t.freed && t.pin && len(t.deps) > 0 {
			hold(t.deps)
		}
	}
	for wp := range b.tracked {
		t := wp.Value()
		if t == nil || t.freed {
			delete(b.tracked, wp)
			continue
		}
		if !t.pin && !held[t] {
			t.free()
			delete(b.tracked, wp)
		} else if !t.pin {
			b.loose.Store(true) // freed by a later sweep, once nothing reads it
		}
	}
}

func (b *Backend) Floats(t engine.Tensor) []float32 {
	b.flush()
	x := as(t)
	n := numel(x.shape)
	out := make([]float32, n)
	if n == 0 {
		return out
	}
	switch x.dt {
	case engine.F32:
		settle()
		C.ggml_backend_tensor_get(x.t, unsafe.Pointer(&out[0]), 0, C.size_t(n*4))
	case engine.I32, engine.U32:
		for i, v := range b.Ints(t) {
			out[i] = float32(v)
		}
	default:
		c := b.op(engine.F32, x.shape, []*tensor{x}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor { return f32(ctx, x) })
		b.flush()
		settle()
		C.ggml_backend_tensor_get(c.t, unsafe.Pointer(&out[0]), 0, C.size_t(n*4))
		runtime.KeepAlive(c)
	}
	// The Go tensor is dead once its C pointer is read; without this its
	// finalizer may free the buffer while the copy-out still reads it.
	runtime.KeepAlive(x)
	return out
}

func (b *Backend) Ints(t engine.Tensor) []int32 {
	x := as(t)
	if x.host != nil && x.t != nil && x.t.op == C.GGML_OP_NONE && len(x.host) == numel(x.shape) {
		// Ids the host made: read from the device, they waited for the
		// graph computing (settle), ~70 ms at each 1,024-token chunk of
		// Qwen4-35B-A3B's prompt (its n-grams are hashed on the host).
		return append([]int32(nil), x.host...)
	}
	b.flush()
	n := numel(x.shape)
	out := make([]int32, n)
	if n == 0 {
		return out
	}
	if x.dt == engine.I32 || x.dt == engine.U32 {
		settle()
		C.ggml_backend_tensor_get(x.t, unsafe.Pointer(&out[0]), 0, C.size_t(n*4))
		runtime.KeepAlive(x)
		return out
	}
	for i, v := range b.Floats(t) {
		out[i] = int32(v)
	}
	return out
}

// DTypeOf and Bytes let the loader read a tensor back raw (engine.RawReader).
func (b *Backend) DTypeOf(t engine.Tensor) engine.DType { return as(t).dt }
func (b *Backend) Bytes(t engine.Tensor) []byte {
	b.flush()
	x := as(t)
	switch {
	case x.kv8(): // a Q8_0 cache: the f16 it stands for
		x = as(b.op(x.dt, x.shape, []*tensor{x}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			return C.ggml_cast(ctx, f32(ctx, x), ggmlType(x.dt))
		}))
		b.flush()
	case !bool(C.ggml_is_contiguous(x.t)): // a cache view: its bytes in order
		x = as(b.op(x.dt, x.shape, []*tensor{x}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor { return C.ggml_cont(ctx, x.t) }))
		b.flush()
	}
	n := int(C.ggml_nbytes(x.t))
	out := make([]byte, n)
	if n > 0 {
		settle()
		C.ggml_backend_tensor_get(x.t, unsafe.Pointer(&out[0]), 0, C.size_t(n))
	}
	runtime.KeepAlive(x)
	return out
}

// Free releases tensors early (engine.Freer); the finalizer covers the rest.
func (b *Backend) Free(ts ...engine.Tensor) {
	if b.freeAfterRows(ts) {
		return
	}
	b.flush() // a recorded node may still read what is being freed
	for _, t := range ts {
		if t != nil {
			as(t).free()
		}
	}
}

// ---- elementwise ----

func broadcastShape(a, bb []int) []int {
	n := max(len(a), len(bb))
	out := make([]int, n)
	for i := 0; i < n; i++ {
		da, db := 1, 1
		if i < len(a) {
			da = a[len(a)-1-i]
		}
		if i < len(bb) {
			db = bb[len(bb)-1-i]
		}
		out[n-1-i] = max(da, db)
	}
	return out
}

// binary applies fn(a, b) with ggml's broadcasting (b repeats into a): the
// operand with the larger shape goes first.
func (b *Backend) binary(a, bb engine.Tensor, fn func(ctx *C.struct_ggml_context, x, y *C.struct_ggml_tensor) *C.struct_ggml_tensor, commutative bool) engine.Tensor {
	ta, tb := as(a), as(bb)
	shape := broadcastShape(ta.shape, tb.shape)
	return b.op(engine.F32, shape, []*tensor{ta, tb}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		x, y := f32(ctx, ta), f32(ctx, tb)
		if numel(ta.shape) < numel(shape) {
			if numel(tb.shape) == numel(shape) && commutative {
				x, y = y, x
			} else {
				// Neither side has the full shape: repeat the first up to it.
				n := ne(shape)
				x = C.ggml_repeat(ctx, x, C.memdoorllm_new(ctx, C.GGML_TYPE_F32, n[0], n[1], n[2], n[3]))
			}
		}
		return fn(ctx, x, y)
	})
}

func (b *Backend) Add(a, bb engine.Tensor) engine.Tensor {
	return b.binary(a, bb, func(ctx *C.struct_ggml_context, x, y *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_add(ctx, x, y)
	}, true)
}

func (b *Backend) Mul(a, bb engine.Tensor) engine.Tensor {
	return b.binary(a, bb, func(ctx *C.struct_ggml_context, x, y *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_mul(ctx, x, y)
	}, true)
}

func (b *Backend) unary(x engine.Tensor, fn func(ctx *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor) engine.Tensor {
	tx := as(x)
	return b.op(engine.F32, tx.shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor { return fn(ctx, f32(ctx, tx)) })
}

// unaryInPlace is unary for the ops whose kernels take a strided input and
// give the bits they give its copy (ggml-cuda's unary template, an element
// at a time; ggml-cpu's rows): a cut's view is read where it lies.
func (b *Backend) unaryInPlace(x engine.Tensor, fn func(ctx *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor) engine.Tensor {
	tx := as(x)
	return b.op(engine.F32, tx.shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor { return fn(ctx, b.f32InPlace(ctx, tx)) })
}

func (b *Backend) SiLU(x engine.Tensor) engine.Tensor {
	return b.unaryInPlace(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_silu(c, t)
	})
}

// ReLU is relu(x), in f32 (engine.Rectifier).
func (b *Backend) ReLU(x engine.Tensor) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_relu(c, t)
	})
}

var _ engine.Rectifier = (*Backend)(nil)

// ReluSquared is relu(x)², in f32 (engine.ReluSquarer).
func (b *Backend) ReluSquared(x engine.Tensor) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_sqr(c, C.ggml_relu(c, t))
	})
}

var _ engine.ReluSquarer = (*Backend)(nil)

// XIELU is ggml_xielu (engine.XIELUer), which takes the raw parameters.
func (b *Backend) XIELU(x engine.Tensor, alphaN, alphaP, beta, eps float32) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_xielu(c, t, C.float(alphaN), C.float(alphaP), C.float(beta), C.float(eps))
	})
}

var _ engine.XIELUer = (*Backend)(nil)

// SwiGLU is ggml_swiglu: silu of the first half of x's last axis times the
// second half (engine.GatedSwiGLU).
func (b *Backend) SwiGLU(x engine.Tensor) engine.Tensor {
	tx := as(x)
	shape := append([]int(nil), tx.shape...)
	shape[len(shape)-1] /= 2
	return b.op(engine.F32, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_swiglu(ctx, contig(ctx, f32(ctx, tx)))
	})
}
func (b *Backend) Gelu(x engine.Tensor) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_gelu(c, t)
	})
}
func (b *Backend) Tanh(x engine.Tensor) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_tanh(c, t)
	})
}
func (b *Backend) Exp(x engine.Tensor) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor { return C.ggml_exp(c, t) })
}
func (b *Backend) Sigmoid(x engine.Tensor) engine.Tensor {
	return b.unaryInPlace(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_sigmoid(c, t)
	})
}
func (b *Backend) Softplus(x engine.Tensor) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_softplus(c, t)
	})
}
func (b *Backend) Erf(x engine.Tensor) engine.Tensor {
	// No erf node in this ggml; a host pass (the models do not use it).
	v := b.Floats(x)
	for i := range v {
		v[i] = float32(math.Erf(float64(v[i])))
	}
	return b.FromFloats(v, as(x).shape...)
}
func (b *Backend) ScalarMul(x engine.Tensor, v float32) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_scale(c, t, C.float(v))
	})
}
func (b *Backend) ScalarAdd(x engine.Tensor, v float32) engine.Tensor {
	return b.unary(x, func(c *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_scale_bias(c, t, 1, C.float(v))
	})
}

func (b *Backend) Cast(x engine.Tensor, dt engine.DType) engine.Tensor {
	tx := as(x)
	if tx.dt == dt {
		return x
	}
	if w := b.castWeight(tx, dt); w != nil {
		return w
	}
	if dt == engine.I32 || dt == engine.U32 {
		v := b.Floats(x)
		out := make([]int32, len(v))
		for i := range v {
			out[i] = int32(math.Round(float64(v[i])))
		}
		return b.FromInt32(out, tx.shape...)
	}
	return b.op(dt, tx.shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_cast(ctx, b.f32InPlace(ctx, tx), ggmlType(dt))
	})
}

// ---- shape ----

func (b *Backend) Reshape(x engine.Tensor, shape ...int) engine.Tensor {
	tx := as(x)
	n := numel(tx.shape)
	for i, d := range shape {
		if d == -1 {
			known := 1
			for j, e := range shape {
				if j != i {
					known *= e
				}
			}
			shape[i] = n / known
		}
	}
	if r := b.reshapedWeight(tx, shape); r != nil {
		return r
	}
	if tx.kv8() {
		return b.kv8Op(tx, shape, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			m := ne(shape)
			if t := tx.t; t.op != C.GGML_OP_NONE && bool(C.ggml_is_contiguous(t)) {
				return C.ggml_reshape_4d(ctx, t, m[0], m[1], m[2], m[3])
			}
			return C.ggml_reshape_4d(ctx, contQ8(ctx, tx.t), m[0], m[1], m[2], m[3])
		})
	}
	var view *C.struct_ggml_tensor
	var gen uint64
	out := b.op(tx.dt, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		if v := b.inPlace(tx); v != tx.t {
			// A cut's view read in a shape its strides allow: a view too.
			view, gen = reshapedView(ctx, v, shape), b.recGen
		}
		return reshaped(ctx, tx.t, shape)
	})
	out.view, out.viewGen = view, gen
	return out
}

// lazySlices (MEMDOORLLM_GGML_LAZY_SLICES=1, a default for Qwen4's
// architecture on CUDA): a cut of a result's last axis keeps its strided
// view beside its copy, and the readers whose kernels take strides with the
// same bits (SiLU, Sigmoid, a cast, a cut of it, a reshape its strides
// allow) read the view. A copy nobody else reads is not computed: 130 of a
// Qwen4-35B-A3B prompt graph's copies (finding 425).
var lazySlices = envvar.Getenv("MEMDOORLLM_GGML_LAZY_SLICES") == "1"

// inPlace is x as a reader that takes strides reads it: the view x was cut
// as where this recording made it, else x. The caller holds b.mu (an op's
// node function does).
func (b *Backend) inPlace(x *tensor) *C.struct_ggml_tensor {
	if x.view != nil && x.viewGen == b.recGen {
		return x.view
	}
	return x.t
}

// f32InPlace is f32 of inPlace(x): the cast of a view reads its strides.
func (b *Backend) f32InPlace(ctx *C.struct_ggml_context, x *tensor) *C.struct_ggml_tensor {
	v := b.inPlace(x)
	if v == x.t {
		return f32(ctx, x)
	}
	if x.dt == engine.F32 {
		return v
	}
	return C.ggml_cast(ctx, v, C.GGML_TYPE_F32)
}

// lazyView is v when it is a view a stride-taking reader can read: not
// contiguous (else there is no copy to spare) and its rows whole with the
// axes above them packed (ggml_is_contiguous_1: what ggml-cuda's fused
// unary and ggml-cpu's unary ask).
func lazyView(v *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	if !lazySlices || v == nil || bool(C.ggml_is_contiguous(v)) || !bool(C.ggml_is_contiguous_1(v)) {
		return nil
	}
	return v
}

// reshapedView is the strided view v read in shape, where its strides allow
// it (viewStrides) and the result is still a lazyView; nil else.
func reshapedView(ctx *C.struct_ggml_context, v *C.struct_ggml_tensor, shape []int) *C.struct_ggml_tensor {
	m := ne(shape)
	var oldNe, oldNb [4]int64
	for i := 0; i < 4; i++ {
		oldNe[i], oldNb[i] = int64(v.ne[i]), int64(v.nb[i])
	}
	nb, ok := viewStrides(oldNe, oldNb, [4]int64{int64(m[0]), int64(m[1]), int64(m[2]), int64(m[3])}, int64(C.ggml_type_size(v._type)))
	if !ok {
		return nil
	}
	return lazyView(C.ggml_view_4d(ctx, v, m[0], m[1], m[2], m[3], C.size_t(nb[1]), C.size_t(nb[2]), C.size_t(nb[3]), 0))
}

// reshaped is t read in shape. Of what this graph computes it is a view: the
// same values in the same order, and a copy of every one was a fifth of a
// decode step's nodes. Of anything else it is a copy, as a slice is: a
// result holds what it reads only until it is computed, so a view of an
// earlier flush's result would read that result's memory after it was given
// back (Qwen3 on a prompt of 1,500 tokens, 2026-11-26: a CUDA illegal memory
// access, and other text on the CPU).
func reshaped(ctx *C.struct_ggml_context, t *C.struct_ggml_tensor, shape []int) *C.struct_ggml_tensor {
	m := ne(shape)
	if sliceViews() && t.op != C.GGML_OP_NONE && !bool(C.ggml_is_contiguous(t)) {
		// A strided view (SliceView's cut) read in another shape its
		// strides allow: a view too.
		var oldNe, oldNb [4]int64
		for i := 0; i < 4; i++ {
			oldNe[i], oldNb[i] = int64(t.ne[i]), int64(t.nb[i])
		}
		if nb, ok := viewStrides(oldNe, oldNb, [4]int64{int64(m[0]), int64(m[1]), int64(m[2]), int64(m[3])}, int64(C.ggml_type_size(t._type))); ok {
			return C.ggml_view_4d(ctx, t, m[0], m[1], m[2], m[3], C.size_t(nb[1]), C.size_t(nb[2]), C.size_t(nb[3]), 0)
		}
	}
	v := C.ggml_reshape_4d(ctx, contig(ctx, t), m[0], m[1], m[2], m[3])
	if t.op != C.GGML_OP_NONE {
		return v
	}
	return C.ggml_cont(ctx, v)
}

// sliceViews is MEMDOORLLM_GGML_SLICE_VIEWS=1 (a default for Inkling 2 on
// CUDA, finding 208): SliceView gives a strided
// view of a result's last axis, and a reshape that splits a strided view's
// rows is a view.
// graphZeros is MEMDOORLLM_GGML_GRAPH_ZEROS=1 (a default for Inkling 2 on
// CUDA, finding 210): ZerosNode makes zeros as a
// fill node of the graph that reads them, not a leaf with a buffer of its own
// and an upload the host waits for.
func graphZeros() bool { return envvar.Getenv("MEMDOORLLM_GGML_GRAPH_ZEROS") == "1" }

// ZerosNode is f32 zeros of shape made by the graph (engine.NodeZeroer); nil
// when graphZeros is off.
func (b *Backend) ZerosNode(shape ...int) engine.Tensor {
	if !graphZeros() || len(shape) > 4 {
		return nil
	}
	n := ne(shape)
	return b.op(engine.F32, shape, nil, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_fill(ctx, C.ggml_new_tensor_4d(ctx, C.GGML_TYPE_F32, n[0], n[1], n[2], n[3]), 0)
	})
}

var _ engine.NodeZeroer = (*Backend)(nil)

func sliceViews() bool { return envvar.Getenv("MEMDOORLLM_GGML_SLICE_VIEWS") == "1" }

// viewStrides are the strides of a tensor ne, nb read in shape m without a
// copy, as numpy reshapes without one: the axes of more than one element
// are grouped where the old and the new products meet, each old group must
// lie together (an axis's stride the one below it times its extent), and
// its new axes take the group's innermost stride and grow from it. The
// element's own axis must be dense. ok false where a copy is needed.
func viewStrides(ne, nb, m [4]int64, elem int64) (out [4]int64, ok bool) {
	if nb[0] != elem {
		return out, false
	}
	type dim struct{ n, s int64 }
	var old []dim
	for i := 0; i < 4; i++ {
		if ne[i] != 1 {
			old = append(old, dim{ne[i], nb[i]})
		}
	}
	var newIdx []int
	for i := 0; i < 4; i++ {
		if m[i] != 1 {
			newIdx = append(newIdx, i)
		}
	}
	oi, ni := 0, 0
	for oi < len(old) && ni < len(newIdx) {
		o0, n0 := oi, ni
		op, np := old[oi].n, m[newIdx[ni]]
		for op != np {
			if op < np {
				oi++
				if oi >= len(old) {
					return out, false
				}
				op *= old[oi].n
			} else {
				ni++
				if ni >= len(newIdx) {
					return out, false
				}
				np *= m[newIdx[ni]]
			}
		}
		for k := o0; k < oi; k++ {
			if old[k+1].s != old[k].s*old[k].n {
				return out, false
			}
		}
		s := old[o0].s
		for k := n0; k <= ni; k++ {
			out[newIdx[k]] = s
			s *= m[newIdx[k]]
		}
		oi++
		ni++
	}
	if oi != len(old) || ni != len(newIdx) {
		return out, false
	}
	// An axis of one element takes the stride its place would have.
	s := elem
	for i := 0; i < 4; i++ {
		if m[i] == 1 {
			out[i] = s
		} else {
			s = out[i] * m[i]
		}
	}
	out[0] = elem
	return out, true
}

// SliceView is Slice of a result this graph computes as a strided view
// (engine.ViewSlicer), with sliceViews; nil else.
func (b *Backend) SliceView(x engine.Tensor, axis, start, end int) engine.Tensor {
	tx := as(x)
	nd := len(tx.shape)
	if axis < 0 {
		axis += nd
	}
	if !sliceViews() || tx.kv8() || nd > 4 {
		return nil
	}
	shape := append([]int(nil), tx.shape...)
	shape[axis] = end - start
	return b.op(tx.dt, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		t := tx.t
		m := ne(shape)
		g := nd - 1 - axis
		v := C.ggml_view_4d(ctx, t, m[0], m[1], m[2], m[3], t.nb[1], t.nb[2], t.nb[3], C.size_t(start)*t.nb[g])
		if t.op == C.GGML_OP_NONE || C.ggml_is_transposed(t) {
			return C.ggml_cont(ctx, v)
		}
		return v
	})
}

var _ engine.ViewSlicer = (*Backend)(nil)

func (b *Backend) ExpandDims(x engine.Tensor, axis int) engine.Tensor {
	tx := as(x)
	if axis < 0 {
		axis += len(tx.shape) + 1
	}
	shape := append(append(append([]int(nil), tx.shape[:axis]...), 1), tx.shape[axis:]...)
	return b.Reshape(x, shape...)
}

// Transpose permutes axes by the given order (numpy's): out dim j is in dim
// axes[j]. ggml's permute says where each source dim goes, on reversed axes.
func (b *Backend) Transpose(x engine.Tensor, axes ...int) engine.Tensor {
	tx := as(x)
	nd := len(tx.shape)
	shape := make([]int, nd)
	for j, a := range axes {
		shape[j] = tx.shape[a]
	}
	if nd > 4 {
		// ggml has four dimensions: the axes of one element are left out,
		// the others permuted, and the result given its full shape.
		var dims, at []int
		for i, d := range tx.shape {
			if d != 1 {
				at = append(at, i)
				dims = append(dims, d)
			}
		}
		if len(dims) > 4 {
			panic(fmt.Sprintf("ggml: Transpose of %v: more than four axes of several elements", tx.shape))
		}
		var order []int
		for _, a := range axes {
			if i := slices.Index(at, a); i >= 0 {
				order = append(order, i)
			}
		}
		return b.Reshape(b.Transpose(b.Reshape(x, dims...), order...), shape...)
	}
	if nd == 2 && axes[0] == 1 && axes[1] == 0 && weightsOnce && isWeight(tx) {
		// A weight stays: its transpose is a view of it, no copy, and
		// MatMul reads the weight itself (transposeOf).
		out := b.op(tx.dt, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			return C.ggml_transpose(ctx, tx.t)
		})
		out.transposeOf = tx
		return out
	}
	// ggml axis of memdoorllm axis i is nd-1-i. Source ggml axis s = nd-1-axes[j]
	// goes to destination ggml axis nd-1-j.
	dst := [4]C.int{0, 1, 2, 3}
	for j, a := range axes {
		dst[nd-1-a] = C.int(nd - 1 - j)
	}
	// Axes of one element may move without the values moving: a token's
	// [1, heads, dim] and [heads, 1, dim] are the same memory. Then it is a
	// reshape, a view; else the permuted copy.
	if sameOrder(tx.shape, axes) {
		return b.Reshape(x, shape...)
	}
	if tx.kv8() {
		// A Q8_0 cache's blocks lie along its last axis: dequantized first.
		return b.op(engine.F32, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			return C.ggml_cont(ctx, C.ggml_permute(ctx, f32(ctx, tx), dst[0], dst[1], dst[2], dst[3]))
		})
	}
	return b.op(tx.dt, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_cont(ctx, C.ggml_permute(ctx, tx.t, dst[0], dst[1], dst[2], dst[3]))
	})
}

// TransposeCast is Cast(Transpose(x, axes), dt) as one copy
// (engine.TransposeCaster), with MEMDOORLLM_GGML_CAST_VIEWS=1: ggml's copy
// reads the permuted view and converts as it writes. A prompt's keys and
// values were copied in f32 into the heads' order, then copied again to
// f16 for the cache (finding 292). Nil where it does not apply.
func (b *Backend) TransposeCast(x engine.Tensor, dt engine.DType, axes ...int) engine.Tensor {
	tx := as(x)
	nd := len(tx.shape)
	if !castViews() || nd > 4 || nd != len(axes) || tx.kv8() || tx.dt == dt ||
		(dt != engine.F16 && dt != engine.F32) || sameOrder(tx.shape, axes) {
		return nil
	}
	shape := make([]int, nd)
	for j, a := range axes {
		shape[j] = tx.shape[a]
	}
	dst := [4]C.int{0, 1, 2, 3}
	for j, a := range axes {
		dst[nd-1-a] = C.int(nd - 1 - j)
	}
	return b.op(dt, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_cast(ctx, C.ggml_permute(ctx, f32(ctx, tx), dst[0], dst[1], dst[2], dst[3]), ggmlType(dt))
	})
}

var _ engine.TransposeCaster = (*Backend)(nil)

// sameOrder reports whether transposing shape by axes leaves the axes of
// more than one element in their order: the values then stay where they are.
func sameOrder(shape []int, axes []int) bool {
	last := -1
	for _, a := range axes {
		if shape[a] == 1 {
			continue
		}
		if a < last {
			return false
		}
		last = a
	}
	return true
}

func (b *Backend) Concat(a, bb engine.Tensor, axis int) engine.Tensor {
	ta, tb := as(a), as(bb)
	nd := len(ta.shape)
	if axis < 0 {
		axis += nd
	}
	shape := append([]int(nil), ta.shape...)
	shape[axis] += tb.shape[axis]
	if ta.dt == engine.F16 && tb.dt == engine.F16 && axis == nd-2 {
		return b.appendCache(ta, tb, axis, false)
	}
	return b.op(engine.F32, shape, []*tensor{ta, tb}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_concat(ctx, f32(ctx, ta), f32(ctx, tb), C.int(nd-1-axis))
	})
}

// appendCache is Concat for the f16 KV cache along its token axis (kept
// Q8_0 under MEMDOORLLM_KV=q8_0 where it can be, cacheType), in
// place: the cache lives in a buffer with spare room (cacheGrow tokens
// beyond what is used), the new keys or values are copied into that room
// by a node the next flush runs first, and the result is a view of the
// longer prefix sharing the buffer. No pass over the whole cache a step,
// no old and new copies alive at once; a cache that has no room, or that
// came from somewhere else (a slice, the first step), moves into a new
// buffer first. The old view stays valid: it covers the prefix only.
func (b *Backend) appendCache(ta, tb *tensor, axis int, vt bool) engine.Tensor {
	n, m := ta.shape[axis], tb.shape[axis]
	need := n + m
	shape := append([]int(nil), ta.shape...)
	shape[axis] = need
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rec == nil {
		b.newRec()
	}
	grp := ta.grp
	if b.rec0 != nil {
		if grp != nil && grp.base != nil && ta.cacheLen == n && grp.cap >= need && grp.vt == vt {
			if out, ok := b.recordAppend(grp, tb, shape, axis); ok {
				b.mu.Unlock()
				b.track(out)
				b.mu.Lock()
				return out
			}
		}
		b.rec0.spoilAt("a cache append with no room", fmt.Sprintf(": %d at %d (cap %v)", tb.shape[axis], n, grp != nil && grp.cap >= need))
	}
	if grp == nil || grp.base == nil || ta.cacheLen != n || grp.cap < need || grp.vt != vt {
		// A new buffer with room: the old cache is copied in by the flush.
		grp = b.newCacheBuffer(shape, axis, vt, ta.firstPos())
		b.writeCache(grp, ta, 0)
	}
	b.writeCache(grp, tb, n)
	out := &tensor{shape: shape, dt: engine.F16, grp: grp, cacheLen: need}
	memMu.Lock()
	grp.refs++
	memMu.Unlock()
	out.t = b.cacheView(grp, shape)
	b.mu.Unlock()
	b.track(out)
	b.mu.Lock()
	return out
}

// newCacheBuffer is a cleared cache buffer for need = shape[axis] tokens
// and the room past them, as appendCache makes one, whose first token is
// at position off. Called with b.mu held.
func (b *Backend) newCacheBuffer(shape []int, axis int, vt bool, off int) *batch {
	// The room is counted at f16's bytes a token whatever the type: a
	// layer's keys and values must get the same room, and under
	// MEMDOORLLM_KV=q8_0 without flash attention the keys are Q8_0 and the
	// values f16 (TestALayersKeysAndValuesGetTheSameRoom).
	need := shape[axis]
	return b.newCacheBufferSpare(shape, axis, vt, off, reservedSpare(need, b.reserved, numel(shape)/need*2, b.reservedFree, b.cacheTokenBytes))
}

// newCacheBufferSpare is newCacheBuffer with spare tokens of room past
// need. Called with b.mu held.
func (b *Backend) newCacheBufferSpare(shape []int, axis int, vt bool, off, spare int) *batch {
	need := shape[axis]
	typ := b.cacheType(shape, vt)
	capShape := append([]int(nil), shape...)
	capShape[axis] = (need + spare + kvPad - 1) / kvPad * kvPad
	// The buffer's context also holds every prefix view made over its
	// life (one a step, up to spare of them, two tensors each for a
	// transposed value cache): it must outlive the recording contexts
	// those steps flush.
	ctx := newCtx(ctxMem + C.size_t(C.ggml_tensor_overhead())*C.size_t(2*(spare+64)))
	cne := ne(capShape)
	if vt {
		cne[0], cne[1] = cne[1], cne[0]
	}
	base := C.memdoorllm_new(ctx, typ, cne[0], cne[1], cne[2], cne[3])
	pooled := cachePool()
	var buf C.ggml_backend_buffer_t
	if pooled {
		buf = b.takeCacheBuffer(base)
	} else {
		buf = b.allocCtx(ctx)
	}
	if buf == nil {
		C.ggml_free(ctx)
		panic("ggml: no room on the device for the cache")
	}
	// Zeros past the cache: a prompt chunk reads up to kvPad of them,
	// masked, and a masked garbage NaN would still poison the sum.
	C.ggml_backend_buffer_clear(buf, 0)
	if !pooled {
		b.noteBuf(buf, heldCaches)
	}
	logAlloc("cache "+typeName(typ), C.ggml_nbytes(base), capShape)
	return &batch{ctx: ctx, buf: buf, base: base, cap: capShape[axis], vt: vt, off: off, pooled: pooled}
}

// cachePool (MEMDOORLLM_GGML_CACHE_POOL=1) takes a cache buffer from the
// kept buffers (ownPool) and gives it back there when the cache is freed,
// its size rounded up to a MiB so that the next prompt's fits. A prompt
// read on Inkling 2 makes caches of its own for every visit, copied into
// the pools when it joins and freed: a burst of 40 prompts of 1,100 words
// made 11,136 of them, and the GPU waited for their cudaMalloc and
// cudaFree, 9,235 calls of 0.1 to 10 ms, 1.7 s of 7.1 idle. vLLM takes
// a request's blocks from a pool made once. Read at each call.
func cachePool() bool { return envvar.Getenv("MEMDOORLLM_GGML_CACHE_POOL") == "1" }

// takeCacheBuffer is a kept buffer for base, laid out at its start, else a
// new one; nil when the device has no room. Called with b.mu held.
func (b *Backend) takeCacheBuffer(base *C.struct_ggml_tensor) C.ggml_backend_buffer_t {
	size := (C.ggml_backend_buft_get_alloc_size(b.buft, base) + 1<<20 - 1) &^ (1<<20 - 1)
	take := func() C.ggml_backend_buffer_t {
		memMu.Lock()
		defer memMu.Unlock()
		return b.takeOwned(b.buft, size)
	}
	buf := take()
	if buf == nil && b.drainKept() {
		buf = take()
	}
	for buf == nil && b.moreRoom() {
		buf = take()
	}
	if buf == nil {
		return nil
	}
	if C.ggml_backend_tensor_alloc(buf, base, C.ggml_backend_buffer_get_base(buf)) != C.GGML_STATUS_SUCCESS {
		memMu.Lock()
		giveOwned(buf)
		memMu.Unlock()
		return nil
	}
	b.relabel(buf, heldCaches)
	return buf
}

// poolBuffer is a cleared cache buffer of shape [B, H, room, D], of type
// typ, and a view of the whole of it, which holds it.
func (b *Backend) poolBuffer(shape []int, vt bool, typ C.enum_ggml_type) *tensor {
	ctx := newCtx(ctxMem + C.size_t(C.ggml_tensor_overhead())*64)
	cne := ne(shape)
	if vt {
		cne[0], cne[1] = cne[1], cne[0]
	}
	base := C.memdoorllm_new(ctx, typ, cne[0], cne[1], cne[2], cne[3])
	buf := b.allocCtx(ctx)
	if buf == nil {
		C.ggml_free(ctx)
		panic("ggml: no room on the device for a key and value pool")
	}
	C.ggml_backend_buffer_clear(buf, 0)
	b.noteBuf(buf, heldPools)
	logAlloc("pool "+typeName(typ), C.ggml_nbytes(base), shape)
	grp := &batch{ctx: ctx, buf: buf, base: base, cap: shape[2], vt: vt}
	out := &tensor{shape: append([]int(nil), shape...), dt: engine.F16, grp: grp, cacheLen: shape[2], pin: true}
	memMu.Lock()
	grp.refs++
	memMu.Unlock()
	b.mu.Lock()
	out.t = b.cacheView(grp, shape)
	b.mu.Unlock()
	b.track(out)
	return out
}

// reservedSpare is the spare room, in tokens, of a cache buffer that holds
// need tokens at perToken bytes each when the request reserved room for
// reserved tokens: the reservation, no more than the tokens the device's
// free memory holds for every cache of a conversation (total bytes a token
// between them, the model's config: SetCacheTokenBytes), and never less
// than cacheSpare; a buffer grown with no reservation grows no further
// than that either. A model has many caches (Inkling 2 Mini: 96, 196 KB a
// token between them) and each reserved the whole request: one with
// max_tokens 120,000 asked for 23 GB and was refused ("no room on the
// device for the cache", RTX 5000 Ada 32 GB, 2026-11-27) before it had
// written a token. Bounded instead by a 256th of the free memory a cache,
// Qwen4-35B-A3B's ~30 caches reserved ~6k tokens on a 24 GB card, grew by
// half again past them, and a 64k prompt found no room for a copy at
// 53,504 tokens, 43.7 KB a token held against 22.5 (RTX 3090, finding
// 443). Without the total, a 256th of the free memory a cache.
func reservedSpare(need, reserved, perToken int, free, total int64) int {
	spare := cacheSpare(need)
	fits := -1
	switch {
	case total > 0 && free > 0:
		fits = int(free / total)
	case perToken > 0 && free > 0:
		fits = int(free / 256 / int64(perToken))
	}
	if total > 0 && fits >= 0 && need+spare > fits {
		spare = max(cacheGrow, fits-need)
	}
	want := reserved - need
	if want <= spare {
		return spare
	}
	if fits >= 0 && fits < need+want {
		want = fits - need
	}
	return max(spare, want)
}

// SetCacheTokenBytes sets the bytes a token of a conversation's caches
// take between them, from the model's config (rule 7): what a cache's
// reservation and growth are bounded by (reservedSpare); 0 for a 256th of
// the free memory a cache.
func (b *Backend) SetCacheTokenBytes(n int64) {
	b.mu.Lock()
	b.cacheTokenBytes = n
	b.mu.Unlock()
}

// cacheGrow is the least spare room a cache buffer is made with, in tokens.
const cacheGrow = 256

// ReserveCache makes the caches made from now on hold tokens positions from
// the start, the way llama.cpp and Ollama size theirs for the context: the
// prompt is read without a cache being copied. Pages a cache never writes
// are not touched on the CPU.
func (b *Backend) ReserveCache(tokens int) {
	free := b.devFree()
	b.mu.Lock()
	b.reserved, b.reservedFree = tokens, free
	b.mu.Unlock()
}

// AppendValues is Concat along the token axis for an attention value cache
// (engine.ValueCache). Without flash attention the cache is kept transposed,
// tokens innermost, as llama.cpp keeps it: v·scores reads it in place
// instead of copying the whole cache transposed in every layer.
func (b *Backend) AppendValues(cache, x engine.Tensor) engine.Tensor {
	ta, tb := as(cache), as(x)
	if b.flash || ta.dt != engine.F16 || tb.dt != engine.F16 || len(ta.shape) != 4 {
		return b.Concat(cache, x, 2)
	}
	return b.appendCache(ta, tb, 2, true)
}

// flashOnGPU is whether a GPU backend uses flash attention: MEMDOORLLM_GGML_FLASH=1
// turns it on, off otherwise until measured on a GPU. With it the value
// cache is kept as the keys are, tokens outermost, so MEMDOORLLM_KV=q8_0 makes
// the values Q8_0 too: the cache a token is about half of f16's, where the
// transposed value cache keeps the values f16.
func flashOnGPU() bool { return envvar.Getenv("MEMDOORLLM_GGML_FLASH") == "1" }

// fewerCopies (MEMDOORLLM_GGML_FEWER_COPIES=1) gives the gated delta scan q, k
// and v as views of the conv's output instead of copies: the kernel reads
// them by their strides. Copies were 11% of the 27B's prefill on an RTX 5090.
var fewerCopies = envvar.Getenv("MEMDOORLLM_GGML_FEWER_COPIES") == "1"

// SetFewerCopies sets MEMDOORLLM_GGML_FEWER_COPIES for the graphs built from now
// on and returns the value it replaces: for tests.
func SetFewerCopies(on bool) bool {
	old := fewerCopies
	fewerCopies = on
	return old
}

// flashOnCPU is whether the CPU backend uses flash attention:
// MEMDOORLLM_GGML_FLASH=1 or 0, else on x86 (prefill 14.9 → 19.1 tok/s on four
// Xeon cores) and off on ARM, where llama.cpp's prompt reading is faster
// without it (223.6 vs 174.8 tok/s on an M4's ten cores).
func flashOnCPU() bool {
	switch envvar.Getenv("MEMDOORLLM_GGML_FLASH") {
	case "1":
		return true
	case "0":
		return false
	}
	return runtime.GOARCH != "arm64"
}

// cacheSpare is the room a cache buffer of need tokens is made with: half
// again, so a long prompt copies its cache a few times in all rather than
// once every other chunk (a fixed 256 copied 7.7 GB over an 8K-token
// prefill of a 1.7B).
func cacheSpare(need int) int {
	return max(cacheGrow, need/2)
}

// gcEvery is how many flushes pass between collections (see flushLocked);
// MEMDOORLLM_GGML_GC overrides (0 turns it off), MEMDOORLLM_GGML_GCSYNC=1 collects
// on the flushing goroutine itself. Both for measuring.
var (
	gcEvery = func() int {
		if v, err := strconv.Atoi(envvar.Getenv("MEMDOORLLM_GGML_GC")); err == nil && v >= 0 {
			return v
		}
		return 4
	}()
	gcSync  = envvar.Getenv("MEMDOORLLM_GGML_GCSYNC") == "1"
	freeLog = envvar.Getenv("MEMDOORLLM_GGML_FREELOG") == "1"
	// memLog (MEMDOORLLM_GGML_MEMLOG=1) prints every device allocation the
	// backend makes, with its size and what it is for.
	memLog = envvar.Getenv("MEMDOORLLM_GGML_MEMLOG") == "1"
	// asyncFlush (MEMDOORLLM_GGML_ASYNC_FLUSH=0 turns it off) leaves a flush
	// computing while the host records the next one; see settle.
	asyncFlush = envvar.Getenv("MEMDOORLLM_GGML_ASYNC_FLUSH") != "0"
)

// inflight is the backend whose last flush, or a copy queued after it
// (ownLocked), may still be running. ggml-cuda reads, writes and copies a
// tensor on another stream than the one a graph computes on, so a host access
// waits for it first (settle). A copy queued on the compute stream needs no
// wait itself, but what reads its result does.
var inflight struct {
	sync.Mutex
	be C.ggml_backend_t
}

// launched records that be was given work the host did not wait for. Another
// backend's is waited for first: settle waits for one.
func launched(be C.ggml_backend_t) {
	inflight.Lock()
	if inflight.be != nil && inflight.be != be {
		C.ggml_backend_synchronize(inflight.be)
	}
	inflight.be = be
	inflight.Unlock()
}

// settle waits for a flush still computing.
func settle() {
	inflight.Lock()
	if inflight.be != nil {
		C.ggml_backend_synchronize(inflight.be)
		inflight.be = nil
	}
	inflight.Unlock()
	freeLate()
}

func logAlloc(what string, bytes C.size_t, shape []int) {
	if memLog {
		fmt.Fprintf(os.Stderr, "ggml alloc: %s %.1f MiB %v\n", what, float64(bytes)/(1<<20), shape)
	}
}

// cacheView is a view of the first shape[axis] tokens of a cache buffer.
func (b *Backend) cacheView(grp *batch, shape []int) *C.struct_ggml_tensor {
	return cachePrefix(grp.ctx, grp, shape)
}

// cachePrefix is a view, made in ctx, of the first shape[nd-2] tokens of a
// cache buffer, in the cache's logical [B, H, L, D] order.
func cachePrefix(ctx *C.struct_ggml_context, grp *batch, shape []int) *C.struct_ggml_tensor {
	m := ne(shape)
	base := grp.base
	if grp.vt {
		v := C.ggml_view_4d(ctx, base, m[1], m[0], m[2], m[3], base.nb[1], base.nb[2], base.nb[3], 0)
		C.ggml_backend_view_init(v)
		p := C.ggml_permute(ctx, v, 1, 0, 2, 3)
		C.ggml_backend_view_init(p)
		return p
	}
	v := C.ggml_view_4d(ctx, base, m[0], m[1], m[2], m[3], base.nb[1], base.nb[2], base.nb[3], 0)
	C.ggml_backend_view_init(v)
	return v
}

// kvPad is the token multiple a prompt chunk reads the caches padded to.
const kvPad = 32

// paddedLen is the length a cache view can be read padded to, within its
// buffer (whose room past the cache is zeros), or 0 for a tensor that is
// not a cache view.
func (t *tensor) paddedLen() int {
	n := t.cacheLen
	if t.grp == nil || t.grp.base == nil || n == 0 || len(t.shape) != 4 || t.shape[2] != n {
		return 0
	}
	p := (n + kvPad - 1) / kvPad * kvPad
	if p > t.grp.cap {
		return 0
	}
	return p
}

// firstPos is the position of a cache's first token.
func (t *tensor) firstPos() int {
	if t.grp != nil && t.grp.base != nil {
		return t.grp.off
	}
	return t.off
}

// padTokens is shape with its token axis (nd-2) set to n.
func padTokens(shape []int, n int) []int {
	s := append([]int(nil), shape...)
	s[len(s)-2] = n
	return s
}

// holdGrp takes a reference on the cache a pending write goes into, given
// back after the flush that runs it (extraGrps). Called with b.mu held.
func (b *Backend) holdGrp(g *batch) {
	if g == nil {
		return
	}
	memMu.Lock()
	g.refs++
	memMu.Unlock()
	b.extraGrps = append(b.extraGrps, g)
}

// takeGrps is the caches the pending writes hold, which the caller gives
// back (releaseGrps) once their graph has run. Called with b.mu held.
func (b *Backend) takeGrps() []*batch {
	gs := b.extraGrps
	b.extraGrps = nil
	return gs
}

// releaseGrps gives back the references holdGrp took.
func releaseGrps(gs []*batch) {
	if len(gs) == 0 {
		return
	}
	memMu.Lock()
	for _, g := range gs {
		g.release()
	}
	memMu.Unlock()
}

// writeCache records the copy of x into the cache buffer at token offset
// off along the token axis (nd-2, ggml's ne1), to run first in the next
// flush.
func (b *Backend) writeCache(grp *batch, x *tensor, off int) {
	base := grp.base
	if base._type == C.GGML_TYPE_Q8_0 {
		b.holdGrp(grp)
		b.writeQ8(base, -1, x, off)
		return
	}
	b.writeCacheFrom(grp, x.shape, cacheSource(b.rec, x), x, off)
}

// writeCacheFrom copies src, of shape, into the f16 cache buffer grp at
// token off; dep holds what src reads until the flush.
func (b *Backend) writeCacheFrom(grp *batch, shape []int, src *C.struct_ggml_tensor, dep *tensor, off int) {
	b.holdGrp(grp)
	m := ne(shape)
	base := grp.base
	var dst *C.struct_ggml_tensor
	if grp.vt {
		d := C.ggml_view_4d(b.rec, base, m[1], m[0], m[2], m[3], base.nb[1], base.nb[2], base.nb[3], C.size_t(off)*C.size_t(base.nb[0]))
		C.ggml_backend_view_init(d)
		dst = C.ggml_permute(b.rec, d, 1, 0, 2, 3)
	} else {
		dst = C.ggml_view_4d(b.rec, base, m[0], m[1], m[2], m[3], base.nb[1], base.nb[2], base.nb[3], C.size_t(off)*C.size_t(base.nb[1]))
	}
	C.ggml_backend_view_init(dst)
	b.extra = append(b.extra, sited(C.ggml_cpy(b.rec, src, dst)))
	b.extraDeps = append(b.extraDeps, dep)
}

func (b *Backend) Slice(x engine.Tensor, axis, start, end int) engine.Tensor {
	tx := as(x)
	nd := len(tx.shape)
	if axis < 0 {
		axis += nd
	}
	if end < 0 {
		end += tx.shape[axis] + 1
	}
	if end > tx.shape[axis] {
		end = tx.shape[axis]
	}
	shape := append([]int(nil), tx.shape...)
	shape[axis] = end - start
	g := nd - 1 - axis
	var view *C.struct_ggml_tensor
	var gen uint64
	fn := func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		m := ne(shape)
		t := tx.t
		if C.ggml_is_transposed(t) { // a value cache view (AppendValues)
			t = C.ggml_cont(ctx, t)
		}
		offset := C.size_t(start) * C.size_t(t.nb[g])
		v := C.ggml_view_4d(ctx, t, m[0], m[1], m[2], m[3], t.nb[1], t.nb[2], t.nb[3], offset)
		if !tx.kv8() && nd <= 4 {
			if sv := b.inPlace(tx); sv != tx.t {
				// A cut of a cut: a view of the first one's view.
				view = lazyView(C.ggml_view_4d(ctx, sv, m[0], m[1], m[2], m[3], sv.nb[1], sv.nb[2], sv.nb[3], C.size_t(start)*C.size_t(sv.nb[g])))
			} else if t.op != C.GGML_OP_NONE {
				view = lazyView(v)
			}
			gen = b.recGen
		}
		// A slice of what this graph computes stays a view when its values
		// lie together (q, k and v cut from one projection). A slice of a
		// leaf is copied: a cache is written in place later in the step.
		// The reshape gives the view a fresh tensor's strides: a view keeps
		// its source's on the axes of one element, and a pinned state is
		// copied tensor to tensor, which wants the same layout.
		if t.op != C.GGML_OP_NONE && bool(C.ggml_is_contiguous(v)) {
			return C.ggml_reshape_4d(ctx, v, m[0], m[1], m[2], m[3])
		}
		if tx.kv8() {
			return contQ8(ctx, v)
		}
		return C.ggml_cont(ctx, v)
	}
	var out *tensor
	if tx.kv8() {
		out = b.kv8Op(tx, shape, fn)
	} else {
		out = b.op(tx.dt, shape, []*tensor{tx}, fn)
	}
	out.view, out.viewGen = view, gen
	if first := tx.firstPos(); nd == 4 && axis == 2 && first > 0 {
		// The tokens of a cache cut at its front (TrimFront) keep their
		// positions: a slice of one starts start tokens past its first.
		out.off = first + start
	}
	return out
}

// TakeAxis gathers along axis by integer indices; axis 0 on a matrix is the
// embedding lookup (ggml_get_rows). Other axes go through a transpose.
func (b *Backend) TakeAxis(a, indices engine.Tensor, axis int) engine.Tensor {
	ta, ti := as(a), as(indices)
	if ta.dropped {
		panic("ggml: a weight's packed words were dropped after its Q4_1 repack; it was never gathered before")
	}
	ta.gathered = true
	nd := len(ta.shape)
	if axis < 0 {
		axis += nd
	}
	if axis != 0 {
		order := make([]int, nd)
		order[0] = axis
		k := 1
		for i := 0; i < nd; i++ {
			if i != axis {
				order[k] = i
				k++
			}
		}
		g := b.TakeAxis(b.Transpose(a, order...), indices, 0)
		inv := make([]int, nd)
		for i, o := range order {
			inv[o] = i
		}
		return b.Transpose(g, inv...)
	}
	n := numel(ti.shape)
	shape := append([]int{n}, ta.shape[1:]...)
	rows := numel(ta.shape[1:])
	var gather *gatherRef
	if ti.host != nil && ta.grp == nil && ta.t != nil && ta.t.data != nil && len(ta.shape) == 2 && !ta.native {
		gather = &gatherRef{src: ta, ids: ti}
	}
	dt := ta.dt
	if ta.native {
		dt = engine.F32 // ggml decodes the rows of a type a GGUF stores (GGUFWeight)
	}
	out := b.op(dt, shape, []*tensor{ta, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		src := C.ggml_reshape_2d(ctx, ta.t, C.int64_t(rows), C.int64_t(ta.shape[0]))
		idx := C.ggml_reshape_1d(ctx, ti.t, C.int64_t(n))
		got := C.ggml_get_rows(ctx, src, idx) // F32 out for float types; same type for I32
		m := ne(shape)
		out := C.ggml_reshape_4d(ctx, got, m[0], m[1], m[2], m[3])
		if dt != engine.F32 && dt != engine.I32 && dt != engine.U32 {
			return C.ggml_cast(ctx, out, ggmlType(dt))
		}
		return C.ggml_cont(ctx, out)
	})
	out.gather = gather
	return out
}

// ---- reductions and norms ----

func (b *Backend) Softmax(x engine.Tensor, axis int) engine.Tensor {
	tx := as(x)
	nd := len(tx.shape)
	if axis < 0 {
		axis += nd
	}
	if axis != nd-1 {
		order := make([]int, nd)
		for i := range order {
			order[i] = i
		}
		order[axis], order[nd-1] = order[nd-1], order[axis]
		return b.Transpose(b.Softmax(b.Transpose(x, order...), -1), order...)
	}
	return b.op(engine.F32, tx.shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor { return C.ggml_soft_max(ctx, f32(ctx, tx)) })
}

func (b *Backend) Mean(x engine.Tensor, axis int) engine.Tensor {
	tx := as(x)
	nd := len(tx.shape)
	if axis < 0 {
		axis += nd
	}
	if n := tx.shape[max(axis, 0)]; axis == nd-2 && nd <= 4 && meanPool() && n <= 8 && n&(n-1) == 0 {
		// The mean over the axis before the last, of 2, 4 or 8: an average
		// pooling of windows of n along it, read where the values lie. The
		// kernel adds each value times 1/n in the axis' order, the sum in
		// that order over n to the bit when n is a power of two.
		shape := append(append([]int(nil), tx.shape[:axis]...), tx.shape[axis+1:]...)
		return b.op(engine.F32, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			in := contig(ctx, f32(ctx, tx))
			p := C.ggml_pool_2d(ctx, in, C.GGML_OP_POOL_AVG, 1, C.int(n), 1, C.int(n), 0, 0)
			keepWidth(p, in.ne[0])
			m := ne(shape)
			return C.ggml_reshape_4d(ctx, p, m[0], m[1], m[2], m[3])
		})
	}
	if axis != nd-1 {
		// The axis moved to the end, the others kept in their order. (It was
		// swapped with the last one, which left the others in order only
		// for the axis before the last: the mean over axis 0 of [2, 6, 16]
		// came back as [16, 6] read as [6, 16].)
		order := make([]int, 0, nd)
		for i := 0; i < nd; i++ {
			if i != axis {
				order = append(order, i)
			}
		}
		return b.Mean(b.Transpose(x, append(order, axis)...), -1)
	}
	shape := append([]int(nil), tx.shape[:nd-1]...)
	return b.op(engine.F32, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, C.ggml_mean(ctx, f32(ctx, tx)), m[0], m[1], m[2], m[3])
	})
}

// keepWidth gives p, a pooling not yet allocated whose windows are 1 wide,
// the width w of its input. ggml works the output's width out in f32, which
// does not hold every integer past 2^24: the 23,990,043 scores of a chunk
// of a 111,453 token prompt came back as another number, and ggml's assert
// ended the server.
func keepWidth(p *C.struct_ggml_tensor, w C.int64_t) {
	p.ne[0] = w
	for i := 1; i < len(p.nb); i++ {
		p.nb[i] = p.nb[i-1] * C.size_t(p.ne[i-1])
	}
}

// meanPool (MEMDOORLLM_GGML_MEAN_POOL=1) takes the mean over the axis before
// the last, of 2, 4 or 8 values, as an average pooling: Qwen4 mixes its 4
// streams and sums its 8 experts that way in every layer, and the
// transposed copy and the row reduce it replaces were 1.82 ms of an 8-row
// decode step's 9.23 ms of kernels on an RTX 5090 (0.35 of one row's 4.77).
func meanPool() bool { return envvar.Getenv("MEMDOORLLM_GGML_MEAN_POOL") == "1" }

// f32Weight gives a small bf16 weight its f32 copy, converted once and kept
// with it (f32 reads it): each was cast again in every step, a copy node
// for each of the 27B's 305 (the norms' weights, the scan's). Only bf16:
// a checkpoint's weights are, and no state or cache is, so what is copied
// never changes.
func (b *Backend) f32Weight(w *tensor) {
	if w.dt != engine.BF16 || w.f32w != nil || w.buf == nil && w.aliasOf == nil || w.t == nil || numel(w.shape) > 1<<16 {
		return
	}
	n := numel(w.shape)
	raw := make([]uint16, n)
	settle()
	C.ggml_backend_tensor_get(w.t, unsafe.Pointer(&raw[0]), 0, C.size_t(n*2))
	vals := make([]float32, n)
	for i, h := range raw {
		vals[i] = math.Float32frombits(uint32(h) << 16)
	}
	w.f32w = b.newFrom(engine.F32, w.shape, unsafe.Pointer(&vals[0]), n*4)
	w.f32w.pin, w.f32w.loaded = true, true // made of a weight, as it is
	b.mu.Lock()
	if rs := b.rec0; rs != nil && len(rs.leaves) > 0 && rs.leaves[len(rs.leaves)-1] == w.f32w {
		// The weight's, not the step's: a step's leaves are let go when it
		// ends, and the copy was swept under the weight. Qwen4's indexer
		// norms, first read in a step recorded past the budget, then read
		// another tensor's memory (2026-12-21).
		rs.leaves = rs.leaves[:len(rs.leaves)-1]
	}
	b.mu.Unlock()
}

// RMSNormPlain is RMSNorm with no weight (engine.PlainNorm): ggml's norm
// alone, not its norm and a product by ones.
func (b *Backend) RMSNormPlain(x engine.Tensor, eps float32) engine.Tensor {
	tx := as(x)
	return b.op(engine.F32, tx.shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_rms_norm(ctx, f32(ctx, tx), C.float(eps))
	})
}

var _ engine.PlainNorm = (*Backend)(nil)

func (b *Backend) RMSNorm(x, weight engine.Tensor, eps float32) engine.Tensor {
	tx, tw := as(x), as(weight)
	return b.op(engine.F32, tx.shape, []*tensor{tx, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		// The copy of a cut, not its view (inPlace): ggml-cuda's rms_norm
		// reads strided rows, but with other bits (finding 425).
		n, w := C.ggml_rms_norm(ctx, f32(ctx, tx), C.float(eps)), f32(ctx, tw)
		if !bool(C.ggml_can_repeat(w, n)) {
			panic(fmt.Sprintf("ggml: RMSNorm of %v (ne %v) by a weight of %v (ne %v)", tx.shape, n.ne, tw.shape, w.ne))
		}
		return C.ggml_mul(ctx, n, w)
	})
}

// hcOps (MEMDOORLLM_GGML_HC_OPS=1, on for Qwen4 on CUDA, defaults.go) takes
// a hyper-connection's mix and combine as ggml's ops for them
// (ggml_dsv4_hc_pre_gated, ggml_dsv4_hc_post), as llama.cpp's qwen4exp
// graph does: the sigmoid of the gate, its product with the normed streams
// and their mean in one kernel, and the weights' sigmoid, their scale, the
// product with the sublayer's output and the add to the streams in one
// (ggml-cuda fuses the sigmoid and the scale into the combine). The
// separate kernels were 19% of a 1,149-token prompt's kernel time on an RTX
// 5090 as broadcasts alone. Read at each graph build.
func hcOps() bool { return envvar.Getenv("MEMDOORLLM_GGML_HC_OPS") == "1" }

// NormWeightBroadcasts: RMSNorm multiplies by its weight with ggml's
// broadcast, whatever the weight's shape (engine.StreamMixer).
func (b *Backend) NormWeightBroadcasts() bool { return true }

// rowsOf is the product of a shape's axes before the last.
func rowsOf(shape []int) int {
	n := 1
	for _, d := range shape[:len(shape)-1] {
		n *= d
	}
	return n
}

// StreamMix is engine.StreamMixer's mix: scale * sum over the streams of
// xn * sigmoid(gate), the scale 1/hc.
func (b *Backend) StreamMix(xn, gate engine.Tensor, hc int) engine.Tensor {
	tx, tg := as(xn), as(gate)
	nd := len(tx.shape)
	if !hcOps() || nd > 4 || tx.shape[nd-1]%hc != 0 || !slices.Equal(tx.shape, tg.shape) {
		return nil
	}
	D, rows := tx.shape[nd-1]/hc, rowsOf(tx.shape)
	shape := append(append([]int(nil), tx.shape[:nd-1]...), D)
	return b.op(engine.F32, shape, []*tensor{tx, tg}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		x3 := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(D), C.int64_t(hc), C.int64_t(rows))
		g3 := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tg)), C.int64_t(D), C.int64_t(hc), C.int64_t(rows))
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, C.ggml_dsv4_hc_pre_gated(ctx, x3, g3, C.float(1/float32(hc))), m[0], m[1], m[2], m[3])
	})
}

// StreamCombine is engine.StreamMixer's combine: h + x * 2*sigmoid(w), w
// the hc values a row of scaled from at, read where they lie. The sigmoid,
// the scale and the op are three nodes one after another, which ggml-cuda
// runs as one kernel (fusion.cu, hc_post_gate_ops_3).
func (b *Backend) StreamCombine(h, x, scaled engine.Tensor, at, hc int) engine.Tensor {
	th, tx, ts := as(h), as(x), as(scaled)
	nd := len(th.shape)
	if !hcOps() || nd > 4 || th.shape[nd-1]%hc != 0 || len(ts.shape) != nd || at+hc > ts.shape[nd-1] {
		return nil
	}
	D, rows, n := th.shape[nd-1]/hc, rowsOf(th.shape), ts.shape[nd-1]
	if tx.shape[len(tx.shape)-1] != D || rowsOf(tx.shape) != rows || rowsOf(ts.shape) != rows {
		return nil
	}
	return b.op(engine.F32, th.shape, []*tensor{th, tx, ts}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		x2 := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(D), C.int64_t(rows))
		h3 := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, th)), C.int64_t(D), C.int64_t(hc), C.int64_t(rows))
		s2 := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, ts)), C.int64_t(n), C.int64_t(rows))
		w := C.ggml_view_2d(ctx, s2, C.int64_t(hc), C.int64_t(rows), s2.nb[1], C.size_t(at)*s2.nb[0])
		w = C.ggml_scale(ctx, C.ggml_sigmoid(ctx, w), 2)
		m := ne(th.shape)
		return C.ggml_reshape_4d(ctx, C.ggml_dsv4_hc_post(ctx, x2, h3, w, nil), m[0], m[1], m[2], m[3])
	})
}

var _ engine.StreamMixer = (*Backend)(nil)

// sinkOps takes Sinkhorn hyper-connections as ggml's ops for them
// (ggml_dsv4_hc_comb, _pre, _post), as llama.cpp's graph does: one kernel
// where the softmax and each normalization were a mean, two scales and a
// division. DeepSeek V4.1 Flash's step alone was ~19,000 kernels, 37% of
// them scales and 17% divisions (two RTX PRO 6000, 2027-01-01).
// MEMDOORLLM_GGML_SINK_OPS=0 builds them from the small ops. Read at each
// graph build.
func sinkOps() bool { return envvar.Getenv("MEMDOORLLM_GGML_SINK_OPS") != "0" }

// SinkComb is engine.SinkhornMixer's matrix. ggml's op is written for 4
// streams.
func (b *Backend) SinkComb(raw, scale, base engine.Tensor, eps float32, iters, hc int) engine.Tensor {
	tr, ts, tb := as(raw), as(scale), as(base)
	nd, M := len(tr.shape), (2+hc)*hc
	if !sinkOps() || hc != 4 || iters < 1 || nd > 4 || tr.shape[nd-1] != M || len(ts.shape) != 1 || ts.shape[0] < 3 || len(tb.shape) != 1 || tb.shape[0] != M {
		return nil
	}
	rows := rowsOf(tr.shape)
	return b.op(engine.F32, []int{rows, hc, hc}, []*tensor{tr, ts, tb}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		m2 := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tr)), C.int64_t(M), C.int64_t(rows))
		return C.ggml_dsv4_hc_comb(ctx, m2, f32(ctx, ts), f32(ctx, tb), C.float(eps), C.int32_t(iters))
	})
}

// SinkRead is engine.SinkhornMixer's read of the streams.
func (b *Backend) SinkRead(h, pre engine.Tensor, hc int) engine.Tensor {
	th, tp := as(h), as(pre)
	nd := len(th.shape)
	if !sinkOps() || nd > 4 || th.shape[nd-1]%hc != 0 || tp.shape[len(tp.shape)-1] != hc || rowsOf(tp.shape) != rowsOf(th.shape) {
		return nil
	}
	D, rows := th.shape[nd-1]/hc, rowsOf(th.shape)
	shape := append(append([]int(nil), th.shape[:nd-1]...), D)
	return b.op(engine.F32, shape, []*tensor{th, tp}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		x3 := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, th)), C.int64_t(D), C.int64_t(hc), C.int64_t(rows))
		w2 := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tp)), C.int64_t(hc), C.int64_t(rows))
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, C.ggml_dsv4_hc_pre(ctx, x3, w2), m[0], m[1], m[2], m[3])
	})
}

// SinkWrite is engine.SinkhornMixer's write back to the streams.
func (b *Backend) SinkWrite(h, x, post, comb engine.Tensor, hc int) engine.Tensor {
	th, tx, tp, tc := as(h), as(x), as(post), as(comb)
	nd := len(th.shape)
	if !sinkOps() || nd > 4 || th.shape[nd-1]%hc != 0 {
		return nil
	}
	D, rows := th.shape[nd-1]/hc, rowsOf(th.shape)
	if tx.shape[len(tx.shape)-1] != D || rowsOf(tx.shape) != rows || tp.shape[len(tp.shape)-1] != hc || rowsOf(tp.shape) != rows || !slices.Equal(tc.shape, []int{rows, hc, hc}) {
		return nil
	}
	return b.op(engine.F32, th.shape, []*tensor{th, tx, tp, tc}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		x2 := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(D), C.int64_t(rows))
		h3 := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, th)), C.int64_t(D), C.int64_t(hc), C.int64_t(rows))
		p2 := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tp)), C.int64_t(hc), C.int64_t(rows))
		m := ne(th.shape)
		return C.ggml_reshape_4d(ctx, C.ggml_dsv4_hc_post(ctx, x2, h3, p2, contig(ctx, f32(ctx, tc))), m[0], m[1], m[2], m[3])
	})
}

var _ engine.SinkhornMixer = (*Backend)(nil)

func (b *Backend) LayerNorm(x, weight, bias engine.Tensor, eps float32) engine.Tensor {
	tx, tw, tb := as(x), as(weight), as(bias)
	return b.op(engine.F32, tx.shape, []*tensor{tx, tw, tb}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_add(ctx, C.ggml_mul(ctx, C.ggml_norm(ctx, f32(ctx, tx), C.float(eps)), f32(ctx, tw)), f32(ctx, tb))
	})
}

func (b *Backend) Argmax(x engine.Tensor, axis int) engine.Tensor {
	tx := as(x)
	nd := len(tx.shape)
	if axis < 0 {
		axis += nd
	}
	if axis != nd-1 {
		order := make([]int, nd)
		for i := range order {
			order[i] = i
		}
		order[axis], order[nd-1] = order[nd-1], order[axis]
		return b.Argmax(b.Transpose(x, order...), -1)
	}
	shape := append([]int(nil), tx.shape[:nd-1]...)
	return b.op(engine.I32, shape, []*tensor{tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, C.ggml_argmax(ctx, f32(ctx, tx)), m[0], m[1], m[2], m[3])
	})
}

// ---- matmul and attention ----

// MatMul: (…,M,K) x (…,K,N) -> (…,M,N). ggml_mul_mat(A, B) is B·Aᵀ with A
// [k,n] and B [k,m] in ne order, so A is b transposed.
func (b *Backend) MatMul(a, bb engine.Tensor) engine.Tensor {
	ta, tb := as(a), as(bb)
	na, nb := len(ta.shape), len(tb.shape)
	shape := append([]int(nil), broadcastShape(ta.shape[:na-2], tb.shape[:nb-2])...)
	shape = append(shape, ta.shape[na-2], tb.shape[nb-1])
	if w := tb.transposeOf; w != nil && nb == 2 {
		// x times a weight's transpose: ggml_mul_mat takes the weight as it
		// lies, where the general path below copied it back from the view.
		return b.op(engine.F32, shape, []*tensor{ta, tb, w}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			return thinMul(ctx, f32(ctx, w), f32(ctx, ta))
		})
	}
	if wT := b.transposedWeight(tb); wT != nil {
		// A weight: its transpose was made once, not copied every step.
		return b.op(engine.F32, shape, []*tensor{ta, tb, wT}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			return thinMul(ctx, wT.t, f32(ctx, ta))
		})
	}
	return b.op(engine.F32, shape, []*tensor{ta, tb}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		wT := C.ggml_cont(ctx, C.ggml_transpose(ctx, f32(ctx, tb)))
		return C.ggml_mul_mat(ctx, wT, f32(ctx, ta))
	})
}

// thinMul is ggml_mul_mat(w, x). With MEMDOORLLM_GGML_THIN_ROWS=1, for an f32
// w of at most 2,048 rows and a contiguous x of 4 to 16 columns, x's columns
// go as batches of one column: ggml-cuda takes f32 weights by its vector
// kernel up to 3 columns only (Ampere and newer), and from 4 to 16 by
// mul_mat_f, 32 rows a block: 4 blocks for 128 rows, 11.5 µs where the
// vector kernel takes 2.4 (14.2 µs at 12 columns, the vector kernel 6.2).
// Past 16 columns ggml-cuda takes cuBLAS, which the batches do not beat.
// The out is the same memory, ne (rows, L, ...).
// thinRowsMax is the most columns thinMul gives as batches: ggml-cuda's
// mul_mat_f takes an f32 product up to 16 (ggml_cuda_should_use_mmf).
const thinRowsMax = 16

func thinMul(ctx *C.struct_ggml_context, w, x *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	L := x.ne[1]
	if w._type != C.GGML_TYPE_F32 || L < 4 || L > thinRowsMax || w.ne[1] > 2048 || x.ne[3] != 1 || w.ne[3] != 1 ||
		!bool(C.ggml_is_contiguous(x)) || !bool(C.ggml_is_contiguous(w)) || envvar.Getenv("MEMDOORLLM_GGML_THIN_ROWS") != "1" {
		return C.ggml_mul_mat(ctx, w, x)
	}
	cols := C.ggml_reshape_4d(ctx, x, x.ne[0], 1, L, x.ne[2])     // ne (K, 1, L, n)
	ww := C.ggml_reshape_4d(ctx, w, w.ne[0], w.ne[1], 1, w.ne[2]) // ne (K, R, 1, n)
	return C.ggml_reshape_3d(ctx, C.ggml_mul_mat(ctx, ww, cols), w.ne[1], L, x.ne[2])
}

// stackGatesMax is the most columns a gate stackedMul takes: the widest
// step measured (40 rows) and its room.
const stackGatesMax = 64

// stackedMul is ggml_mul_mat(w, x) for n batches, w ne (K, R, n) and x ne
// (K, L, n), as one product of the batches stacked, with
// MEMDOORLLM_GGML_GATES_STACK=1 and L from 17 to 64: ne (R*n, L*n), of
// which batch g's product is the block at rows g*R and columns g*L. The
// out is a view of those n blocks, ne (R, L, n), not contiguous: for an op
// that reads through strides (an add). nil where it does not apply.
// ggml-cuda gives an f32 batch past 16 columns to cuBLAS, which ran the 3
// gates of Inkling 2 Mini at 40 rows (64 x 40 x 2,304 each) on 3 thread
// blocks, 28 µs; the stacked product is 3 times the arithmetic on the
// whole card and reads each operand once (finding 289).
func stackedMul(ctx *C.struct_ggml_context, w, x *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	L, R, n := x.ne[1], w.ne[1], x.ne[2]
	if w._type != C.GGML_TYPE_F32 || x._type != C.GGML_TYPE_F32 || n < 2 || w.ne[2] != n || L <= thinRowsMax || L > stackGatesMax ||
		x.ne[3] != 1 || w.ne[3] != 1 || !bool(C.ggml_is_contiguous(x)) || !bool(C.ggml_is_contiguous(w)) ||
		envvar.Getenv("MEMDOORLLM_GGML_GATES_STACK") != "1" {
		return nil
	}
	p := C.ggml_mul_mat(ctx, C.ggml_reshape_2d(ctx, w, w.ne[0], R*n), C.ggml_reshape_2d(ctx, x, x.ne[0], L*n))
	return C.ggml_view_3d(ctx, p, R, L, n, p.nb[1], C.size_t(R)*p.nb[0]+C.size_t(L)*p.nb[1], 0)
}

// RoPE on [B, H, L, D] with positions offset..offset+L along L. ggml wants
// ne = (D, H, L, B) with one position per ne2, so the tensor is permuted in
// and out. NeoX is MLX's non-traditional mode.
func (b *Backend) RoPE(x engine.Tensor, dims int, traditional bool, base, scale float32, offset int) engine.Tensor {
	return b.rope(as(x), dims, traditional, base, scale, offset, nil)
}

// RoPEFreqs: theta_i = pos*scale/freqs[i]. With freq_base 1 ggml's own
// factor is 1 and its freq_factors divide, so freqs is passed as is.
func (b *Backend) RoPEFreqs(x engine.Tensor, dims int, traditional bool, scale float32, offset int, freqs engine.Tensor) engine.Tensor {
	return b.rope(as(x), dims, traditional, 1, scale, offset, as(freqs))
}

func (b *Backend) rope(tx *tensor, dims int, traditional bool, base, scale float32, offset int, freqs *tensor) engine.Tensor {
	nd := len(tx.shape)
	L := tx.shape[nd-2]
	var tpos *tensor
	b.mu.Lock()
	if rs := b.rec0; rs != nil {
		if L == 1 && offset == rs.offset {
			tpos = b.here(rs.pos)
		} else {
			rs.spoilAt("RoPE away from the step's position", fmt.Sprintf(": %d at %d", L, offset))
		}
	}
	b.mu.Unlock()
	if tpos == nil {
		tpos = b.positionsFor(offset, L)
	}
	return b.ropeAt(tx, dims, traditional, base, scale, tpos, freqs)
}

// RoPEPositions is RoPE with token i of x [B, H, L, D] at pos[i]
// (engine.RowAttention): a batched step's rows, each at its conversation's
// position.
func (b *Backend) RoPEPositions(x engine.Tensor, dims int, traditional bool, base, scale float32, pos []int) engine.Tensor {
	return b.ropePositions(x, dims, traditional, base, scale, pos, nil)
}

// RoPEPositionsFreqs is RoPEPositions with per-dim frequencies, as
// RoPEFreqs (engine.RowRoPEFreqs).
func (b *Backend) RoPEPositionsFreqs(x engine.Tensor, dims int, traditional bool, scale float32, pos []int, freqs engine.Tensor) engine.Tensor {
	return b.ropePositions(x, dims, traditional, 1, scale, pos, as(freqs))
}

func (b *Backend) ropePositions(x engine.Tensor, dims int, traditional bool, base, scale float32, pos []int, freqs *tensor) engine.Tensor {
	p := make([]int32, len(pos))
	for i, v := range pos {
		p[i] = int32(v)
	}
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	if rs != nil {
		if rs.offs != nil && len(pos) == len(rs.offs) {
			return b.ropeAt(as(x), dims, traditional, base, scale, b.here(rs.posB), freqs)
		}
		rs.spoil("RoPE at several positions")
	}
	return b.ropeAt(as(x), dims, traditional, base, scale, as(b.FromInt32(p, len(p))), freqs)
}

// RoPERows is RoPE over a decode step's rows x [1, B, H, D], row j at
// pos[j] (engine.RowRoPE). That layout is ne (D, H, B, 1), the heads then
// the tokens as ggml's rope reads them: no permuted copy. RoPEPositions
// took [1, H, B, D], which its caller permuted to and from, and permuted
// it again each way itself: 8 copies a layer of a decode step for q and k.
func (b *Backend) RoPERows(x engine.Tensor, dims int, traditional bool, base, scale float32, pos []int) engine.Tensor {
	return b.ropeRows(x, dims, traditional, base, scale, pos, nil)
}

// RoPERowsFreqs is RoPERows with per-dim frequencies, as RoPEFreqs
// (engine.RowRoPEFreqs).
func (b *Backend) RoPERowsFreqs(x engine.Tensor, dims int, traditional bool, scale float32, pos []int, freqs engine.Tensor) engine.Tensor {
	return b.ropeRows(x, dims, traditional, 1, scale, pos, as(freqs))
}

func (b *Backend) ropeRows(x engine.Tensor, dims int, traditional bool, base, scale float32, pos []int, freqs *tensor) engine.Tensor {
	tx := as(x)
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	var tpos *tensor
	if rs != nil {
		if rs.offs != nil && len(pos) == len(rs.offs) {
			tpos = b.here(rs.posB)
		} else {
			rs.spoil("RoPE at several positions")
		}
	}
	if tpos == nil {
		p := make([]int32, len(pos))
		for i, v := range pos {
			p[i] = int32(v)
		}
		tpos = as(b.FromInt32(p, len(p)))
	}
	mode := C.int(C.GGML_ROPE_TYPE_NEOX)
	if traditional {
		mode = C.GGML_ROPE_TYPE_NORMAL
	}
	offs, back := b.ropeWithin()
	return b.op(engine.F32, tx.shape, []*tensor{tx, tpos, freqs}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		var c *C.struct_ggml_tensor
		if freqs != nil {
			c = f32(ctx, freqs)
		}
		return ropeOp(ctx, contig(ctx, f32(ctx, tx)), tpos.t, c, C.int(dims), mode, C.float(base), C.float(scale), offs, back)
	})
}

// RoPEWithin is engine.HeadRoPE: the RoPEs made inside rope turn dims
// values of a head from offs on, back for the inverse turn.
func (b *Backend) RoPEWithin(offs int, back bool, rope func() engine.Tensor) engine.Tensor {
	b.mu.Lock()
	b.ropeOffs, b.ropeBack = offs, back
	b.mu.Unlock()
	defer func() {
		b.mu.Lock()
		b.ropeOffs, b.ropeBack = 0, false
		b.mu.Unlock()
	}()
	return rope()
}

// ropeWithin is what RoPEWithin set for the RoPE being made.
func (b *Backend) ropeWithin() (offs int, back bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.ropeOffs, b.ropeBack
}

// ropeOp is ggml's rope of x at pos, from offs on in each head, back for
// the inverse turn.
func ropeOp(ctx *C.struct_ggml_context, x, pos, c *C.struct_ggml_tensor, dims, mode C.int, base, scale C.float, offs int, back bool) *C.struct_ggml_tensor {
	var r *C.struct_ggml_tensor
	if back {
		r = C.ggml_rope_ext_back(ctx, x, pos, c, dims, mode, 0, base, scale, 0, 1, 32, 1)
	} else {
		r = C.ggml_rope_ext(ctx, x, pos, c, dims, mode, 0, base, scale, 0, 1, 32, 1)
	}
	if offs > 0 {
		r = C.ggml_rope_set_offset(r, C.int(offs))
	}
	return r
}

func (b *Backend) ropeAt(tx *tensor, dims int, traditional bool, base, scale float32, tpos, freqs *tensor) engine.Tensor {
	return b.ropeLaid(tx, dims, traditional, base, scale, tpos, freqs, false)
}

// RoPETokens is engine.TokenLayout's rotation: x [1, L, H, D] is ne
// (D, H, L, 1), as ggml's rope reads it, so nothing is moved.
func (b *Backend) RoPETokens(x engine.Tensor, dims int, traditional bool, base, scale float32, offset int, freqs engine.Tensor) engine.Tensor {
	tx := as(x)
	var fr *tensor
	if freqs != nil {
		fr, base = as(freqs), 1
	}
	return b.ropeLaid(tx, dims, traditional, base, scale, b.positionsFor(offset, tx.shape[1]), fr, true)
}

// ropeLaid is ropeAt, tokens for x laid out [B, L, H, D].
func (b *Backend) ropeLaid(tx *tensor, dims int, traditional bool, base, scale float32, tpos, freqs *tensor, tokens bool) engine.Tensor {
	mode := C.int(C.GGML_ROPE_TYPE_NEOX)
	if traditional {
		mode = C.GGML_ROPE_TYPE_NORMAL
	}
	offs, back := b.ropeWithin()
	return b.op(engine.F32, tx.shape, []*tensor{tx, tpos, freqs}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		x := f32(ctx, tx)
		// memdoorllm [B,H,L,D] is ne (D,L,H,B); rope wants (D,H,L,B). With one
		// token or one head the two are the same memory: a reshape each
		// way, where the permuted copies were four nodes a layer of a
		// decode step.
		swap := func(t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
			if tokens {
				return contig(ctx, t)
			}
			if t.ne[1] == 1 || t.ne[2] == 1 {
				return C.ggml_reshape_4d(ctx, contig(ctx, t), t.ne[0], t.ne[2], t.ne[1], t.ne[3])
			}
			return C.ggml_cont(ctx, C.ggml_permute(ctx, t, 0, 2, 1, 3))
		}
		var fr *C.struct_ggml_tensor
		if freqs != nil {
			fr = f32(ctx, freqs)
		}
		r := ropeOp(ctx, swap(x), tpos.t, fr, C.int(dims), mode, C.float(base), C.float(scale), offs, back)
		return swap(r)
	})
}

// SDPA over [B, H, L, D] with GQA and the causal mask offset by Lk-Lq. On a
// GPU, and a CPU without flash attention: the classic three ops, scores =
// k·q, softmax with the mask and scale, then v·scores, with ggml's head
// broadcasting doing the GQA share. With flash attention (flashOnCPU): ggml's
// fused kernel, which does not hold the Lq×Lk scores of every head.
func (b *Backend) SDPA(q, k, v engine.Tensor, scale float32, causal bool) engine.Tensor {
	return b.sdpa(q, k, v, scale, causal, 0)
}

// SDPAWindow is SDPA, each query reading only the w most recent keys up
// to its own (a sliding window; engine.WindowAttention).
//
// A prompt chunk of L queries is given the last L+w-1 keys, cut at a
// multiple of 256 (engine.WindowFrom), not every key under a mask: 2,559 of
// 30,000 for 512 queries of Muse Glimmer's 2,048 (#556). The mask is as long
// as the keys, so one mask serves every chunk past the window.
func (b *Backend) SDPAWindow(q, k, v engine.Tensor, scale float32, causal bool, w int) engine.Tensor {
	return b.sdpa(q, k, v, scale, causal, w)
}

// tokensFrom is keys or values ne (D, T, H, B) without their first from
// tokens, a view; a value cache kept transposed (AppendValues) stays so.
func tokensFrom(ctx *C.struct_ggml_context, t *C.struct_ggml_tensor, from int) *C.struct_ggml_tensor {
	if from == 0 {
		return t
	}
	n := C.int64_t(from)
	if C.ggml_is_transposed(t) {
		u := C.ggml_permute(ctx, t, 1, 0, 2, 3) // tokens innermost, as stored
		v := C.ggml_view_4d(ctx, u, u.ne[0]-n, u.ne[1], u.ne[2], u.ne[3], u.nb[1], u.nb[2], u.nb[3], C.size_t(from)*u.nb[0])
		return C.ggml_permute(ctx, v, 1, 0, 2, 3)
	}
	return C.ggml_view_4d(ctx, t, t.ne[0], t.ne[1]-n, t.ne[2], t.ne[3], t.nb[1], t.nb[2], t.nb[3], C.size_t(from)*t.nb[1])
}

// flashHeads: ggml-cuda (b13070) has a flash attention kernel for keys d
// wide, values dv, h query heads over kvh, lk keys, with a mask
// (ggml_cuda_get_best_fattn_kernel): the usual widths when the values'
// are the keys'; 512 only with heads grouped and the keys a multiple of
// 256 (Gemma 4's global layers abort on a prompt's otherwise).
func flashHeads(d, dv, h, kvh, lk int) bool {
	switch d {
	case 40, 64, 72, 80, 96, 112, 128, 256:
		return dv == d
	case 512:
		return dv == d && kvh > 0 && h/kvh >= 2 && lk%256 == 0
	}
	return false
}

func (b *Backend) sdpa(q, k, v engine.Tensor, scale float32, causal bool, w int) engine.Tensor {
	tq, tk, tv := as(q), as(k), as(v)
	B, H, Lq := tq.shape[0], tq.shape[1], tq.shape[2]
	Lk := tk.shape[2]
	Dv := tv.shape[3]
	// A prompt chunk reads the caches padded to kvPad tokens, the padding
	// masked: ggml's f16 GEMM (tinyBLAS) takes only aligned sizes, and an
	// exact Lk fell back to one dot product a row (40% of a prefill).
	Lkp := Lk
	if causal && Lq >= 8 && !b.flash {
		if p := tk.paddedLen(); p > Lk && tv.paddedLen() == p {
			Lkp = p
		}
	}
	// The keys before a prompt chunk's windows are not read (SDPAWindow). One
	// query keeps them, masked, as a recorded step reads them.
	cut := 0
	if causal && w > 0 {
		cut = engine.WindowFrom(Lk, Lq+w-1)
	}
	var tmask *tensor
	if Lq == 1 && !causal && !tk.replay && b.padDecode() {
		// Read as a recorded step reads: padded to its bucket, masked.
		if p := tk.replayPad(tv); p > Lk {
			Lkp = p
			tmask = b.maskFor(1, Lk, Lkp, w)
		}
	}
	switch {
	case tk.replay && tv.replay && Lq == 1:
		tmask = b.replayMask(Lk, w)
	case causal:
		tmask = b.maskFor(Lq, Lk-cut, Lkp-cut, w)
	case w > 0 && Lk > w && tmask == nil:
		tmask = b.maskFor(Lq, Lk, Lkp, w)
	}
	shape := []int{B, H, Lq, Dv}
	sk := b.sinks
	if freshFlash && !b.flash && !b.cpu && causal && Lq >= 32 && !tk.kv8() && !tv.kv8() && flashHeads(tk.shape[3], Dv, H, tk.shape[1], Lk) {
		fmask := b.maskFor(Lq, Lk-cut, Lk-cut, w)
		return b.op(engine.F32, shape, withSinks([]*tensor{tq, tk, tv, fmask}, sk), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			kk := C.ggml_cast(ctx, contig(ctx, tokensFrom(ctx, tk.t, cut)), C.GGML_TYPE_F16)
			vv := C.ggml_cast(ctx, contig(ctx, tokensFrom(ctx, tv.t, cut)), C.GGML_TYPE_F16) // a value cache kept transposed, copied back
			mask := C.ggml_cast(ctx, fmask.t, C.GGML_TYPE_F16)
			r := C.ggml_flash_attn_ext(ctx, f32(ctx, tq), kk, vv, mask, C.float(scale), 0, C.float(b.softcap)) // ne (Dv, H, Lq, B)
			C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
			if sk != nil {
				C.ggml_flash_attn_ext_set_sinks(r, sk.t)
			}
			return C.ggml_cont(ctx, C.ggml_permute(ctx, r, 0, 2, 1, 3)) // ne (Dv, Lq, H, B)
		})
	}
	if b.flash {
		return b.op(engine.F32, shape, withSinks([]*tensor{tq, tk, tv, tmask}, sk), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
			kk, vv := tk.t, tv.t
			if tk.dt != engine.F32 && tk.dt != engine.F16 {
				kk = f32(ctx, tk)
			}
			if tv.dt != engine.F32 && tv.dt != engine.F16 {
				vv = f32(ctx, tv)
			}
			kk, vv = tokensFrom(ctx, kk, cut), tokensFrom(ctx, vv, cut)
			var mask *C.struct_ggml_tensor
			if tmask != nil {
				mask = C.ggml_cast(ctx, tmask.t, C.GGML_TYPE_F16)
			}
			r := C.ggml_flash_attn_ext(ctx, f32(ctx, tq), kk, vv, mask, C.float(scale), 0, C.float(b.softcap)) // ne (Dv, H, Lq, B)
			if b.scoresF32 {
				C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
			}
			if sk != nil {
				C.ggml_flash_attn_ext_set_sinks(r, sk.t)
			}
			return C.ggml_cont(ctx, C.ggml_permute(ctx, r, 0, 2, 1, 3)) // ne (Dv, Lq, H, B)
		})
	}
	return b.op(engine.F32, shape, withSinks([]*tensor{tq, tk, tv, tmask}, sk), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		// Keys and values may be f16 (the cache): mul_mat takes an f16
		// first operand against f32 as it is, no cast over the whole cache.
		qq := f32(ctx, tq)
		kk, vv := tk.t, tv.t
		if Lkp > Lk {
			kk = cachePrefix(ctx, tk.grp, padTokens(tk.shape, Lkp))
			vv = cachePrefix(ctx, tv.grp, padTokens(tv.shape, Lkp))
		}
		if tk.dt != engine.F32 && tk.dt != engine.F16 {
			kk = f32(ctx, tk)
		}
		if tv.dt != engine.F32 && tv.dt != engine.F16 {
			vv = f32(ctx, tv)
		}
		kk, vv = tokensFrom(ctx, kk, cut), tokensFrom(ctx, vv, cut)
		var mask *C.struct_ggml_tensor
		if tmask != nil {
			mask = tmask.t
		}
		if Hk := tk.shape[1]; gqaRows && Lq == 1 && Hk > 0 && H%Hk == 0 && H > Hk {
			// One query row: the heads that share a key head are the rows
			// of one matmul against it, as a pool's attention reads them
			// (MEMDOORLLM_GGML_GQA_ROWS=1), so a conversation decoded alone and
			// in a batch take the same kernels.
			rep := H / Hk
			qq = C.ggml_reshape_4d(ctx, contig(ctx, qq), C.int64_t(tq.shape[3]), C.int64_t(rep), C.int64_t(Hk), C.int64_t(B))
			kq := b.scores(C.ggml_mul_mat(ctx, kk, qq)) // ne (Lk, rep, Hk, B)
			if mask != nil {
				mask = C.ggml_repeat_4d(ctx, mask, mask.ne[0], C.int64_t(rep), mask.ne[2], mask.ne[3])
			}
			p := b.softmax(ctx, kq, mask, scale, sk)
			out := C.ggml_mul_mat(ctx, valuesT(ctx, vv, tv.kv8()), p) // ne (Dv, rep, Hk, B)
			return C.ggml_reshape_4d(ctx, out, C.int64_t(Dv), 1, C.int64_t(H), C.int64_t(B))
		}
		kq := b.scores(C.ggml_mul_mat(ctx, kk, qq)) // ne (Lk, Lq, H, B)
		p := b.softmax(ctx, kq, mask, scale, sk)
		// A value cache kept transposed (AppendValues) is read as it is;
		// any other V is copied transposed.
		return C.ggml_mul_mat(ctx, valuesT(ctx, vv, tv.kv8()), p) // ne (Dv, Lq, H, B)
	})
}

// scores has attention's q·k accumulated in f32 when the backend's
// scoresF32 is on (SetScoresF32). At the default precision ggml-cuda adds
// an f16 key cache's dot in f16: past 65,504 an infinity, and the
// softmax's row NaN. Qwen2.5-VL 7B's first token, its keys up to 173 with
// their bias, read so on the first layer (llama.cpp sets it on every
// model's scores, build_attn_mha). Off, Qwen3.5-9B decoded 0.5% faster at
// 1, 8 and 20 streams and kept its bits, so the families keep it off. A key
// cache in another type is cast to f32 or quantized first, where it
// changes nothing; the CPU ignores it.
func (b *Backend) scores(kq *C.struct_ggml_tensor) *C.struct_ggml_tensor {
	if b.scoresF32 {
		C.ggml_prec_set_acc(kq, C.GGML_PREC_F32)
	}
	return kq
}

// softmax is the attention's probabilities from its scores kq: softmax(kq·
// scale + mask), the scaled scores capped first, c·tanh(s/c), when the
// model caps them (softcap).
//
// sk, f32 [H], adds a sink logit a query head (SetSinks): ggml takes a
// row's sink by the scores' third axis, so scores laid out (Lk, rep, Hk, B),
// a key head's rep query heads as rows of one query (the GQA rows), are read
// as (Lk, 1, rep·Hk, B), head hk·rep+r, for it, then laid back out.
func (b *Backend) softmax(ctx *C.struct_ggml_context, kq, mask *C.struct_ggml_tensor, scale float32, sk *tensor) *C.struct_ggml_tensor {
	var ne [4]C.int64_t
	folded := false
	if sk != nil {
		H := C.int64_t(numel(sk.shape))
		ne = [4]C.int64_t{kq.ne[0], kq.ne[1], kq.ne[2], kq.ne[3]}
		switch {
		case kq.ne[2] == H:
		case kq.ne[1]*kq.ne[2] == H:
			kq = C.ggml_reshape_4d(ctx, contig(ctx, kq), ne[0], 1, H, ne[3])
			folded = true
		default:
			panic(fmt.Sprintf("ggml: %d attention sinks for scores ne %v", H, ne))
		}
	}
	var p *C.struct_ggml_tensor
	if c := b.softcap; c > 0 {
		kq = C.ggml_tanh(ctx, C.ggml_scale(ctx, kq, C.float(scale/c)))
		p = C.ggml_soft_max_ext(ctx, kq, mask, C.float(c), 0)
	} else {
		p = C.ggml_soft_max_ext(ctx, kq, mask, C.float(scale), 0)
	}
	if sk != nil {
		C.ggml_soft_max_add_sinks(p, sk.t)
	}
	if folded {
		p = C.ggml_reshape_4d(ctx, p, ne[0], ne[1], ne[2], ne[3])
	}
	return p
}

// withSinks is an op's inputs with its sinks, when it has them.
func withSinks(in []*tensor, sk *tensor) []*tensor {
	if sk != nil {
		in = append(in, sk)
	}
	return in
}

// SetSinks sets the sink logits, f32 [H], of the attention ops built
// after it, nil for none (engine.Sinks): each head's softmax over its keys
// and one more logit, whose share is dropped (gpt-oss).
func (b *Backend) SetSinks(s engine.Tensor) {
	if s == nil {
		b.sinks = nil
		return
	}
	b.sinks = as(s)
}

var _ engine.Sinks = (*Backend)(nil)

// LinearW is x @ wᵀ for a dense weight w [out, in] (engine.DenseLinear):
// ggml_mul_mat reads it as it lies, in its own type.
func (b *Backend) LinearW(x, w engine.Tensor) engine.Tensor {
	tx, tw := as(x), as(w)
	shape := append(append([]int(nil), tx.shape[:len(tx.shape)-1]...), tw.shape[0])
	return b.op(engine.F32, shape, []*tensor{tx, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_mul_mat(ctx, tw.t, contig(ctx, f32(ctx, tx)))
	})
}

var _ engine.DenseLinear = (*Backend)(nil)

// groupLinear (MEMDOORLLM_GGML_GROUP_LINEAR=0 turns it off) takes a
// projection in groups as one ggml_mul_mat over the groups. DeepSeek V4.1
// Flash's attention output as 8 projections and the 7 concats that joined
// them was ~23 kernels a layer, 40 layers a step (2027-01-01).
func groupLinear() bool { return envvar.Getenv("MEMDOORLLM_GGML_GROUP_LINEAR") != "0" }

// LinearGroups is engine.GroupedLinear's projection: the weight read as
// [in, out, groups] where it lies, the rows' groups as its batches.
func (b *Backend) LinearGroups(x, w engine.Tensor, groups int) engine.Tensor {
	tx, tw := as(x), as(w)
	nd := len(tx.shape)
	if !groupLinear() || groups < 1 || nd > 4 || len(tw.shape) != 2 || tw.shape[0]%groups != 0 || tx.shape[nd-1] != groups*tw.shape[1] {
		return nil
	}
	in, out, rows := tw.shape[1], tw.shape[0]/groups, rowsOf(tx.shape)
	shape := append(append([]int(nil), tx.shape[:nd-1]...), groups*out)
	return b.op(engine.F32, shape, []*tensor{tx, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		w3 := C.ggml_reshape_3d(ctx, tw.t, C.int64_t(in), C.int64_t(out), C.int64_t(groups))
		x3 := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(in), C.int64_t(groups), C.int64_t(rows))
		y := C.ggml_mul_mat(ctx, w3, C.ggml_cont(ctx, C.ggml_permute(ctx, x3, 0, 2, 1, 3))) // [out, rows, groups]
		y = C.ggml_cont_2d(ctx, C.ggml_permute(ctx, y, 0, 2, 1, 3), C.int64_t(out*groups), C.int64_t(rows))
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, y, m[0], m[1], m[2], m[3])
	})
}

var _ engine.GroupedLinear = (*Backend)(nil)

// SwiGLUClamped is gpt-oss's SwiGLU (engine.ClampedSwiGLU), one op.
func (b *Backend) SwiGLUClamped(gate, up engine.Tensor, alpha, limit float32) engine.Tensor {
	return b.binary(gate, up, func(ctx *C.struct_ggml_context, x, y *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_swiglu_oai(ctx, contig(ctx, x), contig(ctx, y), C.float(alpha), C.float(limit))
	}, false)
}

var _ engine.ClampedSwiGLU = (*Backend)(nil)

// SwiGLUClamp is DeepSeek V4's clamped SwiGLU (engine.SwiGLUClamper), one
// op: as three minimums of two subtractions and a relu each, two scales, a
// SiLU and a product it was 13 kernels an expert layer.
// MEMDOORLLM_GGML_SWIGLU_CLAMP=0 builds it from those.
func (b *Backend) SwiGLUClamp(gate, up engine.Tensor, limit float32) engine.Tensor {
	if envvar.Getenv("MEMDOORLLM_GGML_SWIGLU_CLAMP") == "0" || !slices.Equal(as(gate).shape, as(up).shape) {
		return nil
	}
	return b.binary(gate, up, func(ctx *C.struct_ggml_context, x, y *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		return C.ggml_swiglu_clamp(ctx, contig(ctx, x), contig(ctx, y), C.float(limit))
	}, false)
}

var _ engine.SwiGLUClamper = (*Backend)(nil)

// SetAttnSoftcap caps the attention's scores at c (c·tanh(s/c), Gemma 2's
// attn_logit_softcapping) in every attention after it, 0 for none.
func (b *Backend) SetAttnSoftcap(c float32) { b.softcap = c }

// SetAccF32 sets whether every product of an f16 matrix (a cache's keys
// by the queries, its values by the softmax) is accumulated in f32, as
// llama.cpp asks of its attention (build_attn_mha). At the default
// precision ggml-cuda adds such a product in f16 where the device's f16 is
// fast, and gives it f16's 11 bits: on Blackwell, where its vector kernel
// takes up to 8 columns, a token's attention was 1e-4 off a layer and
// DeepSeek V4.1's tiny models' logits 0.01 to 0.04 from the host pass
// (an RTX 5090, 2027-01-01; 0.0124 -> 0.0014 for the one product a lone
// token reads). The CPU ignores it. MEMDOORLLM_GGML_ACC_F32=1 or 0 sets it
// for every model instead.
func (b *Backend) SetAccF32(on bool) {
	switch envvar.Getenv("MEMDOORLLM_GGML_ACC_F32") {
	case "1":
		on = true
	case "0":
		on = false
	}
	b.accF32 = on
}

// SetScoresF32 sets whether attention's q·k is accumulated in f32
// (scores): on for a model with no family, as the engine opens one.
// MEMDOORLLM_GGML_SCORES_F32=1 or 0 sets it for every model instead.
func (b *Backend) SetScoresF32(on bool) {
	switch envvar.Getenv("MEMDOORLLM_GGML_SCORES_F32") {
	case "1":
		on = true
	case "0":
		on = false
	}
	b.scoresF32 = on
}

// freshFlash is MEMDOORLLM_GGML_FLASH_PROMPT=1: a prompt chunk on a GPU attends
// over the cache and its own keys and values with ggml's flash attention
// kernel, not the three ops, the value cache copied back from its
// transposed layout for the kernel: on an RTX 5090 a 1,113-token prompt of
// the 27B spent ~14 ms in its attention's softmax, converts and GEMMs where
// vLLM's flash attention took 2.5 (r69). Decode steps are as before. On by
// default for the Qwen3.5 family on CUDA (memdoorllm.defaultFastPaths).
var freshFlash = envvar.Getenv("MEMDOORLLM_GGML_FLASH_PROMPT") == "1"

// SetFreshFlash sets MEMDOORLLM_GGML_FLASH_PROMPT for the graphs built from now
// on and returns the value it replaces: for tests and measurements.
func SetFreshFlash(on bool) bool {
	old := freshFlash
	freshFlash = on
	return old
}

// SDPAMasked is a prompt chunk's attention under the mask an indexer made
// (engine.MaskedAttention), by ggml's flash attention kernel on a GPU with
// MEMDOORLLM_GGML_FLASH_PROMPT: the scores are never held. Computed as
// three ops, a chunk past Qwen4's budget of 2,048 keys held its scores,
// [T, L, heads] in f32: a 256-token chunk at 26k tokens asked for 35 GB of
// nodes and found no room on a 24 GB card, and a 32k prompt read in 31.9 s
// where llama.cpp took 11.4 (RTX 3090, finding 443). keep is passed on
// with MEMDOORLLM_GGML_PROMPT_SPARSE.
func (b *Backend) SDPAMasked(q, k, v engine.Tensor, scale float32, mask engine.Tensor, keep int) (engine.Tensor, bool) {
	return b.sdpaMaskedLaid(q, k, v, scale, mask, keep, false)
}

// SDPAMaskedTokens is SDPAMasked with the queries and the result laid out
// [1, L, H, D] (engine.TokenLayout): the kernel reads the queries through
// a view and its result is in that layout already.
func (b *Backend) SDPAMaskedTokens(q, k, v engine.Tensor, scale float32, mask engine.Tensor, keep int) (engine.Tensor, bool) {
	return b.sdpaMaskedLaid(q, k, v, scale, mask, keep, true)
}

var _ engine.TokenLayout = (*Backend)(nil)

func (b *Backend) sdpaMaskedLaid(q, k, v engine.Tensor, scale float32, mask engine.Tensor, keep int, tokens bool) (engine.Tensor, bool) {
	tq, tk, tv := as(q), as(k), as(v)
	H, Lq, Dv := tq.shape[1], tq.shape[2], tv.shape[3]
	if tokens {
		H, Lq = Lq, H
	}
	if tq.shape[0] != 1 || tk.kv8() || tv.kv8() || Dv != tk.shape[3] || !b.CanSDPAMasked(H, tk.shape[1], Lq, tk.shape[2], Dv) {
		return nil, false
	}
	if ps := as(mask).picked; ps != nil && b.sinks == nil && !tokens && b.JITAvailable() {
		if out := b.sdpaPicked(q, k, v, scale, ps); out != nil {
			return out, true
		}
	}
	if !promptSparse && !tokens {
		keep = 0
	}
	return b.sdpaMasked(q, k, v, scale, mask, keep, tokens), true
}

// IndexScores is engine.IndexScorer by ggml's lightning indexer: the
// scores a head, [n, IH·L] in f32, are never held. As a matmul, a relu
// and a product they were three nodes of 2.3 GB for a 2,048-token chunk
// over 9,216 rows of DeepSeek V4.1 Flash, and a 26k prompt found no room
// beside the weights on two 96 GB cards (2027-01-01).
func (b *Backend) IndexScores(q, k, w engine.Tensor) (engine.Tensor, bool) {
	if !b.cpu && !b.IsCUDA() {
		return nil, false // Metal has no kernel for it
	}
	tq, tk, tw := as(q), as(k), as(w)
	L, IH, D, n := tq.shape[0], tq.shape[1], tq.shape[2], tk.shape[0]
	if !b.CanIndexScores(IH, D) {
		return nil, false
	}
	return b.op(engine.F32, []int{L, n}, []*tensor{tq, tk, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		qq := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tq)), C.int64_t(D), C.int64_t(IH), C.int64_t(L))
		kk := C.ggml_reshape_3d(ctx, contig(ctx, tk.t), C.int64_t(D), 1, C.int64_t(n))
		ww := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tw)), C.int64_t(IH), C.int64_t(L))
		// The op's mask: none here, the rows not yet made are masked by
		// the pick (PickBlocks).
		m := C.ggml_fill(ctx, C.ggml_new_tensor_2d(ctx, C.GGML_TYPE_F16, C.int64_t(n), C.int64_t(L)), 0)
		return C.ggml_reshape_2d(ctx, C.ggml_lightning_indexer(ctx, qq, kk, ww, m), C.int64_t(n), C.int64_t(L))
	}), true
}

var _ engine.IndexScorer = (*Backend)(nil)

// CanIndexScores is engine.IndexScoresFor. ggml-cuda's kernel takes
// queries of 128 values in 4, 16, 32 or 64 heads
// (ggml_cuda_lightning_indexer_supported) and aborts on another shape: a
// tiny model's 12 values in 2 heads ended its tests on a GPU (two RTX PRO
// 6000, 2027-01-01, finding 492). Those take the three ops.
func (b *Backend) CanIndexScores(heads, dim int) bool {
	if b.cpu {
		return true
	}
	return b.IsCUDA() && dim == 128 && (heads == 4 || heads == 16 || heads == 32 || heads == 64)
}

var _ engine.IndexScoresFor = (*Backend)(nil)

// CanSDPAMasked reports whether SDPAMasked has an op for these shapes
// (engine.MaskedAttentionFor), keys and values both d wide.
func (b *Backend) CanSDPAMasked(H, kvh, L, T, d int) bool {
	return freshFlash && !b.flash && !b.cpu && L >= 32 && flashHeads(d, d, H, kvh, T)
}

// promptSparse (MEMDOORLLM_GGML_PROMPT_SPARSE=1): SDPAMasked tells the
// flash kernel the most keys a query keeps (ggml_flash_attn_ext_set_n_kv_max),
// and ggml-cuda reads only those where it judges it pays (fattn.cu: past
// twice a tile's keys). Lists of each 8 queries' keys made in the graph
// (ggml_flash_attn_ext_rows, as llama.cpp's QSA) were slower: a 32k
// prompt's first token 12.9 -> 15.0 s on an RTX 3090 (2026-12-22).
var promptSparse = envvar.Getenv("MEMDOORLLM_GGML_PROMPT_SPARSE") == "1"

// sdpaMasked is SDPAMasked's op, keep > 0 the most keys a query reads.
func (b *Backend) sdpaMasked(q, k, v engine.Tensor, scale float32, mask engine.Tensor, keep int, tokens bool) engine.Tensor {
	tq, tk, tv, tm := as(q), as(k), as(v), as(mask)
	H, Lq, Dv := tq.shape[1], tq.shape[2], tv.shape[3]
	shape := []int{1, H, Lq, Dv}
	if tokens {
		H, Lq = Lq, H
		shape = []int{1, Lq, H, Dv}
	}
	// The layer's sinks (SetSinks), as llama.cpp gives them to the kernel.
	sk := b.sinks
	// f16 as the kernel reads it: keys and values that are, are read
	// where they lie (AGENTS.md rule 22).
	half := func(ctx *C.struct_ggml_context, t *C.struct_ggml_tensor) *C.struct_ggml_tensor {
		if t = contig(ctx, t); t._type == C.GGML_TYPE_F16 {
			return t
		}
		return C.ggml_cast(ctx, t, C.GGML_TYPE_F16)
	}
	return b.op(engine.F32, shape, withSinks([]*tensor{tq, tk, tv, tm}, sk), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		kk := half(ctx, tk.t)
		vv := kk
		if tv.t != tk.t {
			vv = half(ctx, tv.t) // a value cache kept transposed, copied back
		}
		m := C.ggml_cast(ctx, contig(ctx, tm.t), C.GGML_TYPE_F16)
		qq := f32(ctx, tq)
		if tokens {
			qq = C.ggml_permute(ctx, qq, 0, 2, 1, 3) // ne (D, Lq, H, 1), a view, as llama.cpp gives it
		}
		r := C.ggml_flash_attn_ext(ctx, qq, kk, vv, m, C.float(scale), 0, C.float(b.softcap)) // ne (Dv, H, Lq, 1)
		C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
		if sk != nil {
			C.ggml_flash_attn_ext_set_sinks(r, sk.t)
		}
		if keep > 0 {
			C.ggml_flash_attn_ext_set_n_kv_max(r, C.int32_t(keep))
		}
		if tokens {
			return r // [1, Lq, H, Dv] as it is
		}
		return C.ggml_cont(ctx, C.ggml_permute(ctx, r, 0, 2, 1, 3)) // ne (Dv, Lq, H, 1)
	})
}

var _ engine.MaskedAttention = (*Backend)(nil)

// CanSDPAStep reports whether SDPAStep has an op for H heads d wide over N
// gathered keys (engine.StepAttention).
func (b *Backend) CanSDPAStep(H, N, d int) bool {
	return freshFlash && !b.flash && !b.cpu && flashHeads(d, d, H, 1, N)
}

// SDPAStep is a decode step's attention over each row's gathered keys as
// one flash attention with the layer's sinks (engine.StepAttention), a
// row a stream of the op, as llama.cpp's step is one fused node a layer
// (build_attn_mha): q [1, H, B, d] read as it lies, keys [B, N, d], mask
// [B, N] -> [B, 1, H, d]. As a product, a sink joined, a softmax and a
// product it was 16 kernels a layer of DeepSeek V4.1 Flash's step.
func (b *Backend) SDPAStep(q, keys engine.Tensor, scale float32, mask engine.Tensor) engine.Tensor {
	tq, tk, tm := as(q), as(keys), as(mask)
	H, B, D, N := tq.shape[1], tq.shape[2], tq.shape[3], tk.shape[1]
	sk := b.sinks
	return b.op(engine.F32, []int{B, 1, H, D}, withSinks([]*tensor{tq, tk, tm}, sk), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		kk := contig(ctx, tk.t)
		if kk._type != C.GGML_TYPE_F16 {
			kk = C.ggml_cast(ctx, kk, C.GGML_TYPE_F16)
		}
		kk = C.ggml_reshape_4d(ctx, kk, C.int64_t(D), C.int64_t(N), 1, C.int64_t(B))
		m := C.ggml_reshape_4d(ctx, C.ggml_cast(ctx, contig(ctx, tm.t), C.GGML_TYPE_F16), C.int64_t(N), 1, 1, C.int64_t(B))
		qq := C.ggml_permute(ctx, f32(ctx, tq), 0, 3, 2, 1)                                   // ne (D, 1, H, B), a view
		r := C.ggml_flash_attn_ext(ctx, qq, kk, kk, m, C.float(scale), 0, C.float(b.softcap)) // ne (D, H, 1, B)
		C.ggml_prec_set_acc(r, C.GGML_PREC_F32)
		if sk != nil {
			C.ggml_flash_attn_ext_set_sinks(r, sk.t)
		}
		return r
	})
}

var _ engine.StepAttention = (*Backend)(nil)

// SDPARows is one decode step's attention for B conversations in one op
// (engine.RowAttention): row j of q [B, H, 1, D] over its own cache's keys
// and values ks[j], vs[j] [1, Hk, Lj, D], as SDPA's three ops read them
// (k·q, softmax with the scale, then v·scores, the value cache read
// transposed in place) -> [B, H, 1, Dv].
func (b *Backend) SDPARows(q engine.Tensor, ks, vs []engine.Tensor, scale float32) engine.Tensor {
	return b.sdpaRows(q, ks, vs, scale, 0)
}

// SDPARowsWindow is SDPARows, each row reading only its w most recent
// keys (a sliding window; engine.WindowAttention).
func (b *Backend) SDPARowsWindow(q engine.Tensor, ks, vs []engine.Tensor, scale float32, w int) engine.Tensor {
	return b.sdpaRows(q, ks, vs, scale, w)
}

func (b *Backend) sdpaRows(q engine.Tensor, ks, vs []engine.Tensor, scale float32, w int) engine.Tensor {
	tq := as(q)
	B, H, D := tq.shape[0], tq.shape[1], tq.shape[3]
	Dv := as(vs[0]).shape[3]
	inputs := []*tensor{tq}
	for j := range ks {
		inputs = append(inputs, as(ks[j]), as(vs[j]))
	}
	// A recorded batched step reads each row's caches padded to its bucket,
	// the tokens past the row's position masked by an input.
	masks := make([]*tensor, B)
	b.mu.Lock()
	rs := b.rec0
	b.mu.Unlock()
	if rs != nil {
		if rs.offs == nil || len(rs.offs) != B {
			rs.spoil("attention over several caches")
		} else {
			for j := range ks {
				if tk, tv := as(ks[j]), as(vs[j]); tk.replay && tv.replay {
					masks[j] = b.here(b.replayMaskRow(j, tk.shape[2], w))
					inputs = append(inputs, masks[j])
				}
			}
		}
	}
	for j := range ks {
		// Unrecorded, a row past its window masks its oldest keys.
		if n := as(ks[j]).shape[2]; masks[j] == nil && w > 0 && n > w {
			masks[j] = b.maskFor(1, n, n, w)
			inputs = append(inputs, masks[j])
		}
	}
	sk := b.sinks
	return b.op(engine.F32, []int{B, H, 1, Dv}, withSinks(inputs, sk), func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		qq := C.ggml_cont(ctx, f32(ctx, tq)) // ne (D, 1, H, B)
		var out *C.struct_ggml_tensor
		for j := 0; j < B; j++ {
			qj := C.ggml_view_4d(ctx, qq, C.int64_t(D), 1, C.int64_t(H), 1, qq.nb[1], qq.nb[2], qq.nb[3], C.size_t(j)*qq.nb[3])
			tk, tv := as(ks[j]), as(vs[j])
			kk, vv := tk.t, tv.t
			if tk.dt != engine.F32 && tk.dt != engine.F16 {
				kk = f32(ctx, tk)
			}
			if tv.dt != engine.F32 && tv.dt != engine.F16 {
				vv = f32(ctx, tv)
			}
			kq := b.scores(C.ggml_mul_mat(ctx, kk, qj)) // ne (Lj, 1, H, 1)
			var mask *C.struct_ggml_tensor
			if masks[j] != nil {
				mask = masks[j].t
			}
			p := b.softmax(ctx, kq, mask, scale, sk)
			o := C.ggml_mul_mat(ctx, valuesT(ctx, vv, tv.kv8()), p) // ne (Dv, 1, H, 1)
			if out == nil {
				out = o
			} else {
				out = C.ggml_concat(ctx, out, o, 3)
			}
		}
		return out // ne (Dv, 1, H, B)
	})
}

// positionsFor is the pinned I32 vector offset..offset+L, made once per
// (offset, L): every layer of a step asks for the same one.
func (b *Backend) positionsFor(offset, L int) *tensor {
	b.mu.Lock()
	t, ok := b.positions[[2]int{offset, L}]
	b.mu.Unlock()
	if ok {
		return t
	}
	pos := make([]int32, L)
	for i := range pos {
		pos[i] = int32(offset + i)
	}
	t = b.kept(as(b.FromInt32(pos, L))) // the backend's, not a recorded step's (finding 399)
	b.mu.Lock()
	if len(b.positions) > 64 { // a decode step moves on: let the old ones go
		b.flushHeld()
		for _, old := range b.positions {
			old.free()
		}
		b.positions = map[[2]int]*tensor{}
	}
	b.positions[[2]int{offset, L}] = t
	b.mu.Unlock()
	return t
}

// maskFor is the pinned causal mask [Lq, Lkp] (0 kept, -inf above the
// diagonal offset by Lk-Lq, and on the padding past Lk), made once per
// shape; with w, a sliding window, -inf also on the keys w or more before
// each query's own.
func (b *Backend) maskFor(Lq, Lk, Lkp, w int) *tensor {
	key := [4]int{Lq, Lk, Lkp, w}
	b.mu.Lock()
	t, ok := b.masks[key]
	b.mu.Unlock()
	if ok {
		return t
	}
	m := make([]float32, Lkp*Lq)
	for i := 0; i < Lq; i++ {
		for j := 0; j < Lkp; j++ {
			if j > i+(Lk-Lq) || j >= Lk || w > 0 && j <= i+(Lk-Lq)-w {
				m[i*Lkp+j] = float32(math.Inf(-1))
			}
		}
	}
	t = b.kept(as(b.FromFloats(m, Lq, Lkp))) // the backend's, not a recorded step's (finding 399)
	b.mu.Lock()
	b.masksMade += int64(4 * Lq * Lkp)
	if len(b.masks) > 64 {
		b.flushHeld()
		for _, old := range b.masks {
			old.free()
		}
		b.masks = map[[4]int]*tensor{}
	}
	b.masks[key] = t
	b.mu.Unlock()
	return t
}

// masksKept is the bytes of prompts' masks kept from one Sweep to the next,
// for a prompt of the same length.
const masksKept = 64 << 20

// dropMasks frees the prompts' masks past masksKept, once nothing pending
// reads them. A long prompt makes one or two a chunk, each for its own count
// of keys, and none is asked for again: a prompt of 30,000 tokens in chunks
// of 256 kept the last 64, 1.1 to 1.5 GiB on an RTX 3090 beside a store of
// cells sized to leave 412 MiB (Muse Glimmer 30B, #552). Called with b.mu
// held, after a flush.
func (b *Backend) dropMasks() {
	b.masksMade = 0
	drop := func(masks map[[4]int]*tensor) {
		n := 0
		for k := range masks {
			if k[0] > 1 {
				n += 4 * k[0] * k[2]
			}
		}
		if n <= masksKept {
			return
		}
		for k, t := range masks {
			if k[0] > 1 { // a decode step's stay, a recorded one may read them
				t.pin = false
				t.free()
				delete(masks, k)
			}
		}
	}
	drop(b.masks)
	for i := range b.devs {
		drop(b.devs[i].masks) // the current device's is b.masks
	}
}

// ---- affine 4-bit weights ----

// Dequantize reconstructs the float weight from MLX's (packed words,
// scales, biases): value = q*scale + bias per group. Host-side, as the CPU
// backend does; the matmul path never needs it.
func (b *Backend) Dequantize(w, scales, biases engine.Tensor, groupSize, bits int) engine.Tensor {
	tw := as(w)
	if gw, gs, gb := tw.gather, as(scales).gather, as(biases).gather; gw != nil && gs != nil && gb != nil && gw.ids == gs.ids && gs.ids == gb.ids {
		// Rows of the embedding at known ids: read from the weight, with
		// no readback of the graph (a flush in every decode step).
		shape := append([]int(nil), tw.shape...)
		shape[len(shape)-1] = tw.shape[len(shape)-1] * 32 / bits
		out := as(b.FromFloats(dequantRows(gw.src, gs.src, gb.src, gw.ids.host, groupSize, bits), shape...))
		b.recordEmbed(out, gw, gs, gb, groupSize, bits)
		return out
	}
	words := b.Ints(w)
	sc, bi := b.Floats(scales), b.Floats(biases)
	valsPerWord := 32 / bits
	mask := uint32((1 << bits) - 1)
	P := tw.shape[len(tw.shape)-1]
	in := P * valsPerWord
	G := as(scales).shape[len(as(scales).shape)-1]
	rows := numel(tw.shape) / P
	out := make([]float32, rows*in)
	for r := 0; r < rows; r++ {
		for j := 0; j < in; j++ {
			q := (uint32(words[r*P+j/valsPerWord]) >> uint((j%valsPerWord)*bits)) & mask
			g := j / groupSize
			out[r*in+j] = float32(q)*sc[r*G+g] + bi[r*G+g]
		}
	}
	shape := append([]int(nil), tw.shape...)
	shape[len(shape)-1] = in
	return b.FromFloats(out, shape...)
}

// embedRowsWanted (MEMDOORLLM_GGML_EMBED_ROWS=1) looks tokens up in the
// embedding on the device, as llama.cpp does: ggml_get_rows on the table's
// Q4_1 repack (the same d*q + m, the same bits), a prompt's rows and a
// recorded step's alike (the step's ids are its input). Before, each
// token's row was read to the host, three reads a token, dequantized there
// and sent back: 1,118 tokens of the 27B, 46 ms of the forward's 53 (r77).
// The packed table is freed once the repack holds it: the 27B's output
// head is its own weight, so its embedding is the repack alone; a tied
// one's repack is the output head's.
var embedRowsWanted = envvar.Getenv("MEMDOORLLM_GGML_EMBED_ROWS") == "1"

// SetEmbedRows sets MEMDOORLLM_GGML_EMBED_ROWS and returns the value it replaces.
func SetEmbedRows(on bool) bool {
	old := embedRowsWanted
	embedRowsWanted = on
	return old
}

// EmbedRows is the embedding's rows at ids gathered on the device from its
// repack (engine.EmbedRower), nil where the host path stays: the flag off,
// the CPU, a table not 4-bit in groups of 32. A table whose packed form was
// freed takes this path whatever the flag.
func (b *Backend) EmbedRows(w, scales, biases, ids engine.Tensor, groupSize, bits int) engine.Tensor {
	tw, ts, tb, ti := as(w), as(scales), as(biases), as(ids)
	if !tw.dropped && (!embedRowsWanted || b.cpu || bits != 4 || groupSize%32 != 0 || len(tw.shape) != 2) {
		return nil
	}
	q := tw.q4
	if q == nil {
		q = b.q4_1(tw, ts, tb, groupSize, bits)
	}
	if q == nil || len(q.shape) != 2 {
		return nil
	}
	if !check {
		b.dropTable(tw, ts, tb)
	}
	n := numel(ti.shape)
	return b.op(engine.F32, []int{n, q.shape[1]}, []*tensor{q, ti}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_get_rows(ctx, q.t, C.ggml_reshape_1d(ctx, ti.t, C.int64_t(n)))
	})
}

// dropTable frees an embedding's packed words, scales and zero points once
// its repack holds it and its rows are read from the repack (EmbedRows).
func (b *Backend) dropTable(tw, ts, tb *tensor) {
	for _, t := range []*tensor{tw, ts, tb} {
		t.gathered = false
	}
	b.dropPacked(tw, ts, tb)
}

// rangeCheck (under MEMDOORLLM_GGML_CHECK) reports affine parameters f16 cannot
// hold: a NaN, an infinity, or a magnitude past 65504 becomes Inf in a
// Q4_1 block and NaN in the matmul.
func rangeCheck(what string, shape []int, vals []float32) {
	bad, maxAbs := 0, 0.0
	for _, v := range vals {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) || math.Abs(f) > 65504 {
			bad++
		}
		if a := math.Abs(f); a > maxAbs && !math.IsInf(f, 0) && !math.IsNaN(f) {
			maxAbs = a
		}
	}
	fmt.Fprintf(os.Stderr, "ggml check: %s of %v: %d of %d outside f16, max |v| %.4g\n", what, shape, bad, len(vals), maxAbs)
}

// packed is the device form of an affine weight, chosen once at its first
// use: on the CPU Q4_K in the repack buffer (q4K), elsewhere Q4_1 (the same
// 4-bit affine blocks, ggml's quantized kernels), unless
// the input that meets it carries values past q8Threshold, in which case
// Q8_0. ggml's Q4_1 kernels quantize the activations to q8_1 blocks whose
// scale and block sum are f16, and a block holding a value past about
// 2,000 overflows the sum: NaN in the output. Qwen3's attention outputs
// have such channels (the 30B MoE answered NaN logits on the L4, hidden by
// argmax, exposed by sampling), so the projections that take them go to
// Q8_0, whose kernel has no block sum, at twice the bytes for those weights
// alone. Scaling the activations instead was tried and is wrong: dividing
// by 128 pushes small blocks' scales under f16's normal range.
func (b *Backend) packed(x, tw, ts, tb *tensor, groupSize, bits int) *tensor {
	if tw.q4 != nil {
		return tw.q4
	}
	if bits == 4 && groupSize%32 == 0 {
		maxAbs := float32(0)
		for _, v := range b.Floats(x) {
			if v < 0 {
				v = -v
			}
			if v > maxAbs {
				maxAbs = v
			}
		}
		if maxAbs > q8Threshold || forceQ8 {
			if check || trace {
				fmt.Fprintf(os.Stderr, "ggml: weight %v kept as Q8_0 (its input reaches %.4g)\n", tw.shape, maxAbs)
			}
			return b.q8_0(tw, ts, tb, groupSize, bits)
		}
	}
	if q := b.q4K(tw, ts, tb, groupSize, bits); q != nil {
		return q
	}
	return b.q4_1(tw, ts, tb, groupSize, bits)
}

// q41Codes writes a Q4_1 block's 16 bytes of codes from its four words,
// eight 4-bit codes each (element j at bits 4*(j%8) of word j/8): byte i
// holds element i in its low nibble and element i+16 in its high one. A
// word's nibbles spread one to a byte by shifts and masks; one code at a
// time, the repack of Qwen4-35B took 147 s of CPU at its first forward
// (finding 418).
func q41Codes(dst []byte, w0, w1, w2, w3 uint32) {
	binary.LittleEndian.PutUint64(dst, spreadNibbles(w0)|spreadNibbles(w2)<<4)
	binary.LittleEndian.PutUint64(dst[8:], spreadNibbles(w1)|spreadNibbles(w3)<<4)
}

// spreadNibbles puts w's nibble k in the low half of byte k.
func spreadNibbles(w uint32) uint64 {
	x := uint64(w)
	x = (x | x<<16) & 0x0000FFFF0000FFFF
	x = (x | x<<8) & 0x00FF00FF00FF00FF
	return (x | x<<4) & 0x0F0F0F0F0F0F0F0F
}

// q8Threshold is the input magnitude past which a weight is kept as Q8_0:
// half of where the q8_1 block sum overflows, with room for later tokens.
// MEMDOORLLM_GGML_Q8=1 keeps every dense weight as Q8_0 (for measuring).
const q8Threshold = 1024

var forceQ8 = envvar.Getenv("MEMDOORLLM_GGML_Q8") == "1"

// q8_0 repacks an affine 4-bit weight into ggml's Q8_0 (blocks of 32: f16
// scale d, 32 int8): each value q*scale+bias rounded to d = max|v|/127,
// a sixteenth of a 4-bit step at most. Built once, pinned; the words go.
func (b *Backend) q8_0(tw, ts, tb *tensor, groupSize, bits int) *tensor {
	words := b.Ints(tw)
	sc, bi := b.Floats(ts), b.Floats(tb)
	valsPerWord := 32 / bits
	mask := uint32((1 << bits) - 1)
	P := tw.shape[len(tw.shape)-1]
	in := P * valsPerWord
	G := ts.shape[len(ts.shape)-1]
	rows := numel(tw.shape) / P
	const blk = 34 // sizeof(block_q8_0): 2+32
	raw := make([]byte, rows*(in/32)*blk)
	var wg sync.WaitGroup
	workers := runtime.NumCPU()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			vals := make([]float32, 32)
			for r := w; r < rows; r += workers {
				for blkIdx := 0; blkIdx < in/32; blkIdx++ {
					amax := float32(0)
					for j := 0; j < 32; j++ {
						e := blkIdx*32 + j
						q := (uint32(words[r*P+e/valsPerWord]) >> uint((e%valsPerWord)*bits)) & mask
						g := e / groupSize
						v := float32(q)*sc[r*G+g] + bi[r*G+g]
						vals[j] = v
						if v < 0 {
							v = -v
						}
						if v > amax {
							amax = v
						}
					}
					d := amax / 127
					o := (r*(in/32) + blkIdx) * blk
					binary.LittleEndian.PutUint16(raw[o:], f32tof16(d))
					for j, v := range vals {
						qv := 0
						if d > 0 {
							qv = int(math.Round(float64(v / d)))
						}
						raw[o+2+j] = byte(int8(qv))
					}
				}
			}
		}(w)
	}
	wg.Wait()
	shape := append([]int(nil), tw.shape...)
	shape[len(shape)-1] = in
	ctx := newCtx(ctxMem)
	n := ne(shape)
	t := C.memdoorllm_new(ctx, C.GGML_TYPE_Q8_0, n[0], n[1], n[2], n[3])
	buf := C.ggml_backend_alloc_ctx_tensors(ctx, b.be)
	b.noteBuf(buf, heldWeights)
	logAlloc("Q8_0 weight", C.ggml_nbytes(t), shape)
	settle()
	C.ggml_backend_tensor_set(t, unsafe.Pointer(&raw[0]), 0, C.size_t(len(raw)))
	q := &tensor{t: t, ctx: ctx, buf: buf, shape: shape, dt: engine.F16, pin: true}
	tw.q4 = q
	q.loaded = q.loaded || tw.loaded || tw.ofLoaded // made of the weight, as it is
	b.dropPacked(tw, ts, tb)
	return q
}

// q4_1 repacks a 4-bit, group-64-or-32 affine weight [out, in] into ggml's
// Q4_1 (blocks of 32: f16 scale d, f16 min m, 16 bytes of nibbles, element
// j in the low nibble of byte j for j<16 and the high nibble of byte j-16
// after), which is the same formula: d*q + m. Built once per weight.
func (b *Backend) q4_1(tw, ts, tb *tensor, groupSize, bits int) *tensor {
	if tw.q4 != nil {
		return tw.q4
	}
	if bits != 4 || groupSize%32 != 0 {
		return b.deviceF16(tw, ts, tb, groupSize, bits)
	}
	words := b.Ints(tw)
	sc, bi := b.Floats(ts), b.Floats(tb)
	if check {
		rangeCheck("scales", tw.shape, sc)
		rangeCheck("biases", tw.shape, bi)
	}
	P := tw.shape[len(tw.shape)-1]
	in := P * 8
	G := ts.shape[len(ts.shape)-1]
	rows := numel(tw.shape) / P
	const blk = 20 // sizeof(block_q4_1): 2+2+16
	// Every byte is written below: a kept buffer, not a cleared one.
	raw := repackBytes(rows * (in / 32) * blk)
	// Rows are independent: one goroutine per slice of them (the repack of
	// a whole model is done once, at the first use of each weight).
	var wg sync.WaitGroup
	workers := runtime.NumCPU()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for r := w; r < rows; r += workers {
				var d, m uint16
				for blkIdx := 0; blkIdx < in/32; blkIdx++ {
					g := (blkIdx * 32) / groupSize
					if blkIdx == 0 || (blkIdx*32)%groupSize == 0 {
						d, m = f32tof16(sc[r*G+g]), f32tof16(bi[r*G+g])
					}
					o := (r*(in/32) + blkIdx) * blk
					binary.LittleEndian.PutUint16(raw[o:], d)
					binary.LittleEndian.PutUint16(raw[o+2:], m)
					ws := words[r*P+blkIdx*4:]
					q41Codes(raw[o+4:], uint32(ws[0]), uint32(ws[1]), uint32(ws[2]), uint32(ws[3]))
				}
			}
		}(w)
	}
	wg.Wait()
	if check {
		// Dequantize the blocks back and compare with the source: a bad row
		// in the matmul is either here or in the kernel.
		worst, worstRow, nan := 0.0, -1, 0
		for r := 0; r < rows; r++ {
			for blkIdx := 0; blkIdx < in/32; blkIdx++ {
				o := (r*(in/32) + blkIdx) * blk
				d := float64(f16tof32(binary.LittleEndian.Uint16(raw[o:])))
				m := float64(f16tof32(binary.LittleEndian.Uint16(raw[o+2:])))
				g := (blkIdx * 32) / groupSize
				for j := 0; j < 32; j++ {
					var q byte
					if j < 16 {
						q = raw[o+4+j] & 0xF
					} else {
						q = raw[o+4+j-16] >> 4
					}
					got := d*float64(q) + m
					e := blkIdx*32 + j
					src := float64((uint32(words[r*P+e/8])>>uint((e%8)*4))&0xF)*float64(sc[r*G+g]) + float64(bi[r*G+g])
					if math.IsNaN(got) || math.IsInf(got, 0) {
						nan++
					}
					if diff := math.Abs(got - src); diff > worst {
						worst, worstRow = diff, r
					}
				}
			}
		}
		fmt.Fprintf(os.Stderr, "ggml check: Q4_1 repack of %v: %d NaN/Inf, worst |repack-source| %.3g at row %d\n", tw.shape, nan, worst, worstRow)
	}
	shape := append([]int(nil), tw.shape...)
	shape[len(shape)-1] = in
	ctx := newCtx(ctxMem)
	n := ne(shape)
	t := C.memdoorllm_new(ctx, C.GGML_TYPE_Q4_1, n[0], n[1], n[2], n[3])
	buf := C.ggml_backend_alloc_ctx_tensors(ctx, b.be)
	b.noteBuf(buf, heldWeights)
	logAlloc("Q4_1 weight", C.ggml_nbytes(t), shape)
	settle()
	C.ggml_backend_tensor_set(t, unsafe.Pointer(&raw[0]), 0, C.size_t(len(raw)))
	repackDone(raw) // the copy to the device has returned
	q := &tensor{t: t, ctx: ctx, buf: buf, shape: shape, dt: engine.F16, pin: true}
	tw.q4 = q
	q.loaded = q.loaded || tw.loaded || tw.ofLoaded // made of the weight, as it is
	if !check {
		b.dropPacked(tw, ts, tb) // one copy of the weight, not two
	}
	return q
}

// repack holds a repack's host buffer for the next weight: a new one is
// cleared on one core before the repack writes every byte of it, 11 s of
// Qwen4-35B's first forward (finding 418).
var repack sync.Pool

// repackBytes is n bytes of a kept buffer, else a new one; not cleared.
func repackBytes(n int) []byte {
	if p, ok := repack.Get().(*[]byte); ok && cap(*p) >= n {
		return (*p)[:n]
	}
	return make([]byte, n)
}

// repackDone gives a buffer repackBytes gave back for the next weight.
func repackDone(raw []byte) { repack.Put(&raw) }

// q4K is the CPU form of a dense 4-bit weight: Q4_K in the CPU's repack
// buffer, which ggml lays out once for its tiled int8 kernels (AVX2, ARM
// dotprod and i8mm) — the matmul llama.cpp runs a Q4_K_M model with. Q4_1
// has no such kernel: its row-by-row dot product prefilled a 3,335-token
// prompt at 4.9 tok/s on a GitHub runner (2026-10-29), where llama.cpp
// does about 30. A weight whose input carries an outlier channel is still
// kept as Q8_0 (packed): the activations are quantized to 8 bits per block
// here too, and an outlier flattens the rest of its block. The MLX affine values are dequantized and quantized
// again into Q4_K (packQ4KRow: sub-blocks of 32 with their own scale and
// min, the same affine form), so the result is within Q4_K's rounding of
// the source. nil when this weight cannot go there: not on the
// CPU, not 4-bit, not 2D, rows not a multiple of 8 or a row not of whole
// 256-value blocks, or the check and trace modes, which read weights back.
func (b *Backend) q4K(tw, ts, tb *tensor, groupSize, bits int) *tensor {
	if b.repack == nil || bits != 4 || len(tw.shape) != 2 || check || trace {
		return nil
	}
	P := tw.shape[1]
	in := P * 8
	rows := tw.shape[0]
	if in%256 != 0 || rows%8 != 0 || groupSize <= 0 || groupSize%32 != 0 || in%groupSize != 0 {
		return nil
	}
	words := b.Ints(tw)
	sc, bi := b.Floats(ts), b.Floats(tb)
	G := ts.shape[len(ts.shape)-1]
	rowBytes := in / 256 * q4KBlock
	raw := make([]byte, rows*rowBytes)
	var wg sync.WaitGroup
	var next atomic.Int64
	for w := 0; w < runtime.NumCPU(); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				r := int(next.Add(1)) - 1
				if r >= rows {
					return
				}
				packQ4KRow(words[r*P:(r+1)*P], sc[r*G:(r+1)*G], bi[r*G:(r+1)*G], groupSize, raw[r*rowBytes:(r+1)*rowBytes])
			}
		}()
	}
	wg.Wait()
	shape := []int{rows, in}
	ctx := newCtx(ctxMem)
	n := ne(shape)
	t := C.memdoorllm_new(ctx, C.GGML_TYPE_Q4_K, n[0], n[1], n[2], n[3])
	buf := C.ggml_backend_alloc_ctx_tensors_from_buft(ctx, b.repack)
	if buf != nil && t.extra == nil {
		// No kernel for this weight on this CPU (an ARM build without
		// dotprod): ggml's set would dereference the missing one.
		C.ggml_backend_buffer_free(buf)
		buf = nil
	}
	if buf == nil {
		C.ggml_free(ctx)
		return nil
	}
	b.noteBuf(buf, heldWeights)
	logAlloc("Q4_K weight", C.ggml_nbytes(t), shape)
	settle()
	C.ggml_backend_tensor_set(t, unsafe.Pointer(&raw[0]), 0, C.size_t(len(raw)))
	q := &tensor{t: t, ctx: ctx, buf: buf, shape: shape, dt: engine.F16, pin: true}
	tw.q4 = q
	q.loaded = q.loaded || tw.loaded || tw.ofLoaded // made of the weight, as it is
	b.dropPacked(tw, ts, tb)
	return q
}

// q4KBlock is sizeof(block_q4_K): d and dmin (f16), twelve bytes of 6-bit
// scales and mins, 128 bytes of 4-bit codes for 256 values.
const q4KBlock = 144

// packQ4KRow writes one row of an MLX affine 4-bit weight (eight codes a
// word; a scale and a bias per group of groupSize, a multiple of 32) as
// block_q4_K, one per 256 values. A sub-block of 32 lies in one group, so
// it holds at most the sixteen values s·q + b: Q4_K's scale and min for it
// are that grid's (the min clamped to at most zero, as Q4_K stores it:
// y = d·sc·q − dmin·m with m ≥ 0), rounded to 6 bits against the block's
// largest, and each old code maps to its new one through a table of
// sixteen: no arithmetic per value. ggml's reference quantizer searches
// twenty scales per sub-block from the dequantized floats instead (281 s
// for an 8B on a GitHub runner's four cores).
func packQ4KRow(words []int32, sc, bi []float32, groupSize int, out []byte) {
	for k := 0; k < len(words)*8/256; k++ {
		blk := out[k*q4KBlock : (k+1)*q4KBlock]
		var grid [8][2]float32 // per sub-block: s and b of its group
		var scales, mins [8]float32
		var maxScale, maxMin float32
		for j := 0; j < 8; j++ {
			g := (k*256 + 32*j) / groupSize
			s, b := sc[g], bi[g]
			grid[j] = [2]float32{s, b}
			lo, hi := min(b, b+15*s), max(b, b+15*s)
			lo = min(lo, 0)
			scales[j], mins[j] = (hi-lo)/15, -lo
			maxScale, maxMin = max(maxScale, scales[j]), max(maxMin, mins[j])
		}
		var invScale, invMin float32
		if maxScale > 0 {
			invScale = 63 / maxScale
		}
		if maxMin > 0 {
			invMin = 63 / maxMin
		}
		sb := blk[4:16]
		clear(sb)
		var ls, lm [8]uint8
		for j := 0; j < 8; j++ {
			ls[j] = uint8(min(63, int(invScale*scales[j]+0.5)))
			lm[j] = uint8(min(63, int(invMin*mins[j]+0.5)))
			if j < 4 {
				sb[j], sb[j+4] = ls[j], lm[j]
			} else {
				sb[j+4] = ls[j]&0xF | (lm[j]&0xF)<<4
				sb[j-4] |= (ls[j] >> 4) << 6
				sb[j] |= (lm[j] >> 4) << 6
			}
		}
		dh, mh := f32tof16(maxScale/63), f32tof16(maxMin/63)
		binary.LittleEndian.PutUint16(blk[0:], dh)
		binary.LittleEndian.PutUint16(blk[2:], mh)
		d, dmin := f16tof32(dh), f16tof32(mh)
		var L [256]uint8
		for j := 0; j < 8; j++ {
			dj := d * float32(ls[j])
			if dj == 0 {
				continue
			}
			mj := dmin * float32(lm[j])
			var lut [16]uint8
			for q := range lut {
				v := (grid[j][0]*float32(q) + grid[j][1] + mj) / dj
				lut[q] = uint8(max(0, min(15, int(v+0.5))))
			}
			w := words[(k*256+32*j)/8:]
			for i := 0; i < 32; i++ {
				L[32*j+i] = lut[(uint32(w[i/8])>>uint((i%8)*4))&0xF]
			}
		}
		qs := blk[16 : 16+128]
		for c := 0; c < 4; c++ {
			for l := 0; l < 32; l++ {
				qs[32*c+l] = L[64*c+l] | L[64*c+l+32]<<4
			}
		}
	}
}

// unpackQ4K is ggml's own dequantization of blocks packQ4K wrote (for the
// tests: cgo is not allowed in a test file).
func unpackQ4K(raw []byte, n int) []float32 {
	out := make([]float32, n)
	C.memdoorllm_dequant_q4k(unsafe.Pointer(&raw[0]), (*C.float)(unsafe.Pointer(&out[0])), C.int64_t(n))
	return out
}

// dequantType is ggml's own decoding of n values of a quantized type (ggml's
// type number, the one a GGUF file stores), for the tests that hold the gguf
// package's decoders to it: cgo is not allowed in a test file.
func dequantType(typ int, raw []byte, n int) []float32 {
	out := make([]float32, n)
	C.memdoorllm_dequant(C.int(typ), unsafe.Pointer(&raw[0]), (*C.float)(unsafe.Pointer(&out[0])), C.int64_t(n))
	return out
}

// affine8On lets an 8-bit weight be kept as 8 bits on the device
// (affine8), each as the input it first multiplies decides
// (affine8Reads). MEMDOORLLM_GGML_AFFINE8=0 keeps every one as f16, =1
// every one as affine8 (affine8Always).
var affine8On = envvar.Getenv("MEMDOORLLM_GGML_AFFINE8") != "0"

var affine8Always = envvar.Getenv("MEMDOORLLM_GGML_AFFINE8") == "1"

// SetAffine8 sets whether an 8-bit affine weight made after it may be kept
// as 8 bits (affine8), else f16: a reference test takes f16.
// MEMDOORLLM_GGML_AFFINE8 set holds instead.
func (b *Backend) SetAffine8(on bool) {
	switch envvar.Getenv("MEMDOORLLM_GGML_AFFINE8") {
	case "1":
		on = true
	case "0":
		on = false
	}
	b.keepAffine8 = on
}

// fp4InputQ8 is whether the FP4 experts' matmuls (MXFP4, NVFP4) take their
// input at 8 bits. On Blackwell ggml-cuda takes it at 4 bits by default
// (its W4A4 MMQ). At 4 bits gpt-oss-20b's greedy replies differed from one
// run to the next of one build, 4 prompts of 6, and with the input at 8
// bits were the same each run (RTX 5090, finding 419); its experts read
// 10.8% off MLX's on the same input, at 8 bits 0.9% (finding 374). A path
// that does not give the same bits is opt-in (AGENTS.md rule 9):
// MEMDOORLLM_GGML_FP4_Q8=0 takes 4 bits.
var fp4InputQ8 = envvar.Getenv("MEMDOORLLM_GGML_FP4_Q8") != "0"

// affine8 is the device form of an 8-bit affine weight [out, in]: one ggml
// Q8_0 matrix (blocks of 32: f16 scale d, 32 int8) of its codes and, after
// them, its offsets. A value is code*scale + bias = scale*(code-128) +
// (bias + 128*scale). The first term is a Q8_0 block with d the group's scale
// and the code moved to int8, exact in the codes. The second is one number a
// group, times the sum of the input over that group: it is written in
// affine8Digits columns of the same matrix, as int8 digits in base 128 of the
// row's offset scale, and those columns multiply the group sums, the sums
// over 128 and the sums over 128^2, which follow the input (affine8Input).
// An offset is held to 2^-21 of its row's largest. One multiply a weight:
// kept f32 beside the codes, the offsets were a multiply and an add more a
// weight, a fifth of the 27B's decode step. 8.5 bits a weight and 0.4 of
// offsets, where the f16 copy was 16: Qwen3.8-27B-8bit holds 54 GB as f16.
// Built once on every core, pinned; the words go.
const affine8Digits = 3

// affine8Cols is the offset columns of a weight of G groups: whole blocks.
func affine8Cols(G int) int { return (affine8Digits*G + 31) / 32 * 32 }

// Nil where the weight's first input x says f16 (affine8Reads).
func (b *Backend) affine8(x, tw, ts, tb *tensor, groupSize int) *tensor {
	if tw.q4 != nil {
		return tw.q4
	}
	const bits, valsPerWord, blk = 8, 4, 34 // sizeof(block_q8_0): 2+32
	words := b.Ints(tw)
	sc, bi := b.Floats(ts), b.Floats(tb)
	P := tw.shape[len(tw.shape)-1]
	in := P * valsPerWord
	G := ts.shape[len(ts.shape)-1]
	rows := numel(tw.shape) / P
	if !affine8Always && !b.affine8Reads(x, words, sc, bi, rows, in, groupSize) {
		return nil
	}
	extra := affine8Cols(G)
	cols := in + extra
	raw := make([]byte, rows*(cols/32)*blk)
	var wg sync.WaitGroup
	workers := runtime.NumCPU()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			offs := make([]float64, G)
			digits := make([]int8, extra)
			for r := w; r < rows; r += workers {
				row := raw[r*(cols/32)*blk:]
				for blkIdx := 0; blkIdx < in/32; blkIdx++ {
					o := blkIdx * blk
					binary.LittleEndian.PutUint16(row[o:], f32tof16(sc[r*G+blkIdx*32/groupSize]))
					for j := 0; j < 32; j++ {
						e := blkIdx*32 + j
						code := (uint32(words[r*P+e/valsPerWord]) >> uint((e%valsPerWord)*bits)) & 0xff
						row[o+2+j] = byte(int8(int(code) - 128))
					}
				}
				// The block's scale is the group's, as f16: the offset is taken
				// against that f16 value, so code 128 is the bias exactly.
				var most float64
				for g := 0; g < G; g++ {
					offs[g] = float64(bi[r*G+g]) + 128*float64(f16tof32(f32tof16(sc[r*G+g])))
					most = math.Max(most, math.Abs(offs[g]))
				}
				d16 := offsetScale(most)
				d := float64(f16tof32(d16))
				clear(digits)
				for g := 0; g < G && d > 0; g++ {
					for j, c := range offsetDigits(offs[g] / d) {
						digits[j*G+g] = c
					}
				}
				for e := 0; e < extra; e += 32 {
					o := (in + e) / 32 * blk
					binary.LittleEndian.PutUint16(row[o:], d16)
					for j := 0; j < 32; j++ {
						row[o+2+j] = byte(digits[e+j])
					}
				}
			}
		}(w)
	}
	wg.Wait()
	shape := append([]int(nil), tw.shape...)
	shape[len(shape)-1] = cols
	ctx := newCtx(ctxMem)
	n := ne(shape)
	t := C.memdoorllm_new(ctx, C.GGML_TYPE_Q8_0, n[0], n[1], n[2], n[3])
	buf := C.ggml_backend_alloc_ctx_tensors(ctx, b.be)
	if buf == nil {
		C.ggml_free(ctx)
		panic(fmt.Sprintf("ggml: no room on the device for an 8-bit weight of %v", shape))
	}
	b.noteBuf(buf, heldWeights)
	logAlloc("Q8_0 weight (affine8)", C.ggml_nbytes(t), shape)
	settle()
	C.ggml_backend_tensor_set(t, unsafe.Pointer(&raw[0]), 0, C.size_t(len(raw)))
	q := &tensor{t: t, ctx: ctx, buf: buf, shape: shape, dt: engine.F16, pin: true, offCols: extra}
	tw.q4 = q
	q.loaded = q.loaded || tw.loaded || tw.ofLoaded // made of the weight, as it is
	b.dropPacked(tw, ts, tb)
	return q
}

// offsetDigits is v, within ±127, as affine8Digits int8 digits in base 128,
// the first the units: v is within 128^-2/2 of their sum.
func offsetDigits(v float64) (digits [affine8Digits]int8) {
	for j := range digits {
		c := math.Max(-127, math.Min(127, math.Round(v)))
		digits[j] = int8(c)
		v = (v - c) * 128
	}
	return digits
}

// offsetScale is the f16 scale of a row's offset digits: the least whose
// 127 reaches most, the row's largest offset.
func offsetScale(most float64) uint16 {
	d := f32tof16(float32(most / 127))
	for float64(f16tof32(d))*127 < most {
		d++
	}
	return d
}

// affine8Input is x followed by what an 8-bit weight's offset columns
// multiply: x's sums over each group of gs values, times 1, 1/128 and
// 1/128^2, and zeros to a whole block. One input's is made once.
func (b *Backend) affine8Input(x *tensor, gs int) *tensor {
	if s := x.sums; s != nil && !s.freed && x.sumsGS == gs {
		return s
	}
	in := x.shape[len(x.shape)-1]
	G := in / gs
	extra := affine8Cols(G)
	b.mu.Lock()
	spread := b.spreads[G]
	b.mu.Unlock()
	if spread == nil {
		m := make([]float32, extra*G)
		for j, f := 0, float32(1); j < affine8Digits; j, f = j+1, f/128 {
			for g := 0; g < G; g++ {
				m[(j*G+g)*G+g] = f
			}
		}
		spread = b.newFrom(engine.F32, []int{extra, G}, unsafe.Pointer(&m[0]), len(m)*4)
		b.kept(spread) // the backend's, not a recorded step's (finding 399)
		b.mu.Lock()
		if b.spreads == nil {
			b.spreads = map[int]*tensor{}
		}
		b.spreads[G] = spread
		b.mu.Unlock()
	}
	shape := append([]int(nil), x.shape...)
	shape[len(shape)-1] = in + extra
	s := b.op(engine.F32, shape, []*tensor{x, spread}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.memdoorllm_affine8_input(ctx, f32(ctx, x), spread.t, C.int64_t(gs))
	})
	x.sums, x.sumsGS = s, gs
	return s
}

// deviceF16 is the device copy of an affine weight ggml has no block type
// for (8-bit with a bias: the MoE routers of the mlx-community checkpoints,
// 128 by 2048 each): dequantized on the host and kept as f16, which ggml's
// f16 matmul and mul_mat_id take. Built once, pinned, kept in q4 like the
// Q4_1 repack; the packed words go the same way after.
func (b *Backend) deviceF16(tw, ts, tb *tensor, groupSize, bits int) *tensor {
	words := b.Ints(tw)
	sc, bi := b.Floats(ts), b.Floats(tb)
	valsPerWord := 32 / bits
	mask := uint32((1 << bits) - 1)
	P := tw.shape[len(tw.shape)-1]
	in := P * valsPerWord
	G := ts.shape[len(ts.shape)-1]
	rows := numel(tw.shape) / P
	raw := make([]byte, rows*in*2)
	for r := 0; r < rows; r++ {
		for j := 0; j < in; j++ {
			q := (uint32(words[r*P+j/valsPerWord]) >> uint((j%valsPerWord)*bits)) & mask
			g := j / groupSize
			binary.LittleEndian.PutUint16(raw[(r*in+j)*2:], f32tof16(float32(q)*sc[r*G+g]+bi[r*G+g]))
		}
	}
	shape := append([]int(nil), tw.shape...)
	shape[len(shape)-1] = in
	q := b.newFrom(engine.F16, shape, unsafe.Pointer(&raw[0]), len(raw))
	b.relabel(q.buf, heldWeights)
	q.pin, q.loaded = true, true // made of a weight, as it is
	tw.q4 = q
	q.loaded = q.loaded || tw.loaded || tw.ofLoaded // made of the weight, as it is
	b.dropPacked(tw, ts, tb)
	return q
}

// QuantMatmul computes x @ Wᵀ with W [out, in] affine 4-bit, on ggml's Q4_1 kernel.
func (b *Backend) QuantMatmul(x, w, scales, biases engine.Tensor, transpose bool, groupSize, bits int) engine.Tensor {
	if !transpose {
		return b.MatMul(x, b.Dequantize(w, scales, biases, groupSize, bits))
	}
	tx, tw := as(x), as(w)
	var q *tensor
	if b.keepAffine8 && bits == 8 && groupSize%32 == 0 && len(tw.shape) == 2 && (tw.q4 == nil || tw.q4.offCols > 0) {
		q = b.affine8(tx, tw, as(scales), as(biases), groupSize)
	}
	if q == nil {
		q = b.packed(tx, tw, as(scales), as(biases), groupSize, bits)
	}
	if r := b.jitDense(tx, q, w, scales, biases, groupSize, bits); r != nil {
		return r
	}
	nx := len(tx.shape)
	shape := append(append([]int(nil), tx.shape[:nx-1]...), q.shape[0])
	inputs := []*tensor{tx, q, as(w), as(scales), as(biases)}
	in := tx
	if q.offCols > 0 {
		in = b.affine8Input(tx, groupSize)
		inputs = append(inputs, in)
	}
	out := b.op(engine.F32, shape, inputs, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		return C.ggml_mul_mat(ctx, q.t, f32(ctx, in)) // ne (out, M, …)
	})
	out.quant = &quantCall{groupSize: groupSize, bits: bits}
	return out
}

// GatherQuantMatmul is the MoE expert matmul on ggml_mul_mat_id: w, scales
// and biases are the stack [E, out, in] (repacked once to Q4_1, ne =
// (in, out, E)), x is [lead…, A, 1, in] with A one vector shared by the K
// slots or one per slot, rhsIndices [lead…, K] the expert per slot; the
// result is [lead…, K, 1, out], as the CPU and MLX backends give it.
func (b *Backend) GatherQuantMatmul(x, w, scales, biases, rhsIndices engine.Tensor, transpose bool, groupSize, bits int) engine.Tensor {
	if !transpose {
		panic("ggml: GatherQuantMatmul without transpose is not used by the models")
	}
	tx, ti := as(x), as(rhsIndices)
	q := b.packed(tx, as(w), as(scales), as(biases), groupSize, bits)
	if r := b.jitMoEGather(tx, ti, q, nil, jitSiteWeight{w, scales, biases, groupSize, bits}, as(w)); r != nil {
		return r
	}
	xs, rs := tx.shape, ti.shape
	in, A := xs[len(xs)-1], xs[len(xs)-3]
	K := rs[len(rs)-1]
	nTok := numel(rs) / K
	out := q.shape[1]
	shape := append(append([]int(nil), rs...), 1, out)
	return b.op(engine.F32, shape, []*tensor{tx, ti, q, as(w)}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xb := C.ggml_reshape_3d(ctx, f32(ctx, tx), C.int64_t(in), C.int64_t(A), C.int64_t(nTok))
		ids := C.ggml_reshape_2d(ctx, ti.t, C.int64_t(K), C.int64_t(nTok))
		m := ne(shape)
		r := C.ggml_mul_mat_id(ctx, q.t, xb, ids) // ne (out, K, nTok)
		// The product read in shape is a view: a copy of it was 120 of a
		// Qwen4-35B-A3B graph's ~600 copies, prompt and decode step alike
		// (finding 424).
		return C.ggml_reshape_4d(ctx, r, m[0], m[1], m[2], m[3])
	})
}

// Conv1dDepthwise is ggml_ssm_conv, the causal depthwise convolution Mamba
// and the Qwen3.5 hybrid share: x [B, L, C] with one filter per channel,
// w [C, K, 1], stride 1, no padding -> [B, L-K+1, C] in f32. ggml wants the
// input with time innermost ([L, C, B] in its order) and the filters as [K, C].
// The CUDA kernel takes the channels 128 a block and asserts C is a multiple
// of 128 (the hybrid's packed projection is 10240 wide on the 27B).
func (b *Backend) Conv1dDepthwise(x, w engine.Tensor) engine.Tensor {
	tx, tw := as(x), as(w)
	B, L, Cn := tx.shape[0], tx.shape[1], tx.shape[2]
	K := tw.shape[1]
	shape := []int{B, L - K + 1, Cn}
	return b.op(engine.F32, shape, []*tensor{tx, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xs := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(Cn), C.int64_t(L), C.int64_t(B))
		sx := C.ggml_cont(ctx, C.ggml_transpose(ctx, xs))
		c := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tw)), C.int64_t(K), C.int64_t(Cn))
		return C.ggml_ssm_conv(ctx, sx, c)
	})
}

// SSMScan is ggml_ssm_scan (engine.SSMScanner), Mamba-2's form: A one
// decay a head. ggml takes softplus of dt itself and picks a head's group
// as h / (H/G). Its result packs y and the new states one after the other;
// they are cut out as two views. ggml-cuda's Mamba-2 kernel takes a state
// of 64, 96, 128 or 256.
func (b *Backend) SSMScan(x, dt, A, Bm, Cm, state engine.Tensor) (engine.Tensor, engine.Tensor, bool) {
	tx, tdt, ta, tB, tC, ts := as(x), as(dt), as(A), as(Bm), as(Cm), as(state)
	Bs, T, H, P := tx.shape[0], tx.shape[1], tx.shape[2], tx.shape[3]
	G, N := tB.shape[2], tB.shape[3]
	if N != 64 && N != 96 && N != 128 && N != 256 || H%G != 0 {
		return nil, nil, false
	}
	b.mu.Lock()
	ids, ok := b.seqIDs[Bs]
	b.mu.Unlock()
	if ok {
		memMu.Lock()
		ok = !ids.freed && ids.t != nil
		memMu.Unlock()
	}
	if !ok {
		is := make([]int32, Bs)
		for i := range is {
			is[i] = int32(i)
		}
		// The backend's (kept): a leaf made while a step is recorded is
		// the step's, unpinned when the step closes, and a pin flag alone
		// left it to the next Sweep; the next scan of Bs rows read
		// whatever took its place (GGML_ASSERT(ids->type ==
		// GGML_TYPE_I32), Nemotron 3.5 Lightning at 20 rows, finding 399).
		ids = b.kept(as(b.FromInt32(is, Bs)))
		b.mu.Lock()
		b.seqIDs[Bs] = ids
		b.mu.Unlock()
	}
	ny, ns := Bs*T*H*P, Bs*H*P*N
	res := b.op(engine.F32, []int{ny + ns}, []*tensor{tx, tdt, ta, tB, tC, ts, ids}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		xs := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(P), C.int64_t(H), C.int64_t(T), C.int64_t(Bs))
		dts := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tdt)), C.int64_t(H), C.int64_t(T), C.int64_t(Bs))
		as := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, ta)), 1, C.int64_t(H))
		bs := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tB)), C.int64_t(N), C.int64_t(G), C.int64_t(T), C.int64_t(Bs))
		cs := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tC)), C.int64_t(N), C.int64_t(G), C.int64_t(T), C.int64_t(Bs))
		ss := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, ts)), C.int64_t(N), C.int64_t(P), C.int64_t(H), C.int64_t(Bs))
		return C.ggml_ssm_scan(ctx, ss, xs, dts, as, bs, cs, ids.t, 1) // the last state only
	})
	y := b.Reshape(b.Slice(res, 0, 0, ny), Bs, T, H, P)
	st := b.Reshape(b.Slice(res, 0, ny, ny+ns), Bs, H, P, N)
	return y, st, true
}

// Conv1dDepthwiseOver is Conv1dDepthwise over [tail ++ y[..., start:start+width]]
// (engine.CutConvolver), with MEMDOORLLM_GGML_FEWER_COPIES=1: the tail and the cut
// are joined already transposed, by one concat reading the cut by its
// strides, where cutting, joining and transposing were three copies. nil
// without the flag.
func (b *Backend) Conv1dDepthwiseOver(tail, y engine.Tensor, start, width int, w engine.Tensor) engine.Tensor {
	if !fewerCopies {
		return nil
	}
	tt, ty, tw := as(tail), as(y), as(w)
	B, S := ty.shape[0], ty.shape[1]
	Kt, K := tt.shape[1], tw.shape[1]
	shape := []int{B, Kt + S - K + 1, width}
	return b.op(engine.F32, shape, []*tensor{tt, ty, tw}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		yy := f32(ctx, ty)
		cut := C.ggml_view_3d(ctx, yy, C.int64_t(width), C.int64_t(S), C.int64_t(B), yy.nb[1], yy.nb[2], C.size_t(start)*yy.nb[0])
		tl := C.ggml_reshape_3d(ctx, contig(ctx, f32(ctx, tt)), C.int64_t(width), C.int64_t(Kt), C.int64_t(B))
		sx := C.ggml_concat(ctx, C.ggml_transpose(ctx, tl), C.ggml_transpose(ctx, cut), 0) // [Kt+S, width, B]
		c := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tw)), C.int64_t(K), C.int64_t(width))
		return C.ggml_ssm_conv(ctx, sx, c)
	})
}

// SiLUMulCut is silu(y[..., start:start+width]) * x in one ggml_swiglu_split
// node (engine.CutSiLUMuler), with MEMDOORLLM_GGML_FEWER_COPIES=1: the cut is read
// by its row stride. x has the cut's rows. nil without the flag.
func (b *Backend) SiLUMulCut(y engine.Tensor, start, width int, x engine.Tensor) engine.Tensor {
	if !fewerCopies {
		return nil
	}
	ty, tx := as(y), as(x)
	rows := 1
	for _, d := range ty.shape[:len(ty.shape)-1] {
		rows *= d
	}
	shape := append([]int(nil), tx.shape...)
	return b.op(engine.F32, shape, []*tensor{ty, tx}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		yy := f32(ctx, ty)
		cut := C.ggml_view_2d(ctx, yy, C.int64_t(width), C.int64_t(rows), yy.nb[1], C.size_t(start)*yy.nb[0])
		xx := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tx)), C.int64_t(width), C.int64_t(rows))
		m := ne(shape)
		return C.ggml_reshape_4d(ctx, C.ggml_swiglu_split(ctx, cut, xx), m[0], m[1], m[2], m[3])
	})
}

// GatedDeltaScan is ggml_gated_delta_net, one fused node for the whole
// recurrence (a CUDA kernel for head sizes 16, 32, 64 and 128; the CPU op for
// any). The contract is engine.Backend's; three things differ from ggml's
// and are translated here:
//   - ggml exponentiates the gate itself, so it is given log g;
//   - ggml scales the output by 1/sqrt(Dv), so q is given times sqrt(Dv)
//     (q never enters the state, the state is untouched);
//   - ggml maps value head h to key head h mod Hk, the contract to h / (Hv/Hk):
//     q and k are repeated to Hv heads in the contract's order first.
//
// The node's result packs y [B, T, Hv, Dv] and the new state [B, Hv, Dv, Dk]
// one after the other, in the layouts the contract names; they are cut out as
// two views.
func (b *Backend) GatedDeltaScan(q, k, v, g, beta, state engine.Tensor) (engine.Tensor, engine.Tensor) {
	tq, tk, tv, tg, tb, ts := as(q), as(k), as(v), as(g), as(beta), as(state)
	B, T, Hk, Dk := tq.shape[0], tq.shape[1], tq.shape[2], tq.shape[3]
	Hv, Dv := tv.shape[2], tv.shape[3]
	if Dk != Dv {
		panic(fmt.Sprintf("ggml: GatedDeltaScan needs Dk == Dv, got %d and %d", Dk, Dv))
	}
	rep := Hv / Hk
	rows := T*B + Dv*B
	inPlace := b.gdnInPlaceFor(ts)
	res := b.op(engine.F32, []int{rows, Hv * Dv}, []*tensor{tq, tk, tv, tg, tb, ts}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		heads := func(t *tensor) *C.struct_ggml_tensor {
			x := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, t)), C.int64_t(Dk), 1, C.int64_t(Hk), C.int64_t(T*B))
			if rep > 1 {
				x = C.ggml_repeat_4d(ctx, x, C.int64_t(Dk), C.int64_t(rep), C.int64_t(Hk), C.int64_t(T*B))
			}
			return C.ggml_reshape_4d(ctx, x, C.int64_t(Dk), C.int64_t(Hv), C.int64_t(T), C.int64_t(B))
		}
		qh := C.ggml_scale(ctx, heads(tq), C.float(math.Sqrt(float64(Dv))))
		kh := heads(tk)
		vh := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tv)), C.int64_t(Dv), C.int64_t(Hv), C.int64_t(T), C.int64_t(B))
		gh := C.ggml_reshape_4d(ctx, C.ggml_log(ctx, contig(ctx, f32(ctx, tg))), 1, C.int64_t(Hv), C.int64_t(T), C.int64_t(B))
		bh := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tb)), 1, C.int64_t(Hv), C.int64_t(T), C.int64_t(B))
		sh := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, ts)), C.int64_t(Dk), C.int64_t(Dv), C.int64_t(Hv), C.int64_t(B))
		r := C.ggml_gated_delta_net_ext(ctx, qh, kh, vh, gh, bh, sh, nil, nil, nil, nil, false)
		if inPlace {
			r.op_params[gdnInPlaceParam] = 1 // the new state into ts (gdnInPlace)
		}
		gdnKernel(r, T)
		return r
	})
	y := b.Reshape(b.Slice(res, 0, 0, T*B), B, T, Hv, Dv)
	if inPlace {
		return y, state
	}
	st := b.Reshape(b.Slice(res, 0, T*B, rows), B, Hv, Dv, Dk)
	return y, st
}

// GatedDeltaConvScan is GatedDeltaScan read from the conv's output
// (engine.DeltaConvScanner). q and k are normalized, scaled and repeated to Hv
// heads as one tensor: both end up times D^-1/2 (q's D^-1 from the reference
// times the D^1/2 that undoes ggml's output scale), and the gate arrives as
// its log, which is what ggml takes. Eight nodes fewer a layer than the
// separate ops; on a decode step q, k and v are views of the conv's output.
func (b *Backend) GatedDeltaConvScan(conv, logG, beta, state engine.Tensor, Hk, Hv, D int) (engine.Tensor, engine.Tensor) {
	tc, tg, tb, ts := as(conv), as(logG), as(beta), as(state)
	B, T, Cn := tc.shape[0], tc.shape[1], tc.shape[2]
	// A state of more rows than the conv's: the stack's first B rows are
	// scanned (engine.PrefixWriter).
	firstRows := ts.shape[0] > B
	keys := 2 * Hk * D
	if Cn != keys+Hv*D || Hv%Hk != 0 {
		panic(fmt.Sprintf("ggml: GatedDeltaConvScan: %d channels for %d key heads and %d value heads of %d", Cn, Hk, Hv, D))
	}
	rep := Hv / Hk
	n := C.int64_t(T * B)
	rows := T*B + D*B
	inPlace := b.gdnInPlaceFor(ts)
	res := b.op(engine.F32, []int{rows, Hv * D}, []*tensor{tc, tg, tb, ts}, func(ctx *C.struct_ggml_context) *C.struct_ggml_tensor {
		x := C.ggml_reshape_2d(ctx, contig(ctx, f32(ctx, tc)), C.int64_t(Cn), n)
		var qk *C.struct_ggml_tensor
		if fewerCopies { // rms_norm reads its rows by their strides: q and k where they lie
			qk = C.ggml_view_4d(ctx, x, C.int64_t(D), 1, C.int64_t(2*Hk), n,
				C.size_t(D)*x.nb[0], C.size_t(D)*x.nb[0], x.nb[1], 0)
		} else {
			qk = contig(ctx, C.ggml_view_2d(ctx, x, C.int64_t(keys), n, x.nb[1], 0))
			qk = C.ggml_reshape_4d(ctx, qk, C.int64_t(D), 1, C.int64_t(2*Hk), n)
		}
		qk = C.ggml_scale(ctx, C.ggml_rms_norm(ctx, qk, 1e-6), C.float(1/math.Sqrt(float64(D))))
		if rep > 1 {
			qk = C.ggml_repeat_4d(ctx, qk, C.int64_t(D), C.int64_t(rep), C.int64_t(2*Hk), n)
		}
		qk = C.ggml_reshape_3d(ctx, qk, C.int64_t(D), C.int64_t(2*Hv), n)
		half := func(off int) *C.struct_ggml_tensor {
			if fewerCopies { // the kernel reads q, k and v by their strides, rows contiguous
				return C.ggml_view_4d(ctx, qk, C.int64_t(D), C.int64_t(Hv), C.int64_t(T), C.int64_t(B),
					qk.nb[1], qk.nb[2], qk.nb[2]*C.size_t(T), C.size_t(off)*C.size_t(qk.nb[1]))
			}
			h := contig(ctx, C.ggml_view_3d(ctx, qk, C.int64_t(D), C.int64_t(Hv), n, qk.nb[1], qk.nb[2], C.size_t(off)*C.size_t(qk.nb[1])))
			return C.ggml_reshape_4d(ctx, h, C.int64_t(D), C.int64_t(Hv), C.int64_t(T), C.int64_t(B))
		}
		var vh *C.struct_ggml_tensor
		if fewerCopies {
			vh = C.ggml_view_4d(ctx, x, C.int64_t(D), C.int64_t(Hv), C.int64_t(T), C.int64_t(B),
				C.size_t(D)*x.nb[0], x.nb[1], x.nb[1]*C.size_t(T), C.size_t(keys)*C.size_t(x.nb[0]))
		} else {
			v := contig(ctx, C.ggml_view_2d(ctx, x, C.int64_t(Hv*D), n, x.nb[1], C.size_t(keys)*C.size_t(x.nb[0])))
			vh = C.ggml_reshape_4d(ctx, v, C.int64_t(D), C.int64_t(Hv), C.int64_t(T), C.int64_t(B))
		}
		gh := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tg)), 1, C.int64_t(Hv), C.int64_t(T), C.int64_t(B))
		bh := C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, tb)), 1, C.int64_t(Hv), C.int64_t(T), C.int64_t(B))
		var sh *C.struct_ggml_tensor
		if firstRows {
			all := contig(ctx, f32(ctx, ts))
			per := C.size_t(D*D*Hv) * all.nb[0]
			sh = C.ggml_view_4d(ctx, all, C.int64_t(D), C.int64_t(D), C.int64_t(Hv), C.int64_t(B), C.size_t(D)*all.nb[0], C.size_t(D*D)*all.nb[0], per, 0)
			if all == ts.t && ts.t.data != nil {
				C.ggml_backend_view_init(sh)
			}
		} else {
			sh = C.ggml_reshape_4d(ctx, contig(ctx, f32(ctx, ts)), C.int64_t(D), C.int64_t(D), C.int64_t(Hv), C.int64_t(B))
		}
		r := C.ggml_gated_delta_net_ext(ctx, half(0), half(Hv), vh, gh, bh, sh, nil, nil, nil, nil, false)
		if inPlace {
			r.op_params[gdnInPlaceParam] = 1 // the new state into ts (gdnInPlace)
		}
		gdnKernel(r, T)
		return r
	})
	y := b.Reshape(b.Slice(res, 0, 0, T*B), B, T, Hv, D)
	if inPlace {
		return y, state
	}
	st := b.Reshape(b.Slice(res, 0, T*B, rows), B, Hv, D, D)
	return y, st
}

func f16tof32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := int((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	switch {
	case exp == 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		return math.Float32frombits(sign) + float32(math.Ldexp(float64(mant), -24))*func() float32 {
			if sign != 0 {
				return -1
			}
			return 1
		}()
	case exp == 31:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7F800000)
		}
		return float32(math.NaN())
	}
	return math.Float32frombits(sign | uint32(exp+112)<<23 | mant<<13)
}

func f32tof16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	switch {
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		h := uint16(mant >> shift)
		if (mant>>(shift-1))&1 == 1 {
			h++
		}
		return sign | h
	case exp >= 31:
		return sign | 0x7C00
	}
	h := sign | uint16(exp<<10) | uint16(mant>>13)
	if mant&0x1000 != 0 { // round to nearest
		h++
	}
	return h
}

var _ engine.Backend = (*Backend)(nil)

// castViews is MEMDOORLLM_GGML_CAST_VIEWS=1: an op that converts as it
// copies reads a permuted view in place of a reordered copy of it
// (TransposeCast, RelCellsWrite's set_rows).
func castViews() bool { return envvar.Getenv("MEMDOORLLM_GGML_CAST_VIEWS") == "1" }
