//go:build ggml

package qwen35

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/guregodevo/memdoorllm/deepseek41"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/gguf"
	"github.com/guregodevo/memdoorllm/qwen"
)

const ds41 = "../deepseek41/testdata/"

func ds41Tokens(t *testing.T) []int32 {
	t.Helper()
	raw, err := os.ReadFile(ds41 + "tokens.txt")
	if err != nil {
		t.Fatal(err)
	}
	var ids []int32
	for _, f := range strings.Fields(string(raw)) {
		n, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, int32(n))
	}
	return ids
}

// ds41Logits is llama.cpp's logits for the tokens, a row a token.
func ds41Logits(t *testing.T, file string, tokens int) [][]float32 {
	t.Helper()
	raw, err := os.ReadFile(ds41 + file)
	if err != nil {
		t.Fatal(err)
	}
	vocab := len(raw) / 4 / tokens
	out := make([][]float32, tokens)
	for i := range out {
		out[i] = make([]float32, vocab)
		for j := range out[i] {
			out[i][j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[(i*vocab+j)*4:]))
		}
	}
	return out
}

// ds41Host is the pass written on the host (deepseek41.Host, itself held to
// llama.cpp's f32 logits) keeping its keys as half floats, as the stack's
// caches do: what the stack's logits are held to closely. llama.cpp's own
// logits are with f32 keys, and bound them from further.
func ds41Host(t *testing.T, dir string, ids []int32) [][]float32 {
	t.Helper()
	set, err := gguf.OpenSet(ds41 + dir + "/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer set.Close()
	h, err := deepseek41.OpenHost(set)
	if err != nil {
		t.Fatal(err)
	}
	h.HalfKeys = true
	cv := h.New()
	var out [][]float32
	for _, id := range ids {
		l, err := cv.Next(int(id))
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, l)
	}
	return out
}

func ds41Model(t *testing.T, b engine.Backend, dir string) *Model {
	t.Helper()
	m, st, err := LoadGGUF(b, ds41+dir+"/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	return m
}

// worst is the largest difference between got and want, and how many rows'
// top tokens differ.
// worst is how far got's logits are from want's, and at how many tokens
// its top token is another. A top that want holds by no more than tie over
// got's is a tie, given by its margin and not counted.
func worst(got, want [][]float32, tie float64) (diff float64, tops int, ties []float64) {
	top := func(v []float32) int {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return best
	}
	for i := range want {
		for j := range want[i] {
			diff = math.Max(diff, math.Abs(float64(got[i][j]-want[i][j])))
		}
		if g, w := top(got[i]), top(want[i]); g != w {
			if m := float64(want[i][w] - want[i][g]); m > tie {
				tops++
			} else {
				ties = append(ties, m)
			}
		}
	}
	return diff, tops, ties
}

// held checks the stack's logits for the tokens, a row each, against the
// host pass with half keys and against llama.cpp's.
//
// The stack keeps keys as half floats. The host pass with half keys is the
// same arithmetic, so most tokens agree to f32's noise; a key value that
// lies on a half float's rounding boundary rounds the other way after a
// difference of 1e-6, and the logits move by up to 1e-3 while that key is
// in the window (4 tokens here). llama.cpp's logits are with f32 keys:
// 7e-3 from the host pass with half keys on the window-only model.
func held(t *testing.T, what string, got, host, llama [][]float32, hostLimit, llamaLimit float64) {
	exact := hostLimit < 0.1 // f32 weights: the host pass is the same arithmetic
	t.Helper()
	if ds41OnDevice {
		// A device's f32 arithmetic is not the CPU's (ggml-cuda: cuBLAS in
		// TF32, about 1e-3 a product; Metal: its matrix kernels past 8
		// rows), so the logits are the host pass's to rounding, not to f32's
		// noise (AGENTS.md rule 15): 0.0124 to 0.015 on an RTX 3090, a token
		// at a time too (2026-12-31), 0.0191 on an M4's Metal, where a token
		// at a time is within 3.4e-5.
		exact = false
		hostLimit, llamaLimit = math.Max(hostLimit, ds41DeviceLimit), math.Max(llamaLimit, ds41DeviceLimit)
	}
	close := 0
	for i := range got {
		if d, _, _ := worst(got[i:i+1], host[i:i+1], 0); d <= 5e-5 {
			close++
		}
	}
	// On a device a top token the reference holds by less than the limit
	// is a tie of the tiny model's random head, not a reply gone wrong: the
	// low-bit kernels of a card round a product by up to 1%, the logits move
	// 0.28 to 0.43 on an RTX 3090 (limit 0.5), and the 1 or 2 tops of 36
	// that changed there were held by 0.02 to 0.23 (AGENTS.md rule 16).
	hostTie, llamaTie := 0.0, 0.0
	if ds41OnDevice {
		hostTie, llamaTie = hostLimit, llamaLimit
	}
	dh, th, tiesH := worst(got, host, hostTie)
	dl, tl, tiesL := worst(got, llama, llamaTie)
	if len(tiesH)+len(tiesL) > 0 {
		t.Logf("%s: top tokens the references hold by less than the limit, not counted: %.3g (host pass), %.3g (llama.cpp)", what, tiesH, tiesL)
	}
	t.Logf("%s: %d of %d tokens within 5e-5 of the host pass with half keys, the furthest %.3g; llama.cpp's f32 logits within %.3g; top tokens differing: %d and %d",
		what, close, len(got), dh, dl, th, tl)
	if dh > hostLimit || dl > llamaLimit || th != 0 || tl != 0 || exact && !ds41Remembers && 3*close < len(got) {
		t.Errorf("%s: %.3g from the host pass (limit %g), %.3g from llama.cpp (limit %g), %d of %d tokens within 5e-5 (a third wanted), top tokens differing: %d and %d",
			what, dh, hostLimit, dl, llamaLimit, close, len(got), th, tl)
	}
}

// ds41Remembers: the check that a third of the tokens are within 5e-5 of
// the host pass is not made (the limits are).
//
// The whole tiny model read as one prompt has one key value on a half
// float's rounding boundary: layer 2's key of token 2, value 43, is
// 1.0332031 in a prompt of 3 tokens, a token at a time and in the host
// pass, and 1.0341797, the next half float, in a prompt of 4, 8 or 36
// tokens, where ggml's kernels take four rows at a time. Until then the
// prompt is within 4e-6 of the host pass. A window forgets such a key 4
// tokens later; compressed rows are made of what read it and stay, so every
// later token is 1e-4 to 2.5e-3 away (the limit is 5e-3), and 4 of 36 are
// within 5e-5 where a token at a time has 25.
var ds41Remembers bool

// ds41Ran is how the last ds41Run's batched steps ran.
var ds41Ran map[string]int

// ds41OnDevice is whether the test's backend is a device, not the CPU;
// ds41DeviceLimit what a prompt's logits may be from the references there.
var ds41OnDevice bool

// ds41OnDeviceWas is ds41OnDevice of the last ds41Run, kept past its end.
var ds41OnDeviceWas bool

const ds41DeviceLimit = 0.03

// ds41NearTie is the margin under which a routed block's last pick and the
// expert after it count as tied: a device's rounding of a prompt's rows
// moved a selection score by 0.006 on an M4's Metal.
const ds41NearTie = 0.02

// ds41Routes sets a device's near-tied picks as the CPU's.
//
// The tiny models' routers are random, and some tokens' last pick is a
// rounding from the next expert's score: on the low-bit model, block 0's
// token 32 picks expert 5 at 1.0695 over expert 0 at 1.0652. A device's
// kernels for several rows move the scores by more (1.064 for expert 5 on
// Metal), another expert is taken, and the logits part by 3.35 with three
// top tokens other (2.6 to 2.68 on an RTX 3090, memdoorllm#560), which is
// the fixture's tie and not a wrong kernel: with the tied picks set as the
// CPU's the same prompt is 0.0185 from the host pass, and on the RTX 3090, where 4
// of the 40 tied picks were other, 0.28 to 0.43 (AGENTS.md rule 16).
// Every pick with a margin is still the device's own to make.
type ds41Routes struct {
	t      *testing.T
	b      *ggml.Backend
	picks  [][]int32 // by routed block, K a token: the CPU's
	near   [][]bool  // by routed block, by token: its margin under ds41NearTie
	calls  int
	next   []int // by routed block, the next token of the conversation being read
	pos    []int // the rows' tokens for a step of several conversations
	forced int
	other  int
	// The rows' picks on the CPU, by index layer and token: the rows'
	// scores and the mask of the slots read (ds41Routes.rows).
	rowScores, rowMasks map[int][][]float32
	ratio               map[int]int
	rowPicks, rowOther  int
	rowsOff             float64
}

// ds41Route reads the tokens on ggml's CPU backend and keeps each routed
// block's picks and which are near ties. Nil on the CPU, whose methods do
// nothing.
func ds41Route(t *testing.T, b *ggml.Backend, dir string, ids []int32) *ds41Routes {
	t.Helper()
	if !ds41OnDevice {
		return nil
	}
	r := &ds41Routes{t: t, b: b}
	// The CPU's backend, for this reference alone: left set for the test,
	// a second ds41Run of one test opened its backend on the CPU and the
	// first run's hooks read the closed card's tensors ("tensor buffer not
	// set", two RTX PRO 6000, 2027-01-02).
	was, had := os.LookupEnv("MEMDOORLLM_GGML_DEVICE")
	os.Setenv("MEMDOORLLM_GGML_DEVICE", "cpu")
	defer func() {
		if had {
			os.Setenv("MEMDOORLLM_GGML_DEVICE", was)
		} else {
			os.Unsetenv("MEMDOORLLM_GGML_DEVICE")
		}
	}()
	cb := ggml.New()
	defer cb.Close()
	cb.SetScoresF32(true)
	m := ds41Model(t, cb, dir)
	RoutePicked = func(pick, idx engine.Tensor) engine.Tensor {
		v, got := cb.Floats(cb.Cast(pick, engine.F32)), cb.Ints(idx)
		N, K := len(v)/len(ids), len(got)/len(ids)
		near := make([]bool, len(ids))
		for p := range near {
			row := append([]float32(nil), v[p*N:(p+1)*N]...)
			sort.Slice(row, func(i, j int) bool { return row[i] > row[j] })
			near[p] = row[K-1]-row[K] < ds41NearTie
		}
		r.picks, r.near = append(r.picks, got), append(r.near, near)
		return idx
	}
	r.rowScores, r.rowMasks, r.ratio = map[int][][]float32{}, map[int][][]float32{}, map[int]int{}
	RowPicked = func(layer, offset int, scores, mask engine.Tensor) engine.Tensor {
		sv, mv := cb.Floats(scores), cb.Floats(mask)
		L := mask.Shape()[0]
		for i := 0; i < L; i++ {
			r.rowScores[layer] = append(r.rowScores[layer], sv[i*len(sv)/L:(i+1)*len(sv)/L])
			r.rowMasks[layer] = append(r.rowMasks[layer], mv[i*len(mv)/L:(i+1)*len(mv)/L])
		}
		r.ratio[layer] = m.Desc.Layers[layer].Ratio
		return mask
	}
	m.forwardAllT(cb, cb.FromInt32(ids, len(ids)), len(ids), 0, m.NewCaches())
	r.next = make([]int, len(r.picks))
	RoutePicked, RowPicked = r.picked, r.rows
	t.Cleanup(func() { RoutePicked, RowPicked = nil, nil })
	return r
}

// rows sets a device's picks of compressed rows as the CPU's and holds the
// scores they are picked by to the CPU's.
//
// As a routed block's last pick, a query's last row can be a rounding from
// the next: rows/ read as a prompt on an M4's Metal took another row at
// some queries, and the logits parted by 0.79. That the pick is right for
// the scores it is given is TestDeepSeek41sDevicePicksAreTheHosts, on the
// device's own scores; here the scores must be the CPU's to the device's
// rounding (a wrong index query, key or weight is far past it), and with
// the rows set as the CPU's the logits are held as every other model's.
func (r *ds41Routes) rows(layer, offset int, scores, mask engine.Tensor) engine.Tensor {
	sv, mv := r.b.Floats(scores), r.b.Floats(mask)
	L, T := mask.Shape()[0], mask.Shape()[1]
	nb := len(sv) / L
	inf := float32(math.Inf(-1))
	changed := false
	for i := 0; i < L; i++ {
		p := offset + i
		cpuS, cpuM := r.rowScores[layer][p], r.rowMasks[layer][p]
		for j := 0; j < (p+1)/r.ratio[layer]; j++ {
			d := math.Abs(float64(sv[i*nb+j]-cpuS[j])) / math.Max(1, math.Abs(float64(cpuS[j])))
			r.rowsOff = math.Max(r.rowsOff, d)
		}
		r.rowPicks++
		other := false
		for s := 0; s < T; s++ {
			want := inf
			if s <= p {
				want = cpuM[s]
			}
			if mv[i*T+s] != want {
				mv[i*T+s], other = want, true
			}
		}
		if other {
			r.rowOther++
			changed = true
		}
	}
	if !changed {
		return mask
	}
	return r.b.FromFloats(mv, L, T)
}

// fresh is before a conversation read from its first token: its rows are
// the tokens in order. at is before a step whose rows are other tokens.
func (r *ds41Routes) fresh() {
	if r != nil {
		r.calls, r.pos = 0, nil
		clear(r.next)
	}
}

func (r *ds41Routes) at(pos []int) {
	if r != nil {
		r.calls, r.pos = 0, pos
	}
}

func (r *ds41Routes) report() {
	if r != nil {
		r.t.Logf("picks within %g of the next expert on the CPU: %d set as the CPU's, %d of them other on this device", ds41NearTie, r.forced, r.other)
		if r.rowPicks > 0 {
			r.t.Logf("picks of rows: %d of %d queries' other on this device and set as the CPU's; the scores they are picked by within %.3g of the CPU's (limit %g)", r.rowOther, r.rowPicks, r.rowsOff, ds41DeviceLimit)
			if r.rowsOff > ds41DeviceLimit {
				r.t.Errorf("the rows' scores are %.3g from the CPU's (limit %g)", r.rowsOff, ds41DeviceLimit)
			}
		}
	}
}

func (r *ds41Routes) picked(pick, idx engine.Tensor) engine.Tensor {
	blk := r.calls % len(r.picks)
	r.calls++
	got := r.b.Ints(idx)
	L := idx.Shape()[1]
	K := len(got) / L
	changed := false
	// A step that runs its conversations one after another (compressed
	// rows) calls each block once a conversation: the rows of this call are
	// then the conversations' after those of the calls before.
	base := 0
	if r.pos != nil && L < len(r.pos) {
		base = (r.calls - 1) / len(r.picks) * L
	}
	for row := 0; row < L; row++ {
		p := r.next[blk] + row
		if r.pos != nil {
			p = r.pos[base+row]
		}
		if p >= len(r.near[blk]) {
			r.t.Fatalf("routed block %d: a row for token %d of %d", blk, p, len(r.near[blk]))
		}
		if !r.near[blk][p] {
			continue
		}
		r.forced++
		want := r.picks[blk][p*K : (p+1)*K]
		mine := append([]int32(nil), got[row*K:(row+1)*K]...)
		slices.Sort(mine)
		ref := append([]int32(nil), want...)
		slices.Sort(ref)
		if !slices.Equal(mine, ref) {
			r.other++
			copy(got[row*K:], want)
			changed = true
		}
	}
	if r.pos == nil {
		r.next[blk] += L
	}
	if !changed {
		return idx
	}
	return r.b.FromInt32(got, idx.Shape()...)
}

// ds41Run is the three ways the stack reads the tokens of a tiny model, each
// held to the references: a token at a time on a conversation's caches, one
// prompt, and a prompt then a reply.
func ds41Run(t *testing.T, dir, llamaFile string, hostLimit, llamaLimit float64, cells int) {
	RoutePicked, RowPicked = nil, nil // a run before this one's, in the same test
	b := ggml.New()
	t.Cleanup(b.Close)
	b.SetScoresF32(true) // as the engine opens a described model
	ids := ds41Tokens(t)
	llama, host := ds41Logits(t, llamaFile, len(ids)), ds41Host(t, dir, ids)
	ds41OnDevice = b.DeviceTotal() >= 0 // not the CPU
	ds41OnDeviceWas = ds41OnDevice
	t.Cleanup(func() { ds41OnDevice = false })
	route := ds41Route(t, b, dir, ids)
	m := ds41Model(t, b, dir)
	ds41Last, ds41Devices, ds41Backend = m, b.Devices(), b
	if cells > 0 {
		// The conversations' keys in the block store, as a server keeps them.
		was := engine.MoveRows
		engine.MoveRows = true
		t.Cleanup(func() { engine.MoveRows = was })
		if !m.SetCells(b, cells) {
			for _, l := range m.Blocks {
				if a := l.Attn; a != nil && ds41OnDevice && !b.ReadsCells(a.NHeads, a.NKVHeads, a.HeadDim) {
					// The tiny model's head is 16 wide; ggml-cuda compiles
					// its attention for heads of 40, 64, 72, 80, 96, 112,
					// 128, 192, 256, 320, 512 and 576 (fattn.cu, b13070),
					// and Metal has none for 16 either. The real model's
					// head of 512 is TestDeepSeek41sHeadReadsAStore; the
					// store itself is held on the CPU, the code a card runs.
					t.Skipf("this device has no attention kernel for the tiny model's %d query heads on %d key heads of %d: the store is not tried on it", a.NHeads, a.NKVHeads, a.HeadDim)
				}
			}
			t.Fatal("the model takes no store of cells")
		}
	}
	rows := func(l engine.Tensor) [][]float32 {
		v := b.Floats(b.Cast(l, engine.F32))
		n := l.Shape()[1]
		out := make([][]float32, n)
		for i := range out {
			out[i] = v[i*len(v)/n : (i+1)*len(v)/n]
		}
		return out
	}
	caches := m.NewCaches()
	var got [][]float32
	route.fresh()
	for i := range ids {
		got = append(got, rows(m.forwardCachedT(b, b.FromInt32(ids[i:i+1], 1), 1, i, caches))...)
	}
	held(t, "a token at a time", got, host, llama, hostLimit, llamaLimit)

	route.fresh()
	ds41Remembers = m.hc.rows != nil
	held(t, "one prompt", rows(m.forwardAllT(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.NewCaches())), host, llama, hostLimit, llamaLimit)
	ds41Remembers = false

	caches = m.NewCaches()
	route.fresh()
	const cut = 11
	got = rows(m.forwardAllT(b, b.FromInt32(ids[:cut], cut), cut, 0, caches))
	for i := cut; i < len(ids); i++ {
		got = append(got, rows(m.forwardCachedT(b, b.FromInt32(ids[i:i+1], 1), 1, i, caches))...)
	}
	held(t, "a prompt and a reply", got, host, llama, hostLimit, llamaLimit)

	// Several conversations in one step each get the logits they get alone
	// (AGENTS.md rule 3): three sessions at different lengths, their
	// prompts read, then 20 steps of the batched decoder a server runs.
	b.PinAll()
	pin := func(cs []qwen.LayerCache) {
		if sw, ok := engine.Backend(b).(engine.Sweeper); ok {
			for _, c := range cs {
				sw.Pin(c.Tensors()...)
			}
		}
	}
	// Conversation j's prompt is the first starts[j] tokens: odd and even, so
	// a row of two tokens ends in some rows of a step and waits in others,
	// and one shorter than the window, whose first slots hold no token.
	starts := []int{1, 6, 9}
	batch := make([][]qwen.LayerCache, len(starts))
	for j, s := range starts {
		ses := m.NewSession()
		route.fresh()
		ses.Prefill(b, ids[:s], nil)
		batch[j] = ses.Caches
		pin(batch[j])
	}
	d := m.NewBatchDecoder()
	ran := map[string]int{}
	per := make([][][]float32, len(starts))
	for step := 0; step < 20; step++ {
		var next []int32
		var offsets []int
		for _, s := range starts {
			next, offsets = append(next, ids[s+step]), append(offsets, s+step)
		}
		route.at(offsets)
		got := d.Step(b, next, offsets, batch)
		ran[d.Ran()]++
		V := len(got) / len(starts)
		for j := range starts {
			per[j] = append(per[j], append([]float32(nil), got[j*V:(j+1)*V]...))
			pin(batch[j])
		}
	}
	t.Logf("steps by how they ran: %v", ran)
	ds41Ran = ran
	route.report()
	for j, s := range starts {
		held(t, "conversation "+strconv.Itoa(j)+" of 3 in one step", per[j], host[s:s+20], llama[s:s+20], hostLimit, llamaLimit)
	}
}

// THE DESCRIBED FORWARD IS LLAMA.CPP'S.
//
// The window-only tiny model, loaded from its GGUF on its description and
// run in the stack on ggml.
func TestDeepSeek41Window(t *testing.T) {
	ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 0)
}

// The same with the conversations' keys in the block store.
func TestDeepSeek41WindowOnTheStore(t *testing.T) {
	ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 16*engine.CellBlock)
}

// The same on the build's weight types: the experts in the 1- and 2-bit
// types, the projections Q8_0, the head Q6_K, each on the device as the
// file stores it and multiplied by ggml's kernels for its type, which
// round the activations too (llama.cpp's do: its own logits on these
// weights are 0.33 from the arithmetic on them decoded). So the stack is
// held closely to llama.cpp's logits on the quantized weights, and from
// further to the host pass, which decodes them.
func TestDeepSeek41OnTheBuildsWeightTypes(t *testing.T) {
	ds41Run(t, "quant", "quant/logits.f32", 0.5, 0.5, 0)
}

// The window's model with the two lookup layers, its table in Q5_K as the
// real build's, read by row where it lies in the file and never on the
// device: a token at a time, a prompt, a prompt and a reply, and three
// conversations in one step, each with its own tokens behind it.
func TestDeepSeek41Lookup(t *testing.T) {
	ds41Run(t, "lookup", "lookup/logits.f32", 5e-3, 2e-2, 0)
}

// The same with the conversations' keys in the block store.
func TestDeepSeek41LookupOnTheStore(t *testing.T) {
	ds41Run(t, "lookup", "lookup/logits.f32", 5e-3, 2e-2, 16*engine.CellBlock)
}

// The same with the batched step recorded and run again (AGENTS.md rule
// 3a): the rows are then an input each run fills for its own tokens, read
// from the table again, and a run that kept the recording's rows would give
// its logits to every later token.
func TestDeepSeek41LookupInARecordedStep(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu") // the CPU backend records too; a card does by itself
	reads := 0
	countRuns = func() { reads++ }
	t.Cleanup(func() { countRuns = nil })
	ds41Run(t, "lookup", "lookup/logits.f32", 5e-3, 2e-2, 0)
	if ds41Ran["replay"] == 0 && !ds41OnDeviceWas {
		t.Errorf("no step ran from a recording: %v", ds41Ran)
	}
	if reads == 0 {
		t.Error("the table was never read")
	}
	t.Logf("%d reads of the table", reads)
}

// The lookup's table stays on the host: it is counted as such, by the
// bytes it takes in the file, so no budget gives it room on a device.
func TestDeepSeek41sTableStaysOnTheHost(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	m, st, err := LoadGGUF(b, ds41+"lookup/model.gguf")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	tables := HostTables(m.Desc)
	if len(tables) != 1 {
		t.Fatalf("tables kept on the host: %v", tables)
	}
	// 364 rows of 256 values in Q5_K: 176 bytes a row.
	if got := HostBytes(st, m.Desc); got != 364*176 {
		t.Errorf("%d bytes stay on the host, the table is %d", got, 364*176)
	}
}

// The real model's attention, 64 query heads on one key head of 512
// (memdoorllm#560, its config), has a kernel on this device that reads a
// store of cells: what the tiny models' head of 16 does not say, a card
// having none for that width.
func TestDeepSeek41sHeadReadsAStore(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	if !b.ReadsCells(64, 1, 512) {
		t.Fatal("no attention kernel on this device for 64 query heads on one key head of 512: the real model's conversations cannot be kept in the store of cells")
	}
}

// The whole tiny model: layers on the window alone, on compressed rows of
// two tokens and of one, the layers that make and pick them, candidate
// blocks, the rows' own rotation and the two lookups, past every limit in
// 36 tokens.
func TestDeepSeek41Rows(t *testing.T) {
	hostRowPicks(t)
	ds41Run(t, "tiny", "tiny/logits.f32", 5e-3, 2e-2, 0)
}

// hostRowPicks has the test's rows picked on the host: tiny/ has 2 index
// heads, so rows no head matches score exactly 0 and the reference's pick
// among them is its sort's order (HostRowPicks).
func hostRowPicks(t *testing.T) {
	was := HostRowPicks
	HostRowPicks = true
	t.Cleanup(func() { HostRowPicks = was })
}

// The same with the conversations' keys in the block store.
func TestDeepSeek41RowsOnTheStore(t *testing.T) {
	hostRowPicks(t)
	ds41Run(t, "tiny", "tiny/logits.f32", 5e-3, 2e-2, 16*engine.CellBlock)
}

// THE ROWS MODEL ON THE STORE STEPS AND DOES NOT END THE SERVER: rows/
// picks on the device, so its step of several conversations is one forward
// (RowsBatched), and that forward reads each row's window from a pool the
// store does not hold. DeepSeek V4.1 Flash with MEMDOORLLM_CELLS=auto on two
// cards answered "#" and ended there (2027-01-01). The tests above hold the
// picks to the host's, which steps a conversation at a time: they did not
// run that forward. On the store each conversation now steps by itself
// (#603: the step together), recorded or not, and gives the reference.
func TestDeepSeek41RowsPickedOnTheDeviceOnTheStore(t *testing.T) {
	for _, replay := range []string{"", "cpu"} {
		t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
		ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 16*engine.CellBlock)
	}
}

// ds41Last is the model ds41Run last loaded, ds41Backend its backend and
// ds41Devices the devices of it.
var (
	ds41Last    *Model
	ds41Devices int
	ds41Backend *ggml.Backend
)

// THE STORE HOLDS A MODEL THAT LIES ON TWO DEVICES: each layer's keys and
// values in a store on the layer's device, the blocks' table the one they
// share. The three tiny models, split by layers over two devices, give on
// the store what they give on one: a token at a time, a prompt, a prompt
// and a reply, and three conversations in one step, recorded and not.
// Before, a model on several devices took no store (SetCells), so DeepSeek
// V4.1 Flash on two cards kept its conversations in pools and shared no
// prefix between them.
//
// On the CPU the two devices read each other's memory: what is held is
// that the stores are made, resized and read with the model passing from
// one device to the other. A result moved out of its batch while the other
// device's pending nodes read it there was found so (own).
func TestDeepSeek41OnTheStoreOverTwoDevices(t *testing.T) {
	for _, dir := range []string{"window", "tiny", "lookup"} {
		for _, replay := range []string{"", "cpu"} {
			t.Run(dir+"/replay="+replay, func(t *testing.T) {
				t.Setenv("MEMDOORLLM_GGML_DEVICES", "2")
				t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
				if dir == "tiny" {
					hostRowPicks(t)
				}
				ds41Run(t, dir, dir+"/logits.f32", 5e-3, 2e-2, 16*engine.CellBlock)
				m := ds41Last
				if ds41Devices < 2 {
					t.Skip("one device here: nothing was split")
				}
				on := map[int]int{}
				for _, l := range m.cellLayers() {
					if *l.pool == nil {
						t.Fatalf("layer %d has no store", l.layer)
					}
					on[m.place[l.layer]] += 2 * l.hk * (l.d + l.dv)
				}
				if len(on) != 2 {
					t.Fatalf("the stores lie on %d devices, want 2: %v", len(on), on)
				}
				// A token is counted at the fuller device's part, times the
				// devices: what the least free device's memory is counted in.
				if got, want := m.CellBytes(), int64(2*max(on[0], on[1])); got != want {
					t.Errorf("a token of the store is counted %d bytes, want %d: twice the part of the device that holds the most, %v", got, want, on)
				}
				// The store grows and shrinks, each layer's on its device.
				for _, n := range []int{32 * engine.CellBlock, 16 * engine.CellBlock} {
					if !m.ResizeCells(ds41Backend, n) {
						t.Fatalf("the store was not resized to %d tokens", n)
					}
					if got, _ := m.Cells(); got != n {
						t.Errorf("the store holds %d tokens after its resize, want %d", got, n)
					}
				}
			})
		}
	}
}

// A conversation cut back to any length goes on as if it had read no
// further: the rows' caches hold a slot a token, so a cut inside a pair of
// tokens leaves the first waiting, as it was. Cut at 13, the first of a
// pair, and at 20, and read on: the same bits as the tokens read once.
func TestDeepSeek41RowsAfterACut(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	b.SetScoresF32(true)
	hostRowPicks(t)
	ids := ds41Tokens(t)
	m := ds41Model(t, b, "tiny")
	read := func(caches []qwen.LayerCache, from, to int) [][]float32 {
		var out [][]float32
		for i := from; i < to; i++ {
			out = append(out, b.Floats(b.Cast(m.forwardCachedT(b, b.FromInt32(ids[i:i+1], 1), 1, i, caches), engine.F32)))
		}
		return out
	}
	want := read(m.NewCaches(), 0, len(ids))
	for _, cut := range []int{13, 20} {
		caches := m.NewCaches()
		read(caches, 0, 27)
		for _, c := range caches {
			if !c.CanTruncate(cut) {
				t.Fatalf("a cache cannot be cut to %d tokens", cut)
			}
			c.Truncate(b, cut)
		}
		got := read(caches, cut, len(ids))
		for i := range got {
			for j := range got[i] {
				if got[i][j] != want[cut+i][j] {
					t.Fatalf("cut at %d: token %d's logit %d is %v, read once %v", cut, cut+i, j, got[i][j], want[cut+i][j])
				}
			}
		}
	}
}

// The rows' caches hold what the description counts a token (AGENTS.md
// rule 7): a slot a token in each source layer, a head wide for the rows,
// and for their index keys a head wide where two tokens make a row (the
// first's scores wait there), the index key's width where one does.
func TestDeepSeek41RowsBytesAreTheDescriptions(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	b.SetScoresF32(true)
	ids := ds41Tokens(t)
	m := ds41Model(t, b, "tiny")
	caches := m.NewCaches()
	m.forwardAllT(b, b.FromInt32(ids, len(ids)), len(ids), 0, caches)
	hd, sources := m.Desc.Dims.HeadDim, 0
	for i := range m.Blocks {
		rows, keys := m.Desc.SlotWidths(i)
		at, ok := m.hc.rowsAt[i]
		if !ok {
			if rows+keys != 0 {
				t.Errorf("layer %d keeps no rows and the description counts %d and %d values a token", i, rows, keys)
			}
			continue
		}
		sources++
		want := map[int]int{1: m.Desc.Rows.IndexDim, 2: hd}[m.Desc.Layers[i].Ratio]
		if rows != hd || keys != want {
			t.Errorf("layer %d (ratio %d): the description counts %d and %d values a token, a head is %d and the index keys' slot %d", i, m.Desc.Layers[i].Ratio, rows, keys, hd, want)
		}
		for which, c := range map[int]qwen.LayerCache{rows: caches[at], keys: caches[m.hc.rowKeysAt[i]]} {
			k := c.(*qwen.KVCache).K
			if s := k.Shape(); c.Len() != len(ids) || s[2] != len(ids) || s[3] != which {
				t.Errorf("layer %d: a cache of %d tokens, shape %v: %d slots of %d", i, c.Len(), s, len(ids), which)
			}
		}
		if got, without := m.Desc.LayerTokenBytes(i), m.Desc.Layers[i].Mixer.Kind.TokenBytes(m.Desc.Dims); got-without != int64(rows+keys)*int64(m.Desc.Dims.KVBytes) {
			t.Errorf("layer %d: %d bytes a token, %d without its rows: %d values of %d bytes", i, got, without, rows+keys, m.Desc.Dims.KVBytes)
		}
	}
	if sources != 2 {
		t.Errorf("%d layers make rows: the tiny model has 2", sources)
	}
}

// THE ROWS ARE PICKED ON THE DEVICE.
//
// rows/ is the whole tiny model with 16 index heads, so no two rows of a
// query score the same and a pick is the model's, whatever sorts it. The
// stack picks with the backend's top-k and its mask of the picks, no score
// read back: a token at a time, a prompt, a prompt and a reply, and three
// conversations in a step, on llama.cpp's logits.
func TestDeepSeek41RowsPickedOnTheDevice(t *testing.T) {
	ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 0)
}

// The same with the rows picked on the host: the fixture is held both ways.
func TestDeepSeek41RowsPickedOnTheHost(t *testing.T) {
	hostRowPicks(t)
	ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 0)
}

// Every pick the device makes is the host's of the same scores, slot for
// slot: each index layer, a token at a time and in a prompt, candidate
// blocks and the queries with fewer rows than they may read included.
func TestDeepSeek41sDevicePicksAreTheHosts(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	b.SetScoresF32(true)
	ids := ds41Tokens(t)
	m := ds41Model(t, b, "rows")
	calls, queries, read := 0, 0, 0
	RowPicksSeen = func(layer, offset int, device, host engine.Tensor) {
		calls++
		d, h := b.Floats(device), b.Floats(host)
		L := device.Shape()[0]
		T := len(d) / L
		for i := 0; i < L; i++ {
			queries++
			for s := 0; s < T; s++ {
				if d[i*T+s] == 0 {
					read++
				}
				if d[i*T+s] != h[i*T+s] {
					t.Fatalf("layer %d, the query at %d, slot %d: %v on the device, %v on the host", layer, offset+i, s, d[i*T+s], h[i*T+s])
				}
			}
		}
	}
	t.Cleanup(func() { RowPicksSeen = nil })
	caches := m.NewCaches()
	for i := range ids {
		m.forwardCachedT(b, b.FromInt32(ids[i:i+1], 1), 1, i, caches)
	}
	m.forwardAllT(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.NewCaches())
	t.Logf("%d picks of %d queries, %d slots read: the device's are the host's", calls, queries, read)
	// 3 index layers, 36 forwards of a token and one of 36, less layer 1's
	// first token, whose pair has made no row to pick.
	if calls != 3*37-1 || queries != 3*72-1 {
		t.Errorf("%d picks of %d queries: 110 of 215", calls, queries)
	}
}

// No score is read back for a pick made on the device: a prompt's forward
// is one graph, where the host's picks end a graph at each of the 3 index
// layers to read its scores (AGENTS.md rule 3a asks a step that can be
// recorded: one that reads nothing back).
func TestDeepSeek41sDevicePickReadsNothingBack(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	b.SetScoresF32(true)
	ids := ds41Tokens(t)
	m := ds41Model(t, b, "rows")
	graphs := func(host bool) int64 {
		was := HostRowPicks
		HostRowPicks = host
		defer func() { HostRowPicks = was }()
		caches := m.NewCaches()
		from := ggml.Graphs()
		b.Floats(b.Cast(m.forwardAllT(b, b.FromInt32(ids, len(ids)), len(ids), 0, caches), engine.F32))
		return ggml.Graphs() - from
	}
	device, host := graphs(false), graphs(true)
	t.Logf("a prompt's forward: %d graph(s) with the picks on the device, %d on the host", device, host)
	if device != 1 || host != 4 {
		t.Errorf("%d graphs with the picks on the device and %d on the host: 1, and 1 and one for each of the 3 index layers", device, host)
	}
}

// The plan's working memory of a prompt over compressed rows is what a
// forward is laid out in (AGENTS.md rules 11 and 19): tiny/ (2 index heads,
// the attention's scores most of it) and rows/ (24, the indexer's most of
// it), each read as one chunk of 512 and of 1,024 tokens on ggml's CPU
// backend, take between 0.7 of RowsPromptBytes and all of it; and 4 times
// more for twice the tokens, which is why a plan counts it by itself and
// not by the token. A model without rows (window/) is counted none.
func TestDeepSeek41sPromptMemoryIsThePlans(t *testing.T) {
	if ds41OnDevice {
		t.Skip("the layout measured is the CPU backend's")
	}
	measure := func(dir string, L int) (int64, *Model) {
		b := ggml.New()
		defer b.Close()
		b.SetScoresF32(true)
		m := ds41Model(t, b, dir)
		ids := make([]int32, L)
		for i := range ids {
			ids[i] = int32((i*7 + 3) % m.Cfg.Vocab)
		}
		b.GraphPeak()
		b.Floats(b.Cast(m.forwardAllT(b, b.FromInt32(ids, L), L, 0, m.NewCaches()), engine.F32))
		return b.GraphPeak(), m
	}
	for _, dir := range []string{"tiny", "rows"} {
		var got [2]int64
		for i, L := range []int{512, 1024} {
			var m *Model
			got[i], m = measure(dir, L)
			want := RowsPromptBytes(m.Desc, m.Cfg.NHeads, L, L)
			t.Logf("%s/, a prompt of %d tokens: laid out in %d bytes, the plan's %d (%.2f of it)", dir, L, got[i], want, float64(got[i])/float64(want))
			if got[i] > want || 10*got[i] < 7*want {
				t.Errorf("%s/: a prompt of %d tokens is laid out in %d bytes, the plan counts %d: want 0.7 of it to all of it", dir, L, got[i], want)
			}
			if m.PromptBytes(L) < got[i] {
				t.Errorf("%s/: PromptBytes(%d) is %d, under the %d the forward took", dir, L, m.PromptBytes(L), got[i])
			}
		}
		// The masks and the rows' scores, no longer a head each, leave the
		// linear parts a larger share. To 4.5: on CI's Linux one run of
		// four laid tiny/'s 512 tokens out in 24,968,192 bytes where the
		// others took 26,934,272 (4.28 times; why the layout varies there
		// is not known, 2027-01-01). Each is under the plan, which is the
		// test above.
		if r := float64(got[1]) / float64(got[0]); r < 3.6 || r > 4.5 {
			t.Errorf("%s/: twice the tokens took %.2f times the memory, want 4", dir, r)
		}
	}
	// Where the device has no index op for the model's queries (ggml-cuda:
	// another shape than 128 values in 4, 16, 32 or 64 heads) the three ops
	// hold a score an index head, and the plan counts them (finding 492).
	_, rows := measure("rows", 512)
	op := indexOpCard.Load()
	with := RowsPromptBytes(rows.Desc, rows.Cfg.NHeads, 512, 512)
	indexOpCard.Store(false)
	without := RowsPromptBytes(rows.Desc, rows.Cfg.NHeads, 512, 512)
	indexOpCard.Store(op)
	if rows.Desc.Rows.IndexHeads < 2 || without <= with && op {
		t.Errorf("rows/: the plan counts %d bytes without the index op and %d with it, %d index heads: want more without", without, with, rows.Desc.Rows.IndexHeads)
	}
	_, m := measure("window", 512)
	if n := RowsPromptBytes(m.Desc, m.Cfg.NHeads, 512, 512); n != 0 || RowKeys(m.Desc) != 0 {
		t.Errorf("a model without rows is counted %d bytes of scores, %d keys a row", n, RowKeys(m.Desc))
	}
	if RowsChunk(m.Desc, m.Cfg.NHeads, 2048, 4096, 1) != 2048 {
		t.Error("a model without rows is read in a smaller chunk")
	}
}

// A step of several conversations with compressed rows is one forward,
// recorded and replayed (AGENTS.md rules 3 and 3a): rows/ with the CPU
// backend recording, each conversation's logits those it gets alone, held
// as every other run's.
func TestDeepSeek41RowsInARecordedStep(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu") // the CPU backend records too; a card does by itself
	ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 0)
	if ds41Ran["replay"] == 0 && !ds41OnDeviceWas {
		t.Errorf("no step ran from a recording: %v", ds41Ran)
	}
}

// A STEP'S ROWS ARE ROTATED WHERE THEY LIE (AGENTS.md rule 22, Qwen4's
// RoPERows): the queries, the keys and the attention's output of a step of
// several conversations go to RoPE as the projection left them, a row then
// a head. They were moved heads first and back, a permuted copy each way.
// rows/ and window/ give what they give with the copies (MEMDOORLLM_ROW_ROPE=0),
// recorded and not, and a step of 4 conversations of rows/ takes fewer nodes.
func TestDeepSeek41sStepRotatesItsRowsWhereTheyLie(t *testing.T) {
	for _, replay := range []string{"", "cpu"} {
		for _, on := range []bool{true, false} {
			t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
			was := SetRowRoPE(on)
			ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 0)
			ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 0)
			SetRowRoPE(was)
		}
	}
	nodes := func(on bool) int {
		defer SetRowRoPE(SetRowRoPE(on))
		RoutePicked, RowPicked = nil, nil // ds41Run's, which read its backend's tensors
		ids := ds41Tokens(t)
		b := ggml.New()
		defer b.Close()
		b.SetScoresF32(true)
		m := ds41Model(t, b, "rows")
		b.PinAll()
		const B = 4
		batch := make([][]qwen.LayerCache, B)
		for j := range batch {
			ses := m.NewSession()
			ses.Prefill(b, ids[:3+j], nil)
			batch[j] = ses.Caches
			for _, c := range batch[j] {
				b.Pin(c.Tensors()...)
			}
		}
		d := m.NewBatchDecoder()
		n := 0
		for step := 0; step < 3; step++ {
			next, offsets := make([]int32, B), make([]int, B)
			for j := range next {
				next[j], offsets[j] = ids[3+j+step], 3+j+step
			}
			b.TakeStats()
			d.Step(b, next, offsets, batch)
			n = b.TakeStats().Nodes
			for j := range batch {
				for _, c := range batch[j] {
					b.Pin(c.Tensors()...)
				}
			}
		}
		return n
	}
	with, without := nodes(true), nodes(false)
	t.Logf("a step of 4 conversations of rows/: %d nodes rotated where they lie, %d moved and back", with, without)
	if with >= without {
		t.Errorf("a step rotated where its rows lie takes %d nodes, %d with the copies: want fewer", with, without)
	}
}

// ds41Steps loads dir on a backend of its own, reads B conversations'
// prompts of 3, 4, ... tokens and steps them together n times: every
// step's logits, one after the other, the model, and the last step's
// nodes.
func ds41Steps(t *testing.T, dir string, B, n int) ([]float32, *Model, int) {
	// ds41Run's hooks set a device's picks as the CPU's and read its
	// backend's tensors: on a card they ended this backend's step at
	// "tensor buffer not set" (2027-01-02).
	RoutePicked, RowPicked = nil, nil
	ids := ds41Tokens(t)
	b := ggml.New()
	t.Cleanup(b.Close)
	b.SetScoresF32(true)
	m := ds41Model(t, b, dir)
	b.PinAll()
	batch := make([][]qwen.LayerCache, B)
	for j := range batch {
		ses := m.NewSession()
		ses.Prefill(b, ids[:3+j], nil)
		batch[j] = ses.Caches
		for _, c := range batch[j] {
			b.Pin(c.Tensors()...)
		}
	}
	d := m.NewBatchDecoder()
	var out []float32
	nodes := 0
	for step := 0; step < n; step++ {
		next, offsets := make([]int32, B), make([]int, B)
		for j := range next {
			next[j], offsets[j] = ids[3+j+step], 3+j+step
		}
		b.TakeStats()
		out = append(out, d.Step(b, next, offsets, batch)...)
		nodes = b.TakeStats().Nodes
		for j := range batch {
			for _, c := range batch[j] {
				b.Pin(c.Tensors()...)
			}
		}
	}
	return out, m, nodes
}

// A NORM WITH NO WEIGHT IS THE NORM ALONE (MEMDOORLLM_PLAIN_NORM, AGENTS.md
// rule 22): the Sinkhorn mixers norm the streams before their weights'
// projection, and the model gives that norm no weight. It was the norm by
// a weight of ones, a read of the ones and a product by 1 for every value,
// twice a layer. rows/ and window/ give their references without it,
// recorded and not, and 6 steps of 4 conversations the same bits as with
// the ones.
func TestDeepSeek41sMixerNormsWithoutAWeight(t *testing.T) {
	for _, replay := range []string{"", "cpu"} {
		for _, on := range []bool{true, false} {
			t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
			was := SetPlainNorm(on)
			ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 0)
			ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 0)
			SetPlainNorm(was)
		}
	}
	steps := func(on bool) []float32 {
		defer SetPlainNorm(SetPlainNorm(on))
		out, _, _ := ds41Steps(t, "rows", 4, 6)
		return out
	}
	plain, ones := steps(true), steps(false)
	if len(plain) != len(ones) || len(plain) == 0 {
		t.Fatalf("%d logits with the norm alone, %d by ones", len(plain), len(ones))
	}
	worst := 0.0
	for i := range plain {
		worst = max(worst, math.Abs(float64(plain[i]-ones[i])))
	}
	if worst != 0 && !ds41OnDeviceWas {
		t.Errorf("6 steps of 4 conversations with the norm alone are %g off the norm by ones: want the same bits on the CPU", worst)
	}
	t.Logf("6 steps of 4 conversations: the norm alone %g off the norm by ones", worst)
}

// THE EXPERTS' GATE, UP AND GATED PRODUCT ARE LLAMA.CPP'S NODES
// (MEMDOORLLM_GGML_GLU_FUSE, AGENTS.md rule 22b): two mul_mat_id of one
// input node by one ids node, then ggml's gated-linear op, one after the
// other, which ggml-cuda runs as one kernel. Each product had its own
// reshape of the input and one after it, and nothing matched. The CPU runs
// the same three ops: rows/ and window/ give their references, recorded
// and not, and 6 steps of 4 conversations the same bits as before.
func TestDeepSeek41sExpertsAreLlamaCppsNodes(t *testing.T) {
	for _, replay := range []string{"", "cpu"} {
		t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
		was := ggml.SetGLUFuse(true)
		ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 0)
		ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 0)
		ds41Run(t, "quant", "quant/logits.f32", 0.5, 0.5, 0) // the build's weight types
		ggml.SetGLUFuse(was)
	}
	steps := func(on bool) ([]float32, int) {
		defer ggml.SetGLUFuse(ggml.SetGLUFuse(on))
		out, _, nodes := ds41Steps(t, "rows", 4, 6)
		return out, nodes
	}
	fused, with := steps(true)
	apart, without := steps(false)
	t.Logf("a step of 4 conversations of rows/: %d nodes in llama.cpp's order, %d with the products apart", with, without)
	if with >= without {
		t.Errorf("a step in llama.cpp's nodes takes %d nodes, %d with the products apart: want fewer (one reshape of the input and of the ids for both products)", with, without)
	}
	if len(fused) != len(apart) || len(fused) == 0 {
		t.Fatalf("%d logits in llama.cpp's nodes, %d before", len(fused), len(apart))
	}
	worst := 0.0
	for i := range fused {
		worst = max(worst, math.Abs(float64(fused[i]-apart[i])))
	}
	if worst != 0 && !ds41OnDeviceWas {
		t.Errorf("6 steps of 4 conversations in llama.cpp's nodes are %g off the products apart: want the same bits on the CPU", worst)
	}
	t.Logf("6 steps of 4 conversations: llama.cpp's nodes %g off the products apart", worst)
}

// A LAYER'S PRODUCTS OF ONE INPUT ARE ONE PRODUCT (MEMDOORLLM_JOIN_INPUTS,
// playbook 4.112): the queries' rank, the keys, a row's values and scores
// and the index weights are projections of the layer's input, the queries
// and the index queries of the queries' rank. Loaded as one weight, each
// part reads its columns. A row of a product is computed by itself, so a
// step of 4 conversations gives the logits it gives with the products
// apart, bit for bit on the CPU, and rows/, window/ and tiny/ give their
// references, recorded and not.
func TestDeepSeek41JoinsTheProductsOfOneInput(t *testing.T) {
	for _, replay := range []string{"", "cpu"} {
		t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
		was := qwen.SetJoinInputs(true)
		ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 0)
		ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 0)
		qwen.SetJoinInputs(was)
	}
	step := func(on bool) ([]float32, int) {
		defer qwen.SetJoinInputs(qwen.SetJoinInputs(on))
		out, m, _ := ds41Steps(t, "rows", 4, 6)
		joined := 0
		for _, l := range m.Blocks {
			if a := l.Attn; a != nil && a.Rank != nil {
				parts := []*qwen.QuantLinear{a.Rank.QA, a.Rank.KV, a.Rank.QB}
				if a.rows != nil {
					parts = append(parts, a.rows.WKV, a.rows.WGate, a.rows.WProj, a.rows.WQ)
				}
				for _, p := range parts {
					if p.Joined() {
						joined++
					}
				}
			}
		}
		return out, joined
	}
	with, joined := step(true)
	without, apart := step(false)
	t.Logf("rows/: %d linear layers read a joined product", joined)
	if joined == 0 || apart != 0 {
		t.Fatalf("%d layers joined with the switch on, %d with it off: want some and none", joined, apart)
	}
	if len(with) != len(without) || len(with) == 0 {
		t.Fatalf("%d logits joined, %d apart", len(with), len(without))
	}
	worst := 0.0
	for i := range with {
		worst = max(worst, math.Abs(float64(with[i]-without[i])))
	}
	if worst != 0 && !ds41OnDeviceWas {
		t.Errorf("6 steps of 4 conversations joined are %g off the products apart: want the same bits on the CPU", worst)
	}
	t.Logf("6 steps of 4 conversations: joined %g off the products apart", worst)
}

// A STEP'S KEYS ARE GATHERED AS THE POOLS HOLD THEM (MEMDOORLLM_STEP_HALF_KEYS,
// AGENTS.md rule 22): the window's keys and the picked rows in f16, side by
// side, in place of two gathers widened to f32, a concat and a cast back.
// On the CPU the step has no one op and widens them after: rows/ and
// window/ give what they give with the f32 gathers, recorded and not.
func TestDeepSeek41sStepGathersItsKeysInHalf(t *testing.T) {
	for _, replay := range []string{"", "cpu"} {
		for _, on := range []bool{true, false} {
			t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
			was := SetStepHalfKeys(on)
			ds41Run(t, "rows", "rows/logits.f32", 5e-3, 2e-2, 0)
			ds41Run(t, "window", "window/logits.f32", 5e-3, 2e-2, 0)
			SetStepHalfKeys(was)
		}
	}
}

// A step's nodes do not grow with its conversations (AGENTS.md rule 3):
// rows/ steps 2 and 4 conversations at odd and even positions in graphs of
// the same nodes, to the few a step's routes move them by (window/, with no
// rows, counted 4,608 and 4,620). Run a conversation at a time (the picks
// held to the host's), 4 take twice the nodes of 2: what the count would
// show.
func TestDeepSeek41RowsStepDoesNotGrowWithItsRows(t *testing.T) {
	ids := ds41Tokens(t)
	nodes := func(B int, host bool) int {
		was := HostRowPicks
		HostRowPicks = host
		defer func() { HostRowPicks = was }()
		b := ggml.New()
		defer b.Close()
		b.SetScoresF32(true)
		m := ds41Model(t, b, "rows")
		b.PinAll()
		batch := make([][]qwen.LayerCache, B)
		for j := range batch {
			ses := m.NewSession()
			ses.Prefill(b, ids[:3+j], nil)
			batch[j] = ses.Caches
			for _, c := range batch[j] {
				b.Pin(c.Tensors()...)
			}
		}
		d := m.NewBatchDecoder()
		n := 0
		for step := 0; step < 3; step++ {
			next, offsets := make([]int32, B), make([]int, B)
			for j := range next {
				next[j], offsets[j] = ids[3+j+step], 3+j+step
			}
			b.TakeStats()
			d.Step(b, next, offsets, batch)
			n = b.TakeStats().Nodes // the last step's: the pools are made by then
			for j := range batch {
				for _, c := range batch[j] {
					b.Pin(c.Tensors()...)
				}
			}
		}
		return n
	}
	two, four := nodes(2, false), nodes(4, false)
	aloneTwo, aloneFour := nodes(2, true), nodes(4, true)
	t.Logf("a step's nodes: %d for 2 conversations and %d for 4 in one forward; %d and %d a conversation at a time", two, four, aloneTwo, aloneFour)
	if d := four - two; two == 0 || d > two/50 || -d > two/50 {
		t.Errorf("a step of 4 conversations has %d nodes, of 2 %d: want the same within 2%%", four, two)
	}
	if aloneFour < aloneTwo*3/2 {
		t.Errorf("a conversation at a time, 4 take %d nodes and 2 %d: the count does not show a step that grows", aloneFour, aloneTwo)
	}
}

// Long conversations in a recorded step are the ones read alone (AGENTS.md
// rule 4), past what the 36 reference tokens reach: three conversations of
// rows/ step 150 tokens together, with pools of 16 spare slots made again
// as they fill and the candidate blocks full, and each step's logits are
// held to the same conversation's read as one prompt.
func TestDeepSeek41RowsLongInARecordedStep(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_POOL_SPARE", "16")
	b := ggml.New()
	t.Cleanup(b.Close)
	// Asked of this backend, not of a test that ran before: run alone or
	// first, the test was not skipped on a card (an RTX 5090: 2.25 to 3.4
	// from the read alone, a pick of rows turned at a near tie).
	if b.DeviceTotal() >= 0 {
		t.Skip("near-tied picks part a device's rows from themselves read another way; the CPU backend holds this")
	}
	b.SetScoresF32(true)
	m := ds41Model(t, b, "rows")
	V := m.Cfg.Vocab
	const steps = 150
	starts := []int{2, 7, 12}
	seqs := make([][]int32, len(starts))
	want := make([][]float32, len(starts))
	for j, s := range starts {
		seqs[j] = make([]int32, s+steps)
		for i := range seqs[j] {
			seqs[j][i] = int32((i*(7+2*j) + 3 + j) % V)
		}
		n := len(seqs[j])
		want[j] = b.Floats(b.Cast(m.forwardAllT(b, b.FromInt32(seqs[j], n), n, 0, m.NewCaches()), engine.F32))
	}
	b.PinAll()
	batch := make([][]qwen.LayerCache, len(starts))
	pin := func() {
		for _, cs := range batch {
			for _, c := range cs {
				b.Pin(c.Tensors()...)
			}
		}
	}
	for j, s := range starts {
		ses := m.NewSession()
		ses.Prefill(b, seqs[j][:s], nil)
		batch[j] = ses.Caches
	}
	pin()
	d := m.NewBatchDecoder()
	ran := map[string]int{}
	worst, tops := 0.0, 0
	for step := 0; step < steps; step++ {
		next, offsets := make([]int32, len(starts)), make([]int, len(starts))
		for j, s := range starts {
			next[j], offsets[j] = seqs[j][s+step], s+step
		}
		got := d.Step(b, next, offsets, batch)
		ran[d.Ran()]++
		pin()
		for j, s := range starts {
			g, w := got[j*V:(j+1)*V], want[j][(s+step)*V:(s+step+1)*V]
			gi, wi := 0, 0
			for v := range g {
				worst = math.Max(worst, math.Abs(float64(g[v]-w[v])))
				if g[v] > g[gi] {
					gi = v
				}
				if w[v] > w[wi] {
					wi = v
				}
			}
			// Two top logits nearer than the distance allowed are a tie: which
			// of them a step takes is its rounding (AGENTS.md rule 16; the
			// clamped SwiGLU as one kernel turned one, the furthest logit
			// the same 0.00427).
			if gi != wi && w[wi]-w[gi] > 2*5e-3 {
				tops++
			}
		}
	}
	t.Logf("%d steps of 3 conversations, to %d tokens: %v; the furthest logit %.3g from the conversation read as one prompt, %d top tokens other", steps, starts[2]+steps, ran, worst, tops)
	if worst > 5e-3 || tops != 0 {
		t.Errorf("a step's logits are %.3g from the conversation's read alone (limit 5e-3), %d top tokens other", worst, tops)
	}
	if ran["replay"] < steps/2 {
		t.Errorf("%v: fewer than half the steps ran from a recording", ran)
	}
}

// A CONVERSATION FORKED FROM ANOTHER KEEPS ITS TOKENS WHEN THE OTHER IS CUT
// BACK AND GOES ON. A fork's keys are a view of the source's buffer until
// its first append; a source cut back in place (engine.CacheCutter) would
// write its next tokens over the ones the fork still reads, so a cache that
// was forked is cut by a slice and moves to a buffer of its own. And the
// source's longer cache, which the session lets go at the cut, is not freed
// by a sweep while the fork reads it.
func TestAForkKeepsItsTokensWhenItsSourceIsCutBack(t *testing.T) {
	b := ggml.New()
	defer b.Close()
	b.SetScoresF32(true)
	m := ds41Model(t, b, "window")
	b.PinAll()
	ids := ds41Tokens(t)
	p := qwen.SampleParams{}
	const n, k, gen = 12, 9, 8
	other := append(append([]int32(nil), ids[:4]...), ids[20:28]...) // parts from the prompt at 4
	want := m.NewSession().Generate(b, ids[:n], gen, p)
	wantOther := m.NewSession().Generate(b, other, gen, p)

	src := m.NewSession()
	if got := src.Generate(b, ids[:n], gen, p); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("the source's reply %v, want %v", got, want)
	}
	fork := m.NewSession()
	if !fork.ForkFrom(b, src, ids[:k]) {
		t.Skip("the model's caches are not forked")
	}
	// The source is cut back to 4 tokens and reads 8 others over the ones
	// the fork holds.
	if got := src.Generate(b, other, gen, p); fmt.Sprint(got) != fmt.Sprint(wantOther) {
		t.Errorf("the source cut back replies %v, want %v", got, wantOther)
	}
	if got := fork.Generate(b, ids[:n], gen, p); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("the fork replies %v after its source was cut back, want %v", got, want)
	}
	if fork.Reused != k {
		t.Errorf("the fork reused %d tokens, want %d", fork.Reused, k)
	}
}
