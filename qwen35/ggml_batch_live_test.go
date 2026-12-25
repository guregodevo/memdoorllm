//go:build ggml

package qwen35

import (
	"github.com/guregodevo/memdoorllm/envvar"
	"math"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// ggmlModel loads MEMDOORLLM_BATCH_MODEL (default Qwen3.5-0.8B-MLX-4bit) on the
// ggml backend: the GPU with MEMDOORLLM_GGML_DEVICE=gpu.
//
//	MEMDOORLLM_GGML_DEVICE=gpu MEMDOORLLM_BATCH_E2E=1 MEMDOORLLM_BATCH_MODEL=Qwen3.8-27B-4bit go test -tags ggml ./qwen35 -run Batch -v
func ggmlModel(t *testing.T) (*ggml.Backend, *Model) {
	t.Helper()
	if envvar.Getenv("MEMDOORLLM_BATCH_E2E") != "1" {
		t.Skip("set MEMDOORLLM_BATCH_E2E=1 to run")
	}
	// The device is set on the thread that opens it, as the server's engine
	// thread does: a cgo call from another thread failed cudaSetDevice.
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	name := envvar.Getenv("MEMDOORLLM_BATCH_MODEL")
	if name == "" {
		name = "Qwen3.5-0.8B-MLX-4bit"
	}
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--"+name, "snapshots/*"))
	if len(dirs) == 0 {
		t.Skip(name + " not installed")
	}
	cfg, err := qwen.LoadConfig(dirs[0])
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dirs[0])
	if err != nil {
		t.Fatal(err)
	}
	b := ggml.New()
	var m *Model
	if cfg.ModelType == "qwen3_5" {
		var d blocks.Model
		if d, err = blocks.InferDir(dirs[0]); err != nil {
			t.Fatal(err)
		}
		m, err = LoadDescribed(b, st, cfg, d)
	} else {
		// A model with no family, as the engine loads it: its description
		// inferred from the checkpoint, its blocks on this stack. RoPE's
		// layout is the engine's to measure; MEMDOORLLM_BATCH_ROPE_PAIRS=1
		// takes adjacent pairs.
		var d blocks.Model
		if d, err = blocks.InferDir(dirs[0]); err != nil {
			t.Fatal(err)
		}
		cfg.QKNorm, cfg.AttentionBias = d.QKNorm, d.QKVBias
		cfg.RopeTraditional = envvar.Getenv("MEMDOORLLM_BATCH_ROPE_PAIRS") == "1"
		b.SetScoresF32(true) // as the engine opens a model with no family
		m, err = LoadDescribed(b, st, cfg, d)
		if err == nil {
			// What the engine's self-check picks for a model whose
			// checkpoint does not say: MEMDOORLLM_BATCH_NORM_PLUS=1 norms by
			// weight + 1, MEMDOORLLM_BATCH_EMBED_SCALE the embedding's scale.
			// MEMDOORLLM_BATCH_FINAL_PLAIN=1: the last norm by its weight alone.
			m.SetNormOffset(b, envvar.Getenv("MEMDOORLLM_BATCH_NORM_PLUS") == "1")
			m.SetFinalNormPlain(envvar.Getenv("MEMDOORLLM_BATCH_FINAL_PLAIN") == "1")
			// MEMDOORLLM_BATCH_QK_AFTER_ROPE=1: q and k normed after RoPE;
			// MEMDOORLLM_BATCH_GLOBAL_NOROPE=1: the layers reading every key
			// do not rotate.
			m.SetQKNormAfterRope(envvar.Getenv("MEMDOORLLM_BATCH_QK_AFTER_ROPE") == "1")
			// MEMDOORLLM_BATCH_NOROPE=1: no attention rotates;
			// MEMDOORLLM_BATCH_MAMBA_WHOLE=1: Mamba-2's norm over every channel.
			m.SetNoRope(envvar.Getenv("MEMDOORLLM_BATCH_GLOBAL_NOROPE") == "1", envvar.Getenv("MEMDOORLLM_BATCH_NOROPE") == "1")
			m.SetMambaNormWhole(b, envvar.Getenv("MEMDOORLLM_BATCH_MAMBA_WHOLE") == "1")
			if v := envvar.Getenv("MEMDOORLLM_BATCH_VALUES_NORMED"); v != "" {
				m.SetNormedValues(b, true, v == "unscaled")
			}
			m.KeepNormOffset()
			if s, err := strconv.ParseFloat(envvar.Getenv("MEMDOORLLM_BATCH_EMBED_SCALE"), 32); err == nil {
				m.SetEmbedScale(float32(s))
			}
		}
	}
	if err != nil {
		t.Fatal(err)
	}
	b.PinAll() // the weights into their buffers, as the engine does at the load
	return b, m
}

// A BATCHED DECODE STEP IS EACH CONVERSATION'S OWN STEP, on ggml.
//
// Three conversations of different lengths decode two tokens, batched and
// one at a time. A batch of rows may take another matmul kernel than one
// row, so the logits are compared to a tolerance and must pick the same
// token.
func TestABatchedStepIsEachConversationsOwnStepOnGGML(t *testing.T) {
	b, m := ggmlModel(t)
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}}
	steps := [][]int32{{264, 30, 279}, {1879, 11, 315}}
	sessions := func() ([][]qwen.LayerCache, []int) {
		caches := make([][]qwen.LayerCache, len(prompts))
		offsets := make([]int, len(prompts))
		for j, p := range prompts {
			s := m.NewSession()
			s.Prefill(b, p, nil)
			caches[j], offsets[j] = s.Caches, len(p)
		}
		return caches, offsets
	}
	own, ownOff := sessions()
	batch, batchOff := sessions()
	// The caches are pinned, as the engine pins its slots': moving rows
	// (engine.MoveRows) sweeps what is not.
	pin := func(caches [][]qwen.LayerCache) {
		for _, cs := range caches {
			for _, c := range cs {
				b.Pin(c.Tensors()...)
			}
		}
	}
	pin(own)
	pin(batch)
	for n, ids := range steps {
		got := b.Floats(m.ForwardBatch(b, ids, batchOff, batch))
		V := len(got) / len(ids)
		for j := range prompts {
			want := b.Floats(m.forwardCachedT(b, b.FromInt32(ids[j:j+1], 1), 1, ownOff[j], own[j]))
			pin(own[j : j+1])
			row := got[j*V : (j+1)*V]
			maxDiff, wantTop, gotTop := 0.0, 0, 0
			for i := range want {
				if d := math.Abs(float64(want[i] - row[i])); d > maxDiff {
					maxDiff = d
				}
				if want[i] > want[wantTop] {
					wantTop = i
				}
				if row[i] > row[gotTop] {
					gotTop = i
				}
			}
			t.Logf("step %d, conversation %d: max |diff| %.4f, top %d / %d", n, j, maxDiff, gotTop, wantTop)
			if gotTop != wantTop || maxDiff > 1 {
				t.Errorf("step %d, conversation %d: batched top %d, own %d, max |diff| %.4f", n, j, gotTop, wantTop, maxDiff)
			}
			ownOff[j]++
			batchOff[j]++
		}
	}
}

// Not a check: tokens per second of a batched decode step, B conversations
// (MEMDOORLLM_BATCH_SIZES, default 1,4,8,16,32) at a short prompt.
func TestBatchedDecodeSpeedOnGGML(t *testing.T) {
	b, m := ggmlModel(t)
	sizes := []int{1, 4, 8, 16, 32}
	if v := envvar.Getenv("MEMDOORLLM_BATCH_SIZES"); v != "" {
		sizes = nil
		for _, f := range strings.Split(v, ",") {
			if n, err := strconv.Atoi(f); err == nil {
				sizes = append(sizes, n)
			}
		}
	}
	prompt := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13}
	for _, B := range sizes {
		caches := make([][]qwen.LayerCache, B)
		offsets := make([]int, B)
		ids := make([]int32, B)
		for j := range caches {
			s := m.NewSession()
			s.Prefill(b, prompt, nil)
			caches[j], offsets[j], ids[j] = s.Caches, len(prompt), 264
		}
		b.Floats(m.ForwardBatch(b, ids, offsets, caches)) // first step: kernels and buffers
		for j := range offsets {
			offsets[j]++
		}
		const steps = 10
		start := time.Now()
		for n := 0; n < steps; n++ {
			b.Floats(m.ForwardBatch(b, ids, offsets, caches))
			for j := range offsets {
				offsets[j]++
			}
		}
		el := time.Since(start).Seconds()
		t.Logf("B=%2d: %.1f ms a step, %.0f tok/s", B, 1000*el/steps, float64(B*steps)/el)
	}
}

// A RECORDED BATCHED STEP IS EACH CONVERSATION'S OWN STEP.
//
// Three conversations decode six tokens through a BatchDecoder with
// replay on: the first step stacks the recurrent states, the second is
// recorded, the rest replay it. Each step's logits are compared with each
// conversation decoded on its own, reading the caches padded as a
// recorded step does (MEMDOORLLM_GGML_PADDECODE).
func TestARecordedBatchedStepIsEachConversationsOwnStepOnGGML(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "1")
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	b, m := ggmlModel(t)
	recordedBatchedSteps(t, b, m, nil)
}

// CONVERSATIONS JOINED AHEAD DECODE ON ONE STACK, on ggml.
//
// With MEMDOORLLM_MOVE_ROWS=1 the conversations' states are stacked and their
// keys and values pooled before the first batched step (joinAhead). The
// first step runs plain and writes the new states over the stacks, the
// second is recorded carrying them as they are: every step decodes on the
// same stack, and each step is still each conversation's own.
func TestConversationsJoinedAheadDecodeOnOneStackOnGGML(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "cpu")
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	was := engine.MoveRows
	engine.MoveRows = true
	t.Cleanup(func() { engine.MoveRows = was })
	b, m := ggmlModel(t)
	var stacks []engine.Tensor
	first := recordedBatchedSteps(t, b, m, func(batch [][]qwen.LayerCache) {
		for _, c := range batch[0] {
			if lc, ok := c.(*LinearCache); ok && lc.lent != nil {
				stacks = append(stacks, lc.lent.state)
				return
			}
		}
		stacks = append(stacks, nil)
	})
	if first != 1 {
		t.Errorf("the first recorded step is step %d; want 1, after one plain step", first)
	}
	for n, s := range stacks {
		if s == nil || s != stacks[0] {
			t.Errorf("after step %d the first recurrent layer's stack is %p; want the one of step 0, %p", n, s, stacks[0])
		}
	}
}

// recordedBatchedSteps decodes three conversations of different lengths
// six tokens, batched and one at a time, and checks the batched logits
// against each conversation's own: a batch of rows may take another matmul
// kernel than one row, so to a tolerance, and the same token. It returns
// the first step that ran recorded (-1 for none, an error). after, when
// set, sees the batch's caches after each step.
func recordedBatchedSteps(t *testing.T, b *ggml.Backend, m *Model, after func([][]qwen.LayerCache)) int {
	t.Helper()
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}}
	toks := [][]int32{{264, 30, 279}, {1879, 11, 315}, {13, 264, 30}, {315, 1879, 11}, {30, 13, 264}, {11, 315, 1879}}
	sessions := func() ([][]qwen.LayerCache, []int) {
		caches := make([][]qwen.LayerCache, len(prompts))
		offsets := make([]int, len(prompts))
		for j, p := range prompts {
			s := m.NewSession()
			s.Prefill(b, p, nil)
			caches[j], offsets[j] = s.Caches, len(p)
		}
		return caches, offsets
	}
	own, ownOff := sessions()
	batch, batchOff := sessions()
	d := m.NewBatchDecoder()
	first := -1
	for n, ids := range toks {
		got := d.Step(b, ids, batchOff, batch)
		if first < 0 && d.step != nil {
			first = n
		}
		if after != nil {
			after(batch)
		}
		V := len(got) / len(ids)
		for j := range prompts {
			want := b.Floats(m.forwardCachedT(b, b.FromInt32(ids[j:j+1], 1), 1, ownOff[j], own[j]))
			row := got[j*V : (j+1)*V]
			maxDiff, wantTop, gotTop := 0.0, 0, 0
			for i := range want {
				if dd := math.Abs(float64(want[i] - row[i])); dd > maxDiff {
					maxDiff = dd
				}
				if want[i] > want[wantTop] {
					wantTop = i
				}
				if row[i] > row[gotTop] {
					gotTop = i
				}
			}
			t.Logf("step %d (recorded: %v), conversation %d: max |diff| %.4f, top %d / %d", n, d.step != nil, j, maxDiff, gotTop, wantTop)
			if gotTop != wantTop || maxDiff > 1 {
				t.Errorf("step %d, conversation %d: batched top %d, own %d, max |diff| %.4f", n, j, gotTop, wantTop, maxDiff)
			}
			ownOff[j]++
			batchOff[j]++
		}
	}
	if d.step == nil {
		t.Error("no step was recorded")
	}
	d.Settle()
	for j, cs := range batch {
		for _, c := range cs {
			if c.Len() != batchOff[j] {
				t.Fatalf("conversation %d: a cache holds %d tokens after Settle, want %d", j, c.Len(), batchOff[j])
			}
		}
	}
	return first
}

// Not a check: tokens per second of BatchDecoder steps with replay on.
func TestRecordedBatchedDecodeSpeedOnGGML(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPLAY", "1")
	b, m := ggmlModel(t)
	sizes := []int{1, 4, 8, 16, 32}
	if v := envvar.Getenv("MEMDOORLLM_BATCH_SIZES"); v != "" {
		sizes = nil
		for _, f := range strings.Split(v, ",") {
			if n, err := strconv.Atoi(f); err == nil {
				sizes = append(sizes, n)
			}
		}
	}
	prompt := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13}
	for _, B := range sizes {
		caches := make([][]qwen.LayerCache, B)
		offsets := make([]int, B)
		ids := make([]int32, B)
		for j := range caches {
			s := m.NewSession()
			s.Prefill(b, prompt, nil)
			caches[j], offsets[j], ids[j] = s.Caches, len(prompt), 264
		}
		d := m.NewBatchDecoder()
		for n := 0; n < 2; n++ { // a plain step stacks the states, the next records
			d.Step(b, ids, offsets, caches)
			for j := range offsets {
				offsets[j]++
			}
		}
		const steps = 20
		start := time.Now()
		for n := 0; n < steps; n++ {
			d.Step(b, ids, offsets, caches)
			for j := range offsets {
				offsets[j]++
			}
		}
		el := time.Since(start).Seconds()
		t.Logf("B=%2d: %.1f ms a step, %.0f tok/s (replayed: %v)", B, 1000*el/steps, float64(B*steps)/el, d.step != nil)
		d.Settle()
	}
}

// GREEDY REPLIES DECODED TOGETHER ARE THE REPLIES DECODED ALONE.
//
// Three prompts decode 32 tokens greedily, each on its own session one
// token at a time, and together through a BatchDecoder; at step 12 the
// second leaves the batch (its caches taken back, Settle first), and the
// other two go on as a batch of two. Both read the caches padded and
// masked the same way (MEMDOORLLM_GGML_PADDECODE), so the tokens must agree.
// MEMDOORLLM_GGML_REPLAY is the caller's: run it with 0 and 1.
func TestGreedyRepliesDecodedTogetherAreTheRepliesAloneOnGGML(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	b, m := ggmlModel(t)
	prompts := [][]int32{{785, 6722, 315, 9625, 374}, {9707, 11, 1879}, {40, 1079, 264, 2632, 315, 279, 1879, 13}}
	const steps, leaveAt = 32, 12
	argmax := func(v []float32) int32 {
		best := 0
		for i := range v {
			if v[i] > v[best] {
				best = i
			}
		}
		return int32(best)
	}
	alone := make([][]int32, len(prompts))
	aloneLogits := make([][][]float32, len(prompts))
	for j, p := range prompts {
		s := m.NewSession()
		logits := s.Prefill(b, p, nil)
		tok, off := argmax(logits), len(p)
		for n := 0; n < steps; n++ {
			alone[j] = append(alone[j], tok)
			l := b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{tok}, 1), 1, off, s.Caches))
			aloneLogits[j] = append(aloneLogits[j], l)
			tok = argmax(l)
			off++
		}
	}
	caches := make([][]qwen.LayerCache, len(prompts))
	offsets := make([]int, len(prompts))
	toks := make([]int32, len(prompts))
	for j, p := range prompts {
		s := m.NewSession()
		toks[j], caches[j], offsets[j] = argmax(s.Prefill(b, p, nil)), s.Caches, len(p)
	}
	rows := []int{0, 1, 2}
	together := make([][]int32, len(prompts))
	d := m.NewBatchDecoder()
	for n := 0; n < steps; n++ {
		if n == leaveAt {
			d.Settle()
			for _, c := range caches[1] { // conversation 1 leaves: its caches back as its own
				switch c := c.(type) {
				case *LinearCache:
					c.own()
				case *qwen.KVCache:
					c.Own()
				}
			}
			rows = []int{0, 2}
		}
		ids := make([]int32, len(rows))
		offs := make([]int, len(rows))
		cs := make([][]qwen.LayerCache, len(rows))
		for i, j := range rows {
			together[j] = append(together[j], toks[j])
			ids[i], offs[i], cs[i] = toks[j], offsets[j], caches[j]
		}
		got := d.Step(b, ids, offs, cs)
		V := len(got) / len(rows)
		for i, j := range rows {
			row := got[i*V : (i+1)*V]
			if toks[j] == alone[j][n] {
				maxDiff := 0.0
				for k := range row {
					maxDiff = math.Max(maxDiff, math.Abs(float64(row[k]-aloneLogits[j][n][k])))
				}
				if maxDiff > 0 {
					t.Logf("step %d, conversation %d (row %d of %d): max |diff| %.4f", n, j, i, len(rows), maxDiff)
				}
			}
			toks[j] = argmax(row)
			offsets[j]++
		}
	}
	for j := range prompts {
		n := len(together[j])
		same := 0
		for same < n && together[j][same] == alone[j][same] {
			same++
		}
		t.Logf("conversation %d: %d of %d tokens the same", j, same, n)
		if same != n {
			t.Errorf("conversation %d parts at token %d: together %v, alone %v", j, same, together[j][same:min(n, same+4)], alone[j][same:min(n, same+4)])
		}
	}
}

// FUSED PROJECTIONS GIVE THE LOGITS OF THE PARTS, on ggml.
//
// With MEMDOORLLM_FUSE_PROJ=1 a layer's projections of one input are loaded as one
// layer and read in one matmul; the logits of a prompt and of the next token
// are the ones the separate projections give.
func TestFusedProjectionsGiveTheLogitsOfTheParts(t *testing.T) {
	ids := []int32{785, 6722, 315, 9625, 374, 9707, 11, 1879}
	logits := func(fused bool) ([]float32, []float32, *Model) {
		was := qwen.FuseProjections
		qwen.FuseProjections = fused
		defer func() { qwen.FuseProjections = was }()
		b, m := ggmlModel(t)
		s := m.NewSession()
		first := s.Prefill(b, ids, nil)
		next := b.Floats(m.forwardCachedT(b, b.FromInt32([]int32{264}, 1), 1, len(ids), s.Caches))
		return first, next, m
	}
	wantP, wantN, _ := logits(false)
	gotP, gotN, m := logits(true)
	fusedLinear, fusedAttn, fusedMLP := false, false, false
	for _, bl := range m.Blocks {
		fusedLinear = fusedLinear || (bl.Linear != nil && bl.Linear.InAll != nil)
		fusedAttn = fusedAttn || (bl.Attn != nil && bl.Attn.QKV != nil)
		fusedMLP = fusedMLP || bl.FFN.GateUp != nil
	}
	if !fusedLinear || !fusedAttn || !fusedMLP {
		t.Fatalf("fused: linear %v, attention %v, MLP %v; want all", fusedLinear, fusedAttn, fusedMLP)
	}
	for _, c := range []struct {
		name      string
		got, want []float32
	}{{"prompt", gotP, wantP}, {"next token", gotN, wantN}} {
		maxDiff, gotTop, wantTop := 0.0, 0, 0
		for i := range c.want {
			maxDiff = max(maxDiff, math.Abs(float64(c.got[i]-c.want[i])))
			if c.got[i] > c.got[gotTop] {
				gotTop = i
			}
			if c.want[i] > c.want[wantTop] {
				wantTop = i
			}
		}
		t.Logf("%s: max |diff| %.6f, top %d / %d", c.name, maxDiff, gotTop, wantTop)
		if gotTop != wantTop || maxDiff > 1e-3 {
			t.Errorf("%s: fused top %d, parts %d, max |diff| %.6f", c.name, gotTop, wantTop, maxDiff)
		}
	}
}
