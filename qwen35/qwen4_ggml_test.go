//go:build ggml

package qwen35

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"

	"github.com/guregodevo/memdoorllm/blocks"
	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/ggml"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// THE GGML BACKEND FOLLOWS THE REFERENCE.
//
// The f32 tiny model on ggml (the CPU device here, CUDA on a GPU host).
// ggml's CPU and CUDA kernels round a quantized matmul's input to 8 bits,
// which the reference does not: with the tiny model's random weights that
// is 3% of the values after layer 0 and 7% after layer 3 on the CPU (Metal,
// whose kernels read f32, is at 0.3% and 2.6%), and a block or an expert
// picked otherwise from there. The first four layers, the n-gram embedding
// and the first indexed attention among them, are held to 10%; the run
// goes on to the logits and a generation, which must be numbers.
func TestGGMLMatchesTheReference(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	check := func(name string, got engine.Tensor) {
		t.Helper()
		g, w := b.Floats(got), wantFloats(t, want, name)
		if len(g) != len(w) {
			t.Fatalf("%s: %d values, the reference has %d", name, len(g), len(w))
		}
		d, s := maxDiff(g, w)
		t.Logf("%s: off by %.3g (largest value %.3g)", name, d, s)
		if d > 0.1*s || math.IsNaN(d) {
			t.Errorf("%s: off by %.3g (largest value %.3g)", name, d, s)
		}
	}
	h := m.hyperStreams(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches(), func(i int, h engine.Tensor) {
		if i < 0 {
			check("embed", h)
			return
		}
		if i < 4 {
			check(fmt.Sprintf("layer.%02d", i), h)
		}
	})
	mixed, _ := m.hc.mixer.Forward(b, h)
	for _, v := range b.Floats(m.head(b, mixed)) {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("a logit is %v", v)
		}
	}
	if got := m.NewSession().Generate(b, ids[:8], 24, qwen.SampleParams{}); len(got) != 24 {
		t.Errorf("generated %v, want 24 tokens", got)
	}
}

// ON GGML, QWEN4 IN THE LAYOUT IT IS PUBLISHED IN COMPUTES THE SAME. The
// streams after the last layer are the tiny model's to a norm's rounding;
// the head, its 6-bit codes read in 8, to the kernels' own rounding (4-bit
// and 8-bit weights have one each).
func TestGGMLQwen4AsPublished(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	src := filepath.Join("testdata", "qwen4", "tiny-f32")
	ids := []int32{5, 17, 3, 99, 42, 7, 7, 64, 110, 1, 28, 56, 91, 12, 0, 33, 75, 118, 2, 60, 9, 120, 44, 44}
	run := func(dir string) (mixed, logits []float32) {
		t.Helper()
		st, err := safetensors.OpenModel(dir)
		if err != nil {
			t.Fatal(err)
		}
		defer st.Close()
		cfg, err := qwen.LoadConfig(dir)
		if err != nil {
			t.Fatal(err)
		}
		d, err := blocks.InferDir(dir)
		if err != nil {
			t.Fatal(err)
		}
		if cfg, err = qwen.WidenBits(st, cfg, HostTables(d)); err != nil {
			t.Fatal(err)
		}
		m, err := LoadDescribed(b, st, cfg, d)
		if err != nil {
			t.Fatal(err)
		}
		b.PinAll()
		h := m.hyperStreams(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches(), nil)
		x, _ := m.hc.mixer.Forward(b, h)
		mixed = append(mixed, b.Floats(x)...)
		return mixed, append(logits, b.Floats(m.head(b, x))...)
	}
	mw, lw := run(src)
	mg, lg := run(asPublished(t, src))
	if d, s := maxDiff(mg, mw); d > 1e-4*s || math.IsNaN(d) || s == 0 {
		t.Errorf("the streams mixed are off by %.3g (largest value %.3g)", d, s)
	}
	if d, s := maxDiff(lg, lw); d > 0.05*s || math.IsNaN(d) || s == 0 {
		t.Errorf("the logits are off by %.3g (largest value %.3g)", d, s)
	} else {
		t.Logf("the logits are off by %.3g (largest value %.3g)", d, s)
	}
}

// ON GGML, TOKENS READ IN STEPS GIVE THE LOGITS OF ONE PASS.
//
// The same chunks as on MLX, against the backend's own single pass: what
// the caches carry (keys and values, the indexer's keys and blocks, the
// delta nets' states, the n-gram embedding's rows and tokens) is the same
// on this backend whatever its rounding.
//
// On CUDA the prompt is read as two halves instead. ggml-cuda picks a 4-bit
// matmul's kernel by its rows (AGENTS.md rule 15): up to 8 read the f32
// input, more round it to 8 bits, and the four streams make a chunk of T
// tokens 4·T rows of the mixers; an f32 matmul of several columns runs in
// TF32 where one column does not. On an RTX PRO 6000 (2026-12-15) the tiny
// model's logits were the same bits for chunks of 24 and one pass of 48,
// and for single tokens run twice; single tokens against one pass were off
// by 16%, against pairs by 6%, chunks of 12 against 16 by 3%: random
// weights route and pick blocks on near ties. Which kernel gives each of
// those was not isolated. On an RTX 3090 (82 SMs) the halves too were 5%
// off (#497): the n-gram gate's mean over 4·T rows took 512 threads a row
// below 2 rows an SM, 32 above, until scripts/ggml-patches/reduce-rows.py.
//
// On the CPU the 4-bit weights are not repacked (MEMDOORLLM_GGML_REPACK=0):
// what is held here is what the caches carry, and ggml's repacked kernel
// (q4_K_8x8) is another that rounds a row by the rows read with it on some
// builds. Repacked, GitHub's runner (AMD EPYC 7763, gcc 15.2) gave chunks
// of 6, 7 and 5 up to 12% off one pass, and the same bits not repacked;
// Google Cloud Shell (Intel Xeon, gcc 13.3) the same bits both ways (#558).
// Which of the compiler and the processor parts them was not isolated.
func TestGGMLStepsGiveTheLogitsOfOnePass(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPACK", "0")
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	vocab := m.Cfg.Vocab
	full := b.Floats(m.forwardAllT(b, b.FromInt32(ids, len(ids)), len(ids), 0, m.newCaches()))
	_, scale := maxDiff(full, full)

	caches := m.newCaches()
	chunks, rest := []int{6, 7, 5}, 1
	if b.IsCUDA() {
		chunks, rest = nil, len(ids)/2
	}
	worst := 0.0
	for pos, c := 0, 0; pos < len(ids); c++ {
		n := rest
		if c < len(chunks) {
			n = chunks[c]
		}
		chunk := ids[pos : pos+n]
		got := b.Floats(m.forwardAllT(b, b.FromInt32(chunk, n), n, pos, caches))
		d, _ := maxDiff(got, full[pos*vocab:(pos+n)*vocab])
		worst = math.Max(worst, d)
		if d > stepsTol*scale {
			t.Errorf("tokens %d..%d: off by %.3g from one pass (largest value %.3g)", pos, pos+n-1, d, scale)
		}
		pos += n
	}
	t.Logf("worst %.3g of %.3g", worst, scale)
}

const stepsTol = 2e-3

// THE SELF-CHECK'S SCORE IS THE SAME READ IN PIECES.
//
// In one forward the self-check's long text did not fit beside
// Qwen4-35B-A3B oQ4e on an RTX 5090, and the server never started
// (2026-12-26). NLL reads it in pieces: the score must be that of one pass
// whatever the piece and wherever the scored tokens begin. On the CPU the
// weights are not repacked, as in TestGGMLStepsGiveTheLogitsOfOnePass.
func TestGGMLTheScoreOfATextIsTheSameInPieces(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_REPACK", "0")
	b := ggml.New()
	t.Cleanup(b.Close)
	m, want := loadTiny(t, b, "f32")
	b.PinAll()
	ids := wantInts(t, want, "tokens")
	S := len(ids)
	logits := b.Floats(m.forwardAllT(b, b.FromInt32(ids, S), S, 0, m.newCaches()))
	for _, from := range []int{0, 1, S / 2, S - 1} {
		whole := qwen.MeanNLLFrom(logits, ids, from)
		for _, chunk := range []int{S, S - 1, S / 2, S/2 - 1, 7} {
			got := m.nllIn(b, ids, from, chunk)
			t.Logf("from %d in pieces of %d: %.6f, one pass %.6f", from, chunk, got, whole)
			if !(math.Abs(got-whole) <= stepsTol*math.Abs(whole)) {
				t.Errorf("from %d in pieces of %d: %.6f, one pass %.6f", from, chunk, got, whole)
			}
		}
	}
	if got := m.nllIn(b, ids, S, 7); !math.IsNaN(got) {
		t.Errorf("no token to score: %v, not NaN", got)
	}
}

// THE N-GRAM GATE'S SIGNED ROOT HOLDS FOR A LARGE MATCH.
//
// A published checkpoint's match of a stream with its key reaches 34, the
// tiny model's stays under 1. The first port took the sign as
// clamp(g*1e6, -1, 1), which ggml's Minimum (p - relu(p - q)) rounds to 0,
// 2 or 4 at 3.4e7: Qwen4-35B-A3B followed the reference to layer 0 and was
// 70% off from layer 1 on (RTX 5090, 2026-12-16).
func TestGGMLTheGatesSignedRootHoldsForALargeMatch(t *testing.T) {
	b := ggml.New()
	t.Cleanup(b.Close)
	g := []float32{-1e4, -34, -0.5, -1e-3, 0, 1e-3, 0.5, 34, 1e4}
	got := b.Floats(signedRoot(b, b, b.FromFloats(g, 1, 1, len(g))))
	for i, v := range g {
		want := math.Copysign(math.Sqrt(math.Max(math.Abs(float64(v)), 1e-6)), float64(v))
		if v == 0 {
			want = 0
		}
		if d := math.Abs(float64(got[i]) - want); d > 1e-5*math.Max(1, math.Abs(want)) {
			t.Errorf("the signed root of %g: %g, want %g", v, got[i], want)
		}
	}
}

// A REPLY WHOSE STEPS ARE RECORDED AND REPLAYED IS THE REPLY DECODED PLAINLY.
//
// With the experts on the device the router's choice is an operation, the
// n-gram embedding of a step's token an input each run fills
// (engine.TokenInputs), and the caches ones a recorded step writes in
// place: a session records its decode step and runs it again a token,
// until the context reaches the indexer's budget (engine.StepLimiter),
// where the keys are picked on the host and each step is computed as
// before. The prompt is 8 tokens and the budget 16, so the reply crosses
// it; it must be the tokens of a session that records nothing
// (MEMDOORLLM_GGML_REPLAY=0). The counts say steps were replayed.
func TestGGMLARecordedReplyIsTheReplyDecodedPlainly(t *testing.T) {
	// A plain step reads its caches padded and masked, as the recorded one
	// does: the same sums in the same order on a GPU too (where an exact
	// read rounds otherwise, and the tiny model's near ties part).
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	reply := func(replay string) ([]int32, int) {
		t.Setenv("MEMDOORLLM_GGML_REPLAY", replay)
		b := ggml.New()
		defer b.Close()
		m, want := loadTiny(t, b, "f32")
		b.PinAll()
		ids := wantInts(t, want, "tokens")[:8]
		ran := 0
		countRuns = func() { ran++ }
		defer func() { countRuns = nil }()
		return m.NewSession().Generate(b, ids, 24, qwen.SampleParams{}), ran
	}
	plain, n0 := reply("0")
	recorded, n1 := reply("cpu")
	t.Logf("plain %v (n-gram reads %d)\nrecorded %v (n-gram reads %d)", plain, n0, recorded, n1)
	if fmt.Sprint(plain) != fmt.Sprint(recorded) {
		t.Errorf("the recorded reply differs:\n got %v\nwant %v", recorded, plain)
	}
}

// REPLIES DECODED TOGETHER ARE THE REPLIES DECODED ALONE, on ggml.
//
// TestRepliesDecodedTogetherAreTheRepliesAlone on the ggml backend, with
// the batched step recorded and replayed (MEMDOORLLM_GGML_REPLAY=cpu on the
// CPU device) and computed as usual (0): the keys in pools written at a
// slot a row, the indexer's keys in pools of their own, the states and the
// convolution rows in stacks. The experts are on the device, so that the
// router's choice is an operation of the step. A decode step alone reads
// its caches padded as the recorded one does (MEMDOORLLM_GGML_PADDECODE),
// so the sums are the same ones; a batch of rows may take another matmul
// kernel than one row, so the logits are held to 2e-3.
func TestGGMLRepliesDecodedTogetherAreTheRepliesAlone(t *testing.T) {
	t.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	for _, c := range []struct {
		name, replay   string
		steps, leaveAt int
		mask, move     bool
		pooled         bool
		cells          int
	}{{"recorded, under the budget", "cpu", 6, 3, false, false, false, 0}, {"recorded, past the budget", "cpu", 12, -1, false, false, false, 0}, {"not recorded", "0", 6, 3, false, false, false, 0},
		{"past the budget, the picks made on the device", "cpu", 12, -1, true, false, false, 0},
		// Rows moved into and out of place (MEMDOORLLM_MOVE_ROWS, on for
		// a server of several slots), one reply ending past the budget.
		{"past the budget, the picks made on the device, rows moved, one leaving", "cpu", 12, 10, true, true, false, 0},
		// Each block's key kept in its last slot (MEMDOORLLM_POOLED_KEYS),
		// alone and together: rows crossing blocks at other steps.
		{"past the budget, the blocks' keys kept", "cpu", 12, 10, true, true, true, 0},
		// The keys and values in blocks of one store for all (MEMDOORLLM_CELLS).
		{"past the budget, one store of cells", "cpu", 12, 10, true, true, true, 1024},
		{"past the budget, one store of cells, not recorded", "0", 12, 10, true, true, true, 1024}} {
		t.Run(c.name, func(t *testing.T) {
			t.Setenv("MEMDOORLLM_GGML_REPLAY", c.replay)
			b := ggml.New()
			defer b.Close()
			tol := 2e-3
			if c.mask {
				// The rows past the budget decode together, each row's blocks
				// scored in one product over the pool (SelectRows). On the
				// CPU that is the bits of each row alone. On a GPU the
				// product of B rows over the pool's room takes another
				// kernel than one row's over its length (TF32, AGENTS.md
				// rule 15), and the tiny model's near-equal block scores
				// then pick other blocks: the logits part by more than
				// rounding, so only the CPU is held here.
				if b.DeviceTotal() >= 0 { // not the CPU
					t.Skip("the picks of near-equal blocks part on a GPU (rule 15)")
				}
				t.Setenv("MEMDOORLLM_GGML_INDEX_MASK", "1")
				tol = 0
			}
			if c.move {
				was := engine.MoveRows
				engine.MoveRows = true
				t.Cleanup(func() { engine.MoveRows = was })
			}
			m, want := loadTiny(t, b, "f32")
			if c.pooled && !m.SetPooledKeys(b, true) {
				t.Fatal("the backend cannot keep the blocks' keys")
			}
			if c.cells > 0 && !m.SetCells(b, c.cells) {
				t.Fatal("the model takes no store of cells")
			}
			b.PinAll()
			checkRepliesTogether(t, b, m, wantInts(t, want, "tokens"), c.steps, c.leaveAt, tol)
		})
	}
}

// PROMPTS READ TOGETHER ARE THE PROMPTS READ ALONE, on ggml.
//
// checkPromptsTogether on the ggml backend: four conversations' prompts in
// one forward (Model.PrefillRows), with the fast paths a server turns on
// for the model (the fused projection, the prompt's delta net op, the
// stream ops). On the CPU the bits are the prompts' alone; on a GPU the
// 35 rows of the projections take another matmul kernel than a prompt's
// 5 to 14 (AGENTS.md rule 15), so read together a prompt's logits must
// move less than the GPU's own rounding moves them read alone, measured
// against the CPU's (2e-3 of the largest held on an RTX 5090, not on an
// RTX 3090: 0.003 and, with the fast paths, 0.018, where its rounding of
// a prompt alone is 0.09 to 0.32, #512).
func TestGGMLPromptsReadTogetherAreThePromptsReadAlone(t *testing.T) {
	for _, fast := range []bool{false, true} {
		t.Run(fmt.Sprintf("fast paths %v", fast), func(t *testing.T) {
			if fast {
				for _, k := range []string{"MEMDOORLLM_GGML_GDN_PROMPT", "MEMDOORLLM_GGML_FLASH_PROMPT", "MEMDOORLLM_GGML_HC_OPS", "MEMDOORLLM_GGML_MEAN_POOL", "MEMDOORLLM_GGML_GDN_FUSE", "MEMDOORLLM_GGML_CONV_UPDATE"} {
					t.Setenv(k, "1")
				}
				old := qwen.FuseProjections
				qwen.FuseProjections = true // read when the model loads
				defer func() { qwen.FuseProjections = old }()
			}
			b := ggml.New()
			defer b.Close()
			m, want := loadTiny(t, b, "f32")
			b.PinAll()
			ids := wantInts(t, want, "tokens")
			// On a GPU each prompt alone is also read on the CPU backend,
			// whose f32 sums round as written: the logits the GPU's own
			// rounding is measured against (#512).
			exact := func(cuda bool) [][]float32 {
				if !cuda {
					return nil
				}
				t.Setenv("MEMDOORLLM_GGML_DEVICE", "cpu")
				c := ggml.New()
				defer c.Close()
				t.Setenv("MEMDOORLLM_GGML_DEVICE", "")
				cm, _ := loadTiny(t, c, "f32")
				c.PinAll()
				_, alone := promptsTogether(t, c, cm, ids, true)
				return alone
			}
			checkPromptsTogether(t, b, m, ids, 2e-3, exact)
		})
	}
}
