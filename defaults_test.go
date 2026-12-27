package llm

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
)

// THE FAST PATHS ARE ON BY DEFAULT ONLY WHERE THEY WERE MEASURED BETTER
// (docs/flags.md): the Qwen3.5 family on CUDA; rows kept stacked from 2
// streams and their marks in host memory with them, the prefill of up to 6 waiting
// requests from 6. Inkling 2 on CUDA: the flat conv, short dots and Q8_0
// experts; its rows pooled and fixed, their marks in host memory and the
// rows sampled in parallel from 2 streams. Nothing on Metal, on the CPU, or
// for another family.
// q27Token is the 27B's cache bytes a token as its description counts
// them: 16 attention layers' f16 keys and values, 4 heads of 256.
const q27Token = 16 * 2 * 4 * 256 * 2

func TestTheFastPathsAreOnByDefaultOnlyWhereTheyWereMeasuredBetter(t *testing.T) {
	base := map[string]string{
		"MEMDOORLLM_PARALLEL_SAMPLE": "1", "MEMDOORLLM_GGML_GQA_ROWS": "1", "MEMDOORLLM_FUSE_PROJ": "1", "MEMDOORLLM_GGML_GDN_INPLACE": "1",
		"MEMDOORLLM_GGML_FEWER_COPIES": "1", "MEMDOORLLM_GGML_CONV_UPDATE": "1", "MEMDOORLLM_GGML_GDN_FUSE": "1", "MEMDOORLLM_GGML_GDN_PROMPT": "1", "MEMDOORLLM_GGML_FLASH_PROMPT": "1", "MEMDOORLLM_GGML_GDN_MMA": "1", "MEMDOORLLM_PASS_MARK": "1", "MEMDOORLLM_GGML_EMBED_ROWS": "1", "MEMDOORLLM_GGML_TOPK": "84",
		"MEMDOORLLM_MMQ_FEW": "1", "MEMDOORLLM_GGML_GPU_SAMPLE": "1", "MEMDOORLLM_GPU_PIPE": "1", "MEMDOORLLM_ONE_END_MARK": "1",
	}
	with := func(extra map[string]string) map[string]string {
		m := map[string]string{}
		for k, v := range base {
			m[k] = v
		}
		for k, v := range extra {
			m[k] = v
		}
		return m
	}
	deltaNet, inkling, dense := arch{deltaNet: true, tokenBytes: q27Token}, arch{relAttn: true}, arch{}
	for _, c := range []struct {
		cuda     bool
		model    arch
		parallel int
		want     map[string]string
	}{
		{true, deltaNet, 1, with(nil)},
		{true, deltaNet, 2, with(map[string]string{"MEMDOORLLM_CELLS": "auto", "MEMDOORLLM_SHARE_BLOCKS": "1", "MEMDOORLLM_MOVE_ROWS": "1", "MEMDOORLLM_ROOMY_ROWS": "1", "MEMDOORLLM_HOST_MARKS": "1", "MEMDOORLLM_SLICE_ALWAYS": "1",
			"MEMDOORLLM_FIXED_ROWS": "1", "MEMDOORLLM_HOLD_BY_GATE": "1", "MEMDOORLLM_ROW_PREFIX": "1", "MEMDOORLLM_PREFILL_SLICE": "512", "MEMDOORLLM_GGML_REPLAY_AHEAD": "32"})},
		{true, deltaNet, 12, with(map[string]string{"MEMDOORLLM_PREFILL_ALL": "20", "MEMDOORLLM_CELLS": "auto", "MEMDOORLLM_SHARE_BLOCKS": "1", "MEMDOORLLM_MOVE_ROWS": "1", "MEMDOORLLM_ROOMY_ROWS": "1", "MEMDOORLLM_HOST_MARKS": "1", "MEMDOORLLM_SLICE_ALWAYS": "1",
			"MEMDOORLLM_FIXED_ROWS": "1", "MEMDOORLLM_HOLD_BY_GATE": "1", "MEMDOORLLM_ROW_PREFIX": "1", "MEMDOORLLM_PREFILL_SLICE": "512", "MEMDOORLLM_GGML_REPLAY_AHEAD": "32"})},
		{true, deltaNet, 20, with(map[string]string{"MEMDOORLLM_PREFILL_ALL": "20", "MEMDOORLLM_CELLS": "auto", "MEMDOORLLM_SHARE_BLOCKS": "1", "MEMDOORLLM_MOVE_ROWS": "1", "MEMDOORLLM_ROOMY_ROWS": "1", "MEMDOORLLM_HOST_MARKS": "1", "MEMDOORLLM_SLICE_ALWAYS": "1",
			"MEMDOORLLM_FIXED_ROWS": "1", "MEMDOORLLM_HOLD_BY_GATE": "1", "MEMDOORLLM_ROW_PREFIX": "1", "MEMDOORLLM_PREFILL_SLICE": "512", "MEMDOORLLM_GGML_REPLAY_AHEAD": "32"})},
		{false, deltaNet, 20, map[string]string{}},
		{true, inkling, 1, map[string]string{"MEMDOORLLM_GGML_FLATCONV": "1", "MEMDOORLLM_GGML_SHORTDOTS": "1", "MEMDOORLLM_GGML_REL_FA": "1", "MEMDOORLLM_GGML_MXFP8": "q8_0",
			"MEMDOORLLM_GGML_EXPERT_SCALE": "1", "MEMDOORLLM_INKLING_PROMPT_ROWS": "1", "MEMDOORLLM_MMQ_FEW_ROWS": "40", "MEMDOORLLM_GGML_FLUSH": "8192", "MEMDOORLLM_GGML_CACHE_POOL": "1", "MEMDOORLLM_GGML_MOE_REDUCE": "1", "MEMDOORLLM_GGML_GATES_IN_PLACE": "1", "MEMDOORLLM_MMQ_FEW": "1", "MEMDOORLLM_GGML_REL_TOKENS": "1", "MEMDOORLLM_INKLING_MESSAGE_MIX": "1", "MEMDOORLLM_GGML_SLICE_VIEWS": "1", "MEMDOORLLM_GGML_GRAPH_ZEROS": "1", "MEMDOORLLM_GGML_HOST_ROWS": "1", "MEMDOORLLM_GGML_FAST_FREE": "1", "MEMDOORLLM_IDLE_ROWS_BACK": "1", "MEMDOORLLM_INKLING_FIRST_POW2": "1", "MEMDOORLLM_GGML_CONV_SSM": "1", "MEMDOORLLM_GGML_GATES_SWAP": "1", "MEMDOORLLM_GGML_LOOP_CTRL": "1", "MEMDOORLLM_GGML_THIN_ROWS": "1", "MEMDOORLLM_GGML_GATES_STACK": "1", "MEMDOORLLM_GGML_CONV_PLUS": "1", "MEMDOORLLM_GGML_REL_JOIN": "1", "MEMDOORLLM_GGML_REL_ONE": "1", "MEMDOORLLM_GGML_CAST_VIEWS": "1", "MEMDOORLLM_GGML_KV_WRITE": "1", "MEMDOORLLM_GGML_CELL_ATTN": "1", "MEMDOORLLM_GGML_FLAT_SHIFT_ROWS": "17", "MEMDOORLLM_GGML_TOPK_WARP": "1", "MEMDOORLLM_GGML_ROUTE": "1", "MEMDOORLLM_GGML_ROUTE_ONE": "1", "MEMDOORLLM_GGML_MOE_REDUCE_TEMP": "1", "MEMDOORLLM_GGML_GATE_TAIL": "1", "MEMDOORLLM_GGML_GATE_DOWN": "1", "MEMDOORLLM_GGML_CONV_TAPS": "1", "MEMDOORLLM_GGML_CELL_UNIT": "1", "MEMDOORLLM_GGML_DEPTH_MIX_TEMP": "1", "MEMDOORLLM_GGML_DEPTH_MIX_SPLIT": "48", "MEMDOORLLM_GGML_MMID_VEC_MAX": "4", "MEMDOORLLM_GGML_CONV_ADD": "1", "MEMDOORLLM_INKLING_LAZY_MARKS": "1", "MEMDOORLLM_INKLING_FRESH_TAILS": "1", "MEMDOORLLM_INKLING_KEEP_EMPTY": "1", "MEMDOORLLM_GGML_CONV_WINDOW": "1", "MEMDOORLLM_GGML_FA_LIVE": "1", "MEMDOORLLM_GGML_STAGE_INPUTS": "1", "MEMDOORLLM_GGML_GRAPH_UID": "1", "MEMDOORLLM_MARK_GAP_TOKENS": "64"}},
		{true, inkling, 40, map[string]string{"MEMDOORLLM_GGML_FLATCONV": "1", "MEMDOORLLM_GGML_SHORTDOTS": "1", "MEMDOORLLM_GGML_REL_FA": "1", "MEMDOORLLM_GGML_MXFP8": "q8_0",
			"MEMDOORLLM_GGML_EXPERT_SCALE": "1", "MEMDOORLLM_INKLING_PROMPT_ROWS": "1", "MEMDOORLLM_MMQ_FEW_ROWS": "40", "MEMDOORLLM_GGML_FLUSH": "8192", "MEMDOORLLM_GGML_CACHE_POOL": "1", "MEMDOORLLM_GGML_MOE_REDUCE": "1", "MEMDOORLLM_GGML_GATES_IN_PLACE": "1", "MEMDOORLLM_MMQ_FEW": "1", "MEMDOORLLM_GGML_REL_TOKENS": "1", "MEMDOORLLM_INKLING_MESSAGE_MIX": "1", "MEMDOORLLM_GGML_SLICE_VIEWS": "1", "MEMDOORLLM_GGML_GRAPH_ZEROS": "1", "MEMDOORLLM_GGML_HOST_ROWS": "1", "MEMDOORLLM_GGML_FAST_FREE": "1", "MEMDOORLLM_IDLE_ROWS_BACK": "1", "MEMDOORLLM_INKLING_FIRST_POW2": "1", "MEMDOORLLM_GGML_CONV_SSM": "1", "MEMDOORLLM_GGML_GATES_SWAP": "1", "MEMDOORLLM_GGML_LOOP_CTRL": "1", "MEMDOORLLM_GGML_THIN_ROWS": "1", "MEMDOORLLM_GGML_GATES_STACK": "1", "MEMDOORLLM_GGML_CONV_PLUS": "1", "MEMDOORLLM_GGML_REL_JOIN": "1", "MEMDOORLLM_GGML_REL_ONE": "1", "MEMDOORLLM_GGML_CAST_VIEWS": "1", "MEMDOORLLM_GGML_KV_WRITE": "1", "MEMDOORLLM_GGML_CELL_ATTN": "1", "MEMDOORLLM_GGML_FLAT_SHIFT_ROWS": "17", "MEMDOORLLM_GGML_TOPK_WARP": "1", "MEMDOORLLM_GGML_ROUTE": "1", "MEMDOORLLM_GGML_ROUTE_ONE": "1", "MEMDOORLLM_GGML_MOE_REDUCE_TEMP": "1", "MEMDOORLLM_GGML_GATE_TAIL": "1", "MEMDOORLLM_GGML_GATE_DOWN": "1", "MEMDOORLLM_GGML_CONV_TAPS": "1", "MEMDOORLLM_GGML_CELL_UNIT": "1", "MEMDOORLLM_GGML_DEPTH_MIX_TEMP": "1", "MEMDOORLLM_GGML_DEPTH_MIX_SPLIT": "48", "MEMDOORLLM_GGML_MMID_VEC_MAX": "4", "MEMDOORLLM_GGML_CONV_ADD": "1", "MEMDOORLLM_INKLING_LAZY_MARKS": "1", "MEMDOORLLM_INKLING_FRESH_TAILS": "1", "MEMDOORLLM_INKLING_KEEP_EMPTY": "1", "MEMDOORLLM_GGML_CONV_WINDOW": "1", "MEMDOORLLM_GGML_FA_LIVE": "1", "MEMDOORLLM_GGML_STAGE_INPUTS": "1", "MEMDOORLLM_GGML_GRAPH_UID": "1", "MEMDOORLLM_MARK_GAP_TOKENS": "64",
			"MEMDOORLLM_INKLING_ROWS": "1", "MEMDOORLLM_GGML_REL_FA_POOL": "1", "MEMDOORLLM_FIXED_ROWS": "1", "MEMDOORLLM_INKLING_HOST_MARKS": "1", "MEMDOORLLM_PARALLEL_SAMPLE": "1", "MEMDOORLLM_GGML_TOPK": "256", "MEMDOORLLM_GGML_TOPK_PROBS": "1",
			"MEMDOORLLM_PREFILL_SLICE": "512", "MEMDOORLLM_GGML_EMBED_ROWS": "1", "MEMDOORLLM_GGML_GPU_SAMPLE": "1", "MEMDOORLLM_GPU_PIPE": "1",
			"MEMDOORLLM_INKLING_CELLS": "1", "MEMDOORLLM_INKLING_PERM_ROWS": "1", "MEMDOORLLM_INKLING_PARK": "1"}},
		{false, inkling, 40, map[string]string{}},
		{true, dense, 20, map[string]string{}},
		// Qwen4: the delta net layers' paths of one stream and the router's
		// warp top-k, measured on it as a set; nothing off CUDA.
		{true, arch{hyper: true}, 1, with(map[string]string{"MEMDOORLLM_GGML_TOPK_WARP": "1", "MEMDOORLLM_GGML_MEAN_POOL": "1", "MEMDOORLLM_GGML_INDEX_MASK": "1", "MEMDOORLLM_POOLED_KEYS": "1", "MEMDOORLLM_GGML_SPARSE_DECODE": "1", "MEMDOORLLM_GGML_PROMPT_PICKS": "1", "MEMDOORLLM_GGML_STAGE_INPUTS": "1", "MEMDOORLLM_GGML_EXPERT_SUM": "1", "MEMDOORLLM_MMQ_FEW_ROWS": "40", "MEMDOORLLM_GGML_HC_OPS": "1", "MEMDOORLLM_GGML_LAZY_SLICES": "1"})},
		{false, arch{hyper: true}, 1, map[string]string{}},
		// Several replies: rows moved and the waiting requests begun
		// together; not the Qwen3.5 family's fixed rows, which lost on it.
		{true, arch{hyper: true}, 2, with(map[string]string{"MEMDOORLLM_GGML_TOPK_WARP": "1", "MEMDOORLLM_GGML_MEAN_POOL": "1", "MEMDOORLLM_GGML_INDEX_MASK": "1", "MEMDOORLLM_POOLED_KEYS": "1", "MEMDOORLLM_GGML_SPARSE_DECODE": "1", "MEMDOORLLM_GGML_PROMPT_PICKS": "1", "MEMDOORLLM_GGML_STAGE_INPUTS": "1", "MEMDOORLLM_GGML_EXPERT_SUM": "1", "MEMDOORLLM_MMQ_FEW_ROWS": "40", "MEMDOORLLM_GGML_HC_OPS": "1", "MEMDOORLLM_GGML_LAZY_SLICES": "1", "MEMDOORLLM_MOVE_ROWS": "1", "MEMDOORLLM_CELLS": "auto", "MEMDOORLLM_SHARE_BLOCKS": "1"})},
		{true, arch{hyper: true}, 40, with(map[string]string{"MEMDOORLLM_GGML_TOPK_WARP": "1", "MEMDOORLLM_GGML_MEAN_POOL": "1", "MEMDOORLLM_GGML_INDEX_MASK": "1", "MEMDOORLLM_POOLED_KEYS": "1", "MEMDOORLLM_GGML_SPARSE_DECODE": "1", "MEMDOORLLM_GGML_PROMPT_PICKS": "1", "MEMDOORLLM_GGML_STAGE_INPUTS": "1", "MEMDOORLLM_GGML_EXPERT_SUM": "1", "MEMDOORLLM_MMQ_FEW_ROWS": "40", "MEMDOORLLM_GGML_HC_OPS": "1", "MEMDOORLLM_GGML_LAZY_SLICES": "1", "MEMDOORLLM_MOVE_ROWS": "1", "MEMDOORLLM_CELLS": "auto", "MEMDOORLLM_SHARE_BLOCKS": "1", "MEMDOORLLM_PREFILL_ALL": "20"})},
	} {
		if got := defaultFastPaths(c.cuda, c.model, c.parallel); !reflect.DeepEqual(got, c.want) {
			t.Errorf("cuda %v, %+v, %d streams: %v; want %v", c.cuda, c.model, c.parallel, got, c.want)
		}
	}
}

// TWO ROW GROUPS ARE ON WHERE THEY WERE MEASURED: Qwen4's architecture on
// CUDA over two GPUs, 4 streams and more (finding 432); not on one GPU,
// not for 2 streams, not off CUDA, not for another architecture.
func TestTwoRowGroupsAreOnOverTwoGPUsWhereMeasured(t *testing.T) {
	const k = "MEMDOORLLM_ROW_GROUPS"
	qwen4 := arch{hyper: true}
	if v, on := defaultFastPaths(true, qwen4, 40)[k]; on {
		t.Errorf("one GPU: %s=%s", k, v)
	}
	t.Setenv("MEMDOORLLM_GGML_DEVICES", "2")
	for _, c := range []struct {
		cuda     bool
		model    arch
		parallel int
		want     string
	}{
		{true, qwen4, 40, "2"},
		{true, qwen4, 4, "2"},
		{true, qwen4, 2, ""},
		{false, qwen4, 40, ""},
		{true, arch{deltaNet: true}, 40, ""},
		{true, arch{relAttn: true}, 40, ""},
	} {
		if got := defaultFastPaths(c.cuda, c.model, c.parallel)[k]; got != c.want {
			t.Errorf("cuda %v, %+v, %d streams: %q, want %q", c.cuda, c.model, c.parallel, got, c.want)
		}
	}
}

// THE EXPERTS' SUM AS ADDED ROWS IS ON WHERE IT WAS MEASURED: on CUDA, for a
// model with no family whose config routes 2 to 15 experts a token
// (Nemotron 3.5 Lightning's 6, finding 402), the fused sum's range; not for
// 1 or 16, and for Qwen4's architecture (its 8, finding 452); not for
// another family's model, not off CUDA.
func TestTheExpertsSumIsOnForADescribedModelOfFewExperts(t *testing.T) {
	const k = "MEMDOORLLM_GGML_EXPERT_SUM"
	for _, c := range []struct {
		cuda  bool
		model arch
		want  bool
	}{
		{true, arch{plain: true, routed: 6}, true},
		{true, arch{plain: true, routed: 2}, true},
		{true, arch{plain: true, routed: 15}, true},
		{true, arch{plain: true}, false},
		{true, arch{plain: true, routed: 1}, false},
		{true, arch{plain: true, routed: 16}, false},
		{true, arch{hyper: true, routed: 8}, true},
		{true, arch{deltaNet: true, routed: 8}, false},
		{false, arch{plain: true, routed: 6}, false},
	} {
		for _, n := range []int{1, 19} {
			if got := defaultFastPaths(c.cuda, c.model, n)[k] == "1"; got != c.want {
				t.Errorf("cuda %v, %+v, %d streams: %s on %v, want %v", c.cuda, c.model, n, k, got, c.want)
			}
		}
	}
	if v := defaultFastPaths(true, arch{plain: true}, 35)["MEMDOORLLM_MMQ_FEW_ROWS"]; v != "40" {
		t.Errorf("a plain model's few-row MMQ: %q, want 40", v)
	}
	if a := archOf(qwen.Config{ModelType: "nemotron_h", TopK: 6}, false); a.routed != 6 {
		t.Errorf("experts a token from the config: %+v", a)
	}
}

// A PLAIN MODEL'S WORKING RESERVE IS TWICE ITS SELF-CHECK'S LARGEST BATCH, AT
// MOST WORKINGBYTES: nothing measured leaves workingBytes; Nemotron 3.5
// Lightning's 1,032 MiB on an RTX 3090 (finding 403) leaves more streams and
// tokens beside its 20.6 GB than 4 GB did, a family's model the same.
func TestAPlainModelsWorkingReserveIsItsSelfChecksBatchTwice(t *testing.T) {
	if got := measuredWorking(0); got != 0 {
		t.Errorf("nothing measured: %d", got)
	}
	if got := measuredWorking(1082130432); got != 2164260864 {
		t.Errorf("1,032 MiB: %d", got)
	}
	if got := measuredWorking(3e9); got != int64(workingBytes) {
		t.Errorf("3 GB: %d, want workingBytes", got)
	}
	const device, used = 25.4e9, 20.6e9
	nemo := arch{plain: true, routed: 6, tokenBytes: 6144, stateBytes: 48e6}
	measured := nemo
	measured.working = measuredWorking(1082130432)
	if a, b := defaultStreams(nemo, device, used), defaultStreams(measured, device, used); b <= a {
		t.Errorf("streams with the measured reserve %d, with workingBytes %d", b, a)
	}
	q27 := qwen.Config{Layers: 64, NKVHeads: 4, HeadDim: 256, FullAttnInterval: 4, LinearVHeads: 48}
	dn := arch{deltaNet: true, tokenBytes: q27Token}
	dnMeasured := dn
	dnMeasured.working = 1e9
	if a, b := defaultTokenBudget(dn, q27, 33.7e9, 16054541349), defaultTokenBudget(dnMeasured, q27, 33.7e9, 16054541349); a != b {
		t.Errorf("the delta net budget moved with a working reserve: %d -> %d", a, b)
	}
}

// AN ENV VAR SET DECIDES ITS FAST PATH: MEMDOORLLM_GGML_TOPK=0 and
// MEMDOORLLM_PREFILL_ALL=2 set, their defaults are not applied; the others are.
func TestAnEnvVarSetDecidesItsFastPath(t *testing.T) {
	env := map[string]string{"MEMDOORLLM_GGML_TOPK": "0", "MEMDOORLLM_PREFILL_ALL": "2"}
	lookup := func(k string) (string, bool) { v, ok := env[k]; return v, ok }
	got := unsetFastPaths(defaultFastPaths(true, arch{deltaNet: true, tokenBytes: q27Token}, 20), lookup)
	for k := range env {
		if _, ok := got[k]; ok {
			t.Errorf("%s is set, its default was applied", k)
		}
	}
	if got["MEMDOORLLM_MOVE_ROWS"] != "1" || got["MEMDOORLLM_GGML_CONV_UPDATE"] != "1" {
		t.Errorf("the defaults of unset vars: %v", got)
	}
}

// THE DEFAULTS FOLLOW THE ARCHITECTURE A MODEL'S CONFIG DESCRIBES, NOT ITS
// NAME: every Qwen3.5 config in the cache has delta net layers, whatever its
// size; a config with no linear attention has none.
func TestTheArchitectureIsReadFromTheConfig(t *testing.T) {
	if a := archOf(qwen.Config{ModelType: "qwen3", Layers: 36}, false); a != (arch{}) {
		t.Errorf("a dense model: %+v", a)
	}
	if a := archOf(qwen.Config{ModelType: "inkling2_loop"}, true); a != (arch{relAttn: true}) {
		t.Errorf("Inkling 2: %+v", a)
	}
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--*--Qwen3.5-*", "snapshots", "*"))
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil {
			continue
		}
		if a := archOf(cfg, false); !a.deltaNet || a.relAttn {
			t.Errorf("%s: %+v, want the delta net architecture", dir, a)
		}
		t.Logf("%s: %+v", filepath.Base(filepath.Dir(filepath.Dir(dir))), archOf(cfg, false))
	}
}

// THE STREAMS FOLLOW THE MEMORY LEFT BESIDE THE WEIGHTS: on an RTX 5090
// (33.7 GB as ggml reads it, give or take its last digits) the 27B decodes
// the 20 it was measured at and Inkling 2 Mini its 40; a 48 GB card more, a
// 24 GB card fewer, the CPU and a dense model one.
func TestTheStreamsFollowTheMemoryLeftBesideTheWeights(t *testing.T) {
	deltaNet, inkling := arch{deltaNet: true, tokenBytes: q27Token}, arch{relAttn: true}
	for _, rtx5090 := range []int64{33.65e9, 33.7e9, 33.75e9} {
		if got := defaultStreams(deltaNet, rtx5090, 16054541349); got != 20 {
			t.Errorf("the 27B on an RTX 5090 of %d bytes: %d streams, want 20", rtx5090, got)
		}
		if got := defaultStreams(inkling, rtx5090, 17308326283); got != 40 {
			t.Errorf("Inkling 2 Mini on an RTX 5090 of %d bytes: %d streams, want 40", rtx5090, got)
		}
		// Qwen4-35B-A3B: its weights without the n-gram tables the host keeps.
		if got := defaultStreams(arch{hyper: true}, rtx5090, 19.76e9); got != 40 {
			t.Errorf("Qwen4-35B-A3B on an RTX 5090 of %d bytes: %d streams, want 40", rtx5090, got)
		}
	}
	if got := defaultStreams(deltaNet, 50.9e9, 16054541349); got <= 20 {
		t.Errorf("the 27B on 48 GB: %d streams, want more than on 32", got)
	}
	if got := defaultStreams(deltaNet, 25.3e9, 16054541349); got >= 20 || got < 2 {
		t.Errorf("the 27B on 24 GB: %d streams, want fewer than on 32", got)
	}
	for _, c := range []struct {
		name            string
		a               arch
		device, weights int64
	}{{"the CPU", deltaNet, -1, 16e9}, {"a dense model", arch{}, 33.7e9, 8e9}, {"weights past the device", deltaNet, 25.3e9, 30e9}} {
		if got := defaultStreams(c.a, c.device, c.weights); got != 1 {
			t.Errorf("%s: %d streams, want 1", c.name, got)
		}
	}
}

// THE TOKEN BUDGET IS THE DEVICE'S ROOM FOR KEYS AND VALUES: the 27B on an
// RTX 5090 (33.7 GB as ggml reads it, 16.05 GB of weights) holds ~69k
// tokens, three copies of each (r92); none on the CPU, for Inkling 2 (its
// budget is in bytes), or with no room left.
func TestTheTokenBudgetIsTheDevicesRoomForKeysAndValues(t *testing.T) {
	q27 := qwen.Config{Layers: 64, FullAttnInterval: 4, NKVHeads: 4, HeadDim: 256}
	if got := defaultTokenBudget(arch{deltaNet: true, tokenBytes: q27Token}, q27, 33.7e9, 16054541349); got < 67000 || got > 72000 {
		t.Errorf("the 27B on an RTX 5090: %d tokens, want ~69k", got)
	}
	// EVERY MODEL HAS ONE: a dense model's layers all hold keys and values.
	// Qwen3-8B (36 layers, 8 heads of 128) with 5 GB of weights: ~56k.
	q8 := qwen.Config{Layers: 36, NKVHeads: 8, HeadDim: 128}
	if got := defaultTokenBudget(arch{}, q8, 33.7e9, 5e9); got < 54000 || got > 58000 {
		t.Errorf("a dense model on an RTX 5090: %d tokens, want ~56k", got)
	}
	for _, c := range []struct {
		name            string
		a               arch
		device, weights int64
	}{{"the CPU", arch{deltaNet: true, tokenBytes: q27Token}, -1, 16e9}, {"Inkling 2, budgeted in bytes", arch{relAttn: true}, 33.7e9, 8e9}, {"no room left", arch{deltaNet: true, tokenBytes: q27Token}, 18e9, 16e9}} {
		if got := defaultTokenBudget(c.a, q27, c.device, c.weights); got != 0 {
			t.Errorf("%s: %d tokens, want no budget", c.name, got)
		}
	}
}

// A DEFAULT READ WHERE IT ACTS IS SET IN THE ENV: the ggml switches read at
// each call find the value resolveFastPaths printed. MEMDOORLLM_GGML_REL_FA
// was printed on and read as off (finding 171).
func TestADefaultReadAtEachCallIsInTheEnv(t *testing.T) {
	for k, v := range map[string]string{"MEMDOORLLM_GGML_FLATCONV": "1", "MEMDOORLLM_GGML_SHORTDOTS": "1", "MEMDOORLLM_GGML_MXFP8": "q8_0", "MEMDOORLLM_INKLING_ROWS": "1", "MEMDOORLLM_GGML_REL_FA": "1", "MEMDOORLLM_GGML_REL_FA_POOL": "1",
		"MEMDOORLLM_GGML_EXPERT_SCALE": "1", "MEMDOORLLM_INKLING_PROMPT_ROWS": "1", "MEMDOORLLM_GGML_MOE_REDUCE": "1", "MEMDOORLLM_POOLED_KEYS": "1",
		"MEMDOORLLM_GGML_GATES_IN_PLACE": "1", "MEMDOORLLM_GGML_REL_TOKENS": "1", "MEMDOORLLM_INKLING_MESSAGE_MIX": "1", "MEMDOORLLM_GGML_SLICE_VIEWS": "1", "MEMDOORLLM_GGML_GRAPH_ZEROS": "1", "MEMDOORLLM_GGML_HOST_ROWS": "1", "MEMDOORLLM_GGML_FAST_FREE": "1", "MEMDOORLLM_IDLE_ROWS_BACK": "1", "MEMDOORLLM_INKLING_FIRST_POW2": "1", "MEMDOORLLM_GGML_CONV_SSM": "1", "MEMDOORLLM_GGML_GATES_SWAP": "1", "MEMDOORLLM_GGML_LOOP_CTRL": "1", "MEMDOORLLM_GGML_THIN_ROWS": "1", "MEMDOORLLM_GGML_GATES_STACK": "1", "MEMDOORLLM_GGML_CONV_PLUS": "1", "MEMDOORLLM_GGML_REL_JOIN": "1", "MEMDOORLLM_GGML_REL_ONE": "1", "MEMDOORLLM_GGML_CAST_VIEWS": "1", "MEMDOORLLM_GGML_KV_WRITE": "1", "MEMDOORLLM_GGML_CELL_ATTN": "1", "MEMDOORLLM_GGML_FLAT_SHIFT_ROWS": "17", "MEMDOORLLM_GGML_TOPK_WARP": "1", "MEMDOORLLM_GGML_ROUTE": "1", "MEMDOORLLM_GGML_ROUTE_ONE": "1", "MEMDOORLLM_GGML_MOE_REDUCE_TEMP": "1", "MEMDOORLLM_GGML_GATE_TAIL": "1", "MEMDOORLLM_GGML_GATE_DOWN": "1", "MEMDOORLLM_GGML_CONV_TAPS": "1", "MEMDOORLLM_GGML_CELL_UNIT": "1", "MEMDOORLLM_GGML_DEPTH_MIX_TEMP": "1", "MEMDOORLLM_GGML_DEPTH_MIX_SPLIT": "48", "MEMDOORLLM_GGML_MMID_VEC_MAX": "4", "MEMDOORLLM_GGML_CONV_ADD": "1", "MEMDOORLLM_INKLING_LAZY_MARKS": "1", "MEMDOORLLM_INKLING_FRESH_TAILS": "1", "MEMDOORLLM_INKLING_KEEP_EMPTY": "1", "MEMDOORLLM_GGML_CONV_WINDOW": "1", "MEMDOORLLM_GGML_FA_LIVE": "1", "MEMDOORLLM_GGML_STAGE_INPUTS": "1", "MEMDOORLLM_GGML_GRAPH_UID": "1", "MEMDOORLLM_MARK_GAP_TOKENS": "64", "MEMDOORLLM_GGML_INDEX_MASK": "1"} {
		t.Setenv(k, "")
		os.Unsetenv(k)
		applyFastPath(k, v, 0)
		if got := os.Getenv(k); got != v {
			t.Errorf("%s: the default %s was printed, the env holds %q", k, v, got)
		}
	}
}

// EVERY PATH ASKS THE DEVICE FOR ROOM THE SAME WAY: what it needs and the
// working reserve must be free; a device that does not say (the CPU) has
// room.
func TestDeviceRoomIsWhatIsFreeLessTheWorkingReserve(t *testing.T) {
	old := stackFree
	t.Cleanup(func() { stackFree = old })
	for _, c := range []struct {
		free, need int64
		want       bool
	}{{-1, 1 << 40, true}, {6e9, 1e9, true}, {6e9, 2e9, true}, {6e9, 2e9 + 1, false}, {3e9, 0, false}} {
		stackFree = func(engine.Backend) int64 { return c.free }
		if got := deviceRoom(nil, c.need); got != c.want {
			t.Errorf("%d free, %d needed: room %v, want %v", c.free, c.need, got, c.want)
		}
	}
}

// A model's default draw raises the candidates a step keeps to what it
// needs, and only then: the engine's own penalty adds its window, a draw
// that needs fewer leaves the floor, and a count in the environment stays.
func TestTheDrawSetsTheCandidatesItNeeds(t *testing.T) {
	savedHook, savedNow := ggmlFastPath, candidatesNow
	defer func() { ggmlFastPath, candidatesNow = savedHook, savedNow }()
	got := 0
	ggmlFastPath = func(name string, on bool, n int) {
		if name == "MEMDOORLLM_GGML_TOPK" {
			got = n
		}
	}
	cases := []struct {
		name      string
		now, topK int
		penalty   float32
		env       string
		want      int
	}{
		{"no generation config: top-k 40, the engine's penalty", 84, 40, 0, "", 40 + repeatLastN},
		{"a released top-k of 20 and no penalty", 84, 20, 1, "", 0},
		{"no top-k: no draw on the device", 84, 0, 0, "", 0},
		{"candidates off", 0, 40, 0, "", 0},
		{"set in the environment", 84, 40, 0, "84", 0},
	}
	for _, c := range cases {
		got, candidatesNow = 0, c.now
		if c.env != "" {
			t.Setenv("MEMDOORLLM_GGML_TOPK", c.env)
		}
		if repeatPenalty <= 1 && c.want > c.topK {
			c.want = 0 // the engine's penalty is off here: no window
		}
		DrawCandidates(c.topK, c.penalty)
		if got != c.want {
			t.Errorf("%s: set %d, want %d", c.name, got, c.want)
		}
	}
}

// THE 8-BIT WEIGHTS ARE F16 WHERE THE DEVICE HAS THE ROOM.
//
// f16 takes 15/16 of a byte a value more than 8.5 bits. gpt-oss-20b's 1.7
// billion 8-bit values on a 32 GB card (12.1 GB of weights) are under a
// tenth of the room past the weights: f16, the faster product at 40 rows
// (finding 427). On a 24 GB card they are not, and Qwen3.8-27B-8bit's 27
// billion fit no card as f16: 8.5 bits.
func TestThe8BitWeightsAreF16WhereTheDeviceHasTheRoom(t *testing.T) {
	const gb = 1_000_000_000
	for _, c := range []struct {
		name                    string
		values, device, weights int64
		want                    bool
	}{
		{"gpt-oss-20b on 32 GB", 1_700_000_000, 33_700_000_000, 12_100_000_000, true},
		{"gpt-oss-20b on 24 GB", 1_700_000_000, 24 * gb, 12_100_000_000, false},
		{"Qwen3.5-0.8B-8bit on 32 GB", 750_000_000, 33_700_000_000, 1 * gb, true},
		{"Qwen3.8-27B-8bit on 32 GB", 27 * gb, 33_700_000_000, 29 * gb, false},
		{"no 8-bit weights", 0, 33_700_000_000, 12 * gb, false},
		{"weights past the device", 1 * gb, 24 * gb, 30 * gb, false},
	} {
		if _, got := affine8AsF16(c.values, c.device, c.weights); got != c.want {
			t.Errorf("%s: f16 %v, want %v", c.name, got, c.want)
		}
	}
}

// QWEN4'S STREAMS FIT THE CARD: from its config (23,040 bytes of caches a
// token, 66.2 MB of state) and the memory in use after the self-check, as
// the server printed them (2026-12-21). One RTX 3090, 23.0 of 25.3 GB in
// use: 10, every load served (12 served a burst, 16 failed the engine). Two
// RTX 3090s, 23.4 of 50.6 GB: 40, the most measured. An RTX 5090: 40.
func TestQwen4StreamsFitTheCard(t *testing.T) {
	tok, state := int64(23040), int64(66.2e6)
	for _, c := range []struct {
		name        string
		total, used int64
		want        int
	}{
		{"one RTX 3090", 25.3e9, 23.0e9, 10},
		{"two RTX 3090s", 50.6e9, 23.4e9, 40},
		{"an RTX 5090", 33.7e9, 22.9e9, 40},
		{"full", 25.3e9, 25.3e9, 1},
	} {
		if got := hyperStreams(tok, state, c.total, c.used); got != c.want {
			t.Errorf("%s: %d streams, want %d", c.name, got, c.want)
		}
	}
}

// The store of cells is on where the defaults say so: named among the fast
// paths and not applied, a server printed MEMDOORLLM_CELLS=auto and kept its
// pools.
func TestTheStoreOfCellsIsOnByDefaultForEveryDescribedModel(t *testing.T) {
	for _, a := range []arch{{hyper: true}, {plain: true}, {deltaNet: true}} {
		if v := defaultFastPaths(true, a, 8)["MEMDOORLLM_CELLS"]; v != "auto" {
			t.Errorf("%+v: %q", a, v)
		}
		if v, on := defaultFastPaths(true, a, 1)["MEMDOORLLM_CELLS"]; on {
			t.Errorf("%+v, one reply at a time: %q", a, v)
		}
	}
	t.Setenv("MEMDOORLLM_CELLS", "")
	os.Unsetenv("MEMDOORLLM_CELLS")
	for k, v := range unsetFastPaths(defaultFastPaths(true, arch{hyper: true}, 8), os.LookupEnv) {
		if k == "MEMDOORLLM_CELLS" {
			applyFastPath(k, v, 0)
		}
	}
	if n := qwen35.CellsWanted(); n != qwen35.CellsAuto {
		t.Errorf("%d tokens wanted, not auto's", n)
	}
}

// SHARED BLOCKS ARE ON BY DEFAULT FOR EVERY MODEL IN THE STORE OF CELLS, on
// CUDA from two streams, applied and not only printed; 0 in the environment
// keeps them off. Inkling 2's own store does not share.
func TestSharedBlocksAreOnByDefaultForEveryModelInTheStore(t *testing.T) {
	const k = "MEMDOORLLM_SHARE_BLOCKS"
	old := qwen35.ShareBlocks
	t.Cleanup(func() { qwen35.ShareBlocks = old })
	on := defaultFastPaths(true, arch{hyper: true}, 7)
	if on[k] != "1" {
		t.Fatalf("%s is %q for Qwen4 at 7 streams, want 1", k, on[k])
	}
	for _, a := range []arch{{hyper: true}, {plain: true}, {deltaNet: true}} {
		if v := defaultFastPaths(true, a, 7)[k]; v != "1" {
			t.Errorf("%s is %q for %+v at 7 streams, want 1", k, v, a)
		}
		if _, set := defaultFastPaths(true, a, 1)[k]; set {
			t.Errorf("%s is on for %+v at one stream, which keeps no store", k, a)
		}
		if _, set := defaultFastPaths(false, a, 7)[k]; set {
			t.Errorf("%s is on for %+v off CUDA, which keeps no store", k, a)
		}
	}
	if _, set := defaultFastPaths(true, arch{relAttn: true}, 7)[k]; set {
		t.Errorf("%s is on for Inkling 2, whose store does not share", k)
	}
	off := func(name string) (string, bool) { return "0", name == k }
	if _, set := unsetFastPaths(on, off)[k]; set {
		t.Errorf("%s=0 in the environment did not keep it off", k)
	}
	qwen35.ShareBlocks = false
	applyFastPath(k, "1", 1)
	if !qwen35.ShareBlocks {
		t.Errorf("%s was printed and not applied", k)
	}
}
