// Package hostfit is the domain model for "which local model fits this machine,
// and how well". It answers two questions in one place — what `memdoorllm pull`
// installs with no name, and the traffic-light the /model picker shows — so the RAM
// tiers live once instead of being re-derived per call site.
//
// It deliberately has NO dependency on the cgo inference engine: whether the
// host is accelerated (an MLX/GPU backend) is detected by the caller and passed
// in, keeping this package pure and testable.
package hostfit

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

// Host is the machine an LLM runs on: its RAM decides which models fit.
type Host struct {
	RAMGiB int
}

// Detect reads the machine's installed RAM (Linux /proc/meminfo MemTotal, macOS
// and other BSD via `sysctl hw.memsize`).
func Detect() (Host, error) {
	gib, err := ramGiB()
	if err != nil {
		return Host{}, err
	}
	return Host{RAMGiB: gib}, nil
}

// Recommend returns the mlx-community model name best suited to this host — the
// single source of truth for "what should I run here". The tiers are by RAM
// on every backend: a machine with no GPU runs the same model, slower (a 1.7B
// on four cores read a coder prompt at 15 tokens a second and called no tool).
func (h Host) Recommend() string { return h.Candidates()[0] }

// tiers are the models Recommend picks from, largest first, each with the
// RAM it needs.
var tiers = []struct {
	minGiB int
	name   string
}{
	// Qwen3.8-27B is the model Memdoor's published result ran on (a team
	// of five, LiveCodeBench Hard, 2026-10). 15 GiB of weights at 4-bit;
	// a hybrid with 16 full-attention layers of 64, so its KV cache is
	// 2 GiB at 32K tokens, 8 GiB at 128K. On a 32 GB Mac the GPU may wire
	// about 24 GiB: the weights and a 32K context fit, and the older
	// Qwen3-14B it replaces lost a generation for no room gained.
	{32, "Qwen3.8-27B-4bit"},
	// Qwen3.5-9B replaced Qwen3-8B as the 16 GB default (2026-09-01): the
	// hybrid linear-attention stack decodes FASTER in this engine (11.5 vs
	// 8 tok/s measured) and only every 4th layer grows a KV cache, so long
	// contexts cost far less memory.
	{16, "Qwen3.5-9B-MLX-4bit"},
	{0, "Qwen3-4B-Instruct-2507-4bit"},
}

// Candidates is the model Recommend picks, then the smaller tiers, for a
// disk without room for the first.
func (h Host) Candidates() []string {
	var out []string
	for _, t := range tiers {
		if h.RAMGiB >= t.minGiB || len(out) > 0 {
			out = append(out, t.name)
		}
	}
	return out
}

// Fit rates how well a model runs on a host.
type Fit int

const (
	FitUnknown Fit = iota // size couldn't be determined (e.g. an embedding model)
	FitGood               // runs comfortably — at or below what this host should run
	FitTight              // fits but bandwidth-bound / little headroom
	FitTooBig             // won't fit this RAM well
)

// Flag is the traffic-light glyph (two-cell width preserved for unknown so a
// model list stays aligned).
func (f Fit) Flag() string {
	switch f {
	case FitGood:
		return "🟢"
	case FitTight:
		return "🟡"
	case FitTooBig:
		return "🔴"
	default:
		return "  "
	}
}

// Rate rates a model on this host by comparing its parameter size to the size
// this host is recommended to run (Recommend, which already bakes in headroom
// for the KV cache + OS): at or below → Good, up to ~2× → Tight, beyond →
// TooBig. Returns FitUnknown when the model name carries no parameter count
// (embedding/ASR models), so callers don't flag a non-chat model.
func (h Host) Rate(modelName string) Fit {
	p := ParamsB(modelName)
	if p <= 0 {
		return FitUnknown
	}
	rec := ParamsB(h.Recommend())
	if rec <= 0 {
		return FitUnknown
	}
	switch {
	case p <= rec:
		return FitGood
	case p <= rec*2:
		return FitTight
	default:
		return FitTooBig
	}
}

// paramsRe matches the first "<n>B" / "<n.n>B" parameter token in a model name,
// e.g. Qwen3-8B-4bit → 8, Qwen2.5-0.5B → 0.5, Qwen3-30B-A3B → 30 (total, not
// the active-expert count).
var paramsRe = regexp.MustCompile(`(\d+(?:\.\d+)?)[Bb](?:[^a-zA-Z]|$)`)

// namedParamsB are the parameter counts, in billions, of chat models whose
// names carry none, by lower-case prefix. Inkling 2 Mini has 26.4B (3.4B
// active a token): 16.1 GB at 4-bit, the size of Qwen3.8-27B.
var namedParamsB = map[string]float64{
	"inkling-2-mini": 26.4,
}

// ParamsB extracts a model's parameter count in billions from its name, or 0
// when the name carries none.
func ParamsB(name string) float64 {
	if i := strings.LastIndexByte(name, '/'); i >= 0 {
		name = name[i+1:] // the organization is no part of the size
	}
	m := paramsRe.FindStringSubmatch(name)
	if m == nil {
		lower := strings.ToLower(name)
		for prefix, b := range namedParamsB {
			if strings.HasPrefix(lower, prefix) {
				return b
			}
		}
		return 0
	}
	v, _ := strconv.ParseFloat(m[1], 64)
	return v
}

// InstalledModel is one locally-cached mlx-community model.
type InstalledModel struct {
	Name      string // bare model name, e.g. "Qwen3-8B-4bit"
	SizeBytes int64  // on-disk size of the snapshot
	Path      string // snapshot directory
}

// ListInstalled returns the mlx-community models in the local HuggingFace cache,
// de-duplicated by name (first snapshot wins). The single inventory source the
// CLI (`llm list`) and the TUI (/model) both read, so neither re-globs by hand.
func ListInstalled() ([]InstalledModel, error) {
	// Every publisher's snapshots in the cache, DefaultOrg's first: with no
	// model named, the first installed is served.
	all, _ := filepath.Glob(filepath.Join(CacheDir(), "models--*--*/snapshots/*"))
	var matches, others []string
	for _, m := range all {
		if strings.HasPrefix(filepath.Base(filepath.Dir(filepath.Dir(m))), "models--"+DefaultOrg+"--") {
			matches = append(matches, m)
		} else {
			others = append(others, m)
		}
	}
	matches = append(matches, others...)
	out := make([]InstalledModel, 0, len(matches))
	seen := map[string]bool{}
	for _, dir := range matches {
		name := nameFromPath(dir)
		if name == "" || seen[name] || IsEmbeddingModel(name) || !hasWeights(dir) {
			continue
		}
		seen[name] = true
		out = append(out, InstalledModel{Name: name, SizeBytes: dirSize(dir), Path: dir})
	}
	return out, nil
}

// hasWeights reports whether a snapshot holds its weights whole: a
// download that stopped at the config, or between two shards, leaves a
// directory that lists but cannot load. A file still being fetched (.part)
// or a shard missing from its "-of-N" set means not yet: gpt-oss-20b's pull
// stopped in its second of three shards and was listed as installed
// (2026-12-20).
func hasWeights(dir string) bool {
	w, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(w) == 0 {
		// No safetensors: a build in GGUF (llm.Open reads its one build),
		// its files a set as well. A vision tower's file alone is no model.
		g, _ := filepath.Glob(filepath.Join(dir, "*.gguf"))
		for _, f := range g {
			if !strings.HasPrefix(filepath.Base(f), "mmproj") {
				w = append(w, f)
			}
		}
	}
	if len(w) == 0 {
		return false
	}
	if p, _ := filepath.Glob(filepath.Join(dir, "*.part")); len(p) > 0 {
		return false
	}
	have := map[string]bool{}
	for _, f := range w {
		have[filepath.Base(f)] = true
	}
	for _, f := range w {
		m := shardName.FindStringSubmatch(filepath.Base(f))
		if m == nil {
			continue
		}
		n, _ := strconv.Atoi(m[3])
		for k := 1; k <= n; k++ {
			if !have[fmt.Sprintf("%s%0*d-of-%s.%s", m[1], len(m[2]), k, m[3], m[4])] {
				return false
			}
		}
	}
	return true
}

// shardName matches a shard of a set: prefix, its number, the count.
var shardName = regexp.MustCompile(`^(.*?)(\d+)-of-(\d+)\.(safetensors|gguf)$`)

// IsEmbeddingModel reports whether a cached model is an embedder rather than a
// chat model. They share the cache directory, so a naive listing offers them as
// brains — and picking one silently breaks every turn, because an embedder
// cannot answer. Matched by name: these families exist to produce vectors.
func IsEmbeddingModel(name string) bool {
	n := strings.ToLower(name)
	for _, marker := range []string{"bge-", "gte-", "e5-", "-embed", "embedding", "reranker", "rerank-"} {
		if strings.Contains(n, marker) {
			return true
		}
	}
	return false
}

// DefaultOrg is the HuggingFace organization memdoorllm's models come from: a
// model of it goes by its bare name. A model of any other publisher goes by
// org/name, and is listed as soon as its weights are whole in the cache:
// what it is comes from its config, not from who published it (Marlin-4B's
// conversion was fetched and then "not installed", 2026-12-31).
const DefaultOrg = "mlx-community"

// Repo is the HuggingFace repository of a model name: org/name as given,
// a bare name under DefaultOrg.
func Repo(name string) string {
	if strings.Contains(name, "/") {
		return name
	}
	return DefaultOrg + "/" + name
}

// RepoDir is a repository's directory name in the HuggingFace cache.
func RepoDir(name string) string {
	return "models--" + strings.Replace(Repo(name), "/", "--", 1)
}

// nameFromPath extracts the model name from a HuggingFace cache path by
// walking up to the models--<org>--<NAME> dir: the bare name for
// DefaultOrg, org/name for another.
func nameFromPath(p string) string {
	for {
		base := filepath.Base(p)
		if strings.HasPrefix(base, "models--"+DefaultOrg+"--") {
			return strings.TrimPrefix(base, "models--"+DefaultOrg+"--")
		}
		if rest, ok := strings.CutPrefix(base, "models--"); ok {
			if org, name, ok := strings.Cut(rest, "--"); ok && org != "" && name != "" {
				return org + "/" + name
			}
		}
		next := filepath.Dir(p)
		if next == p {
			return p
		}
		p = next
	}
}

// dirSize sums the sizes of files under dir.
func dirSize(dir string) int64 {
	var total int64
	_ = filepath.Walk(dir, func(_ string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			total += info.Size()
		}
		return nil
	})
	return total
}

// HumanSize formats a byte count as B/KB/MB/GB.
func HumanSize(n int64) string {
	const k = 1024.0
	switch {
	case n < k:
		return fmt.Sprintf("%d B", n)
	case n < k*k:
		return fmt.Sprintf("%.1f KB", float64(n)/k)
	case n < k*k*k:
		return fmt.Sprintf("%.1f MB", float64(n)/(k*k))
	default:
		return fmt.Sprintf("%.1f GB", float64(n)/(k*k*k))
	}
}

// ramGiB reports installed RAM in whole GiB.
func ramGiB() (int, error) {
	if runtime.GOOS == "linux" {
		data, err := os.ReadFile("/proc/meminfo")
		if err != nil {
			return 0, err
		}
		for _, line := range strings.Split(string(data), "\n") {
			if !strings.HasPrefix(line, "MemTotal:") {
				continue
			}
			fields := strings.Fields(line) // "MemTotal: 16307812 kB"
			if len(fields) < 2 {
				break
			}
			kb, err := strconv.ParseInt(fields[1], 10, 64)
			if err != nil {
				return 0, err
			}
			return memTotalGiB(kb), nil
		}
		return 0, fmt.Errorf("MemTotal not found in /proc/meminfo")
	}
	out, err := exec.Command("sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		return 0, err
	}
	bytes, err := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
	if err != nil {
		return 0, err
	}
	return int(bytes / (1024 * 1024 * 1024)), nil
}

// memTotalGiB is the installed RAM a MemTotal in kB stands for: the kernel
// keeps some back, so a 32 GB machine reports about 31.3 GiB, and rounding
// down would put it in the tier below.
func memTotalGiB(kb int64) int {
	const gib = 1024 * 1024
	return int((kb + gib - 1) / gib)
}
