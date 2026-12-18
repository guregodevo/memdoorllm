package hostfit

import "testing"

// The 16 GB tier adopted Qwen3.5-9B over Qwen3-8B (2026-09-01) —
// this pins the tier map so a refactor can't silently regress the default.
func TestRecommendTiers(t *testing.T) {
	cases := []struct {
		ram  int
		want string
	}{
		{8, "Qwen3-4B-Instruct-2507-4bit"},
		{16, "Qwen3.5-9B-MLX-4bit"},
		{24, "Qwen3.5-9B-MLX-4bit"},
		{32, "Qwen3.8-27B-4bit"}, // 15 GiB of weights, 2 GiB of KV at 32K: the 27B fits 32 GB
		{64, "Qwen3.8-27B-4bit"},
	}
	for _, c := range cases {
		if got := (Host{RAMGiB: c.ram}).Recommend(); got != c.want {
			t.Errorf("Recommend(ram=%d) = %q, want %q", c.ram, got, c.want)
		}
	}
}

// The parameter regex must read "9" out of the adopted model's name — the
// leading "3.5" family version is a decoy ("3.5" is not followed by a B).
func TestParamsBReadsQwen35Name(t *testing.T) {
	if got := ParamsB("Qwen3.5-9B-MLX-4bit"); got != 9 {
		t.Errorf("ParamsB(Qwen3.5-9B-MLX-4bit) = %v, want 9", got)
	}
}

// MemTotal rounds up to the installed RAM: a 16 GB VM and a 32 GB box report
// less than that, and must still land in their tier.
func TestMemTotalGiBRoundsUp(t *testing.T) {
	for kb, want := range map[int64]int{16307812: 16, 32820000: 32, 16 * 1024 * 1024: 16} {
		if got := memTotalGiB(kb); got != want {
			t.Errorf("memTotalGiB(%d) = %d, want %d", kb, got, want)
		}
	}
}

// The cache is where the Hugging Face tools put it: HF_HUB_CACHE, then
// HF_HOME/hub, then ~/.cache/huggingface/hub.
func TestCacheDirFollowsTheHuggingFaceVariables(t *testing.T) {
	t.Setenv("HOME", "/h")
	t.Setenv("HF_HUB_CACHE", "")
	t.Setenv("HF_HOME", "")
	if got := CacheDir(); got != "/h/.cache/huggingface/hub" {
		t.Errorf("default: %s", got)
	}
	t.Setenv("HF_HOME", "/big")
	if got := CacheDir(); got != "/big/hub" {
		t.Errorf("HF_HOME: %s", got)
	}
	t.Setenv("HF_HUB_CACHE", "/hub")
	if got := CacheDir(); got != "/hub" {
		t.Errorf("HF_HUB_CACHE: %s", got)
	}
}

// Candidates starts at the RAM tier and goes down.
func TestCandidatesStartAtTheRAMTier(t *testing.T) {
	got := (Host{RAMGiB: 16}).Candidates()
	if len(got) != 2 || got[0] != "Qwen3.5-9B-MLX-4bit" || got[1] != "Qwen3-4B-Instruct-2507-4bit" {
		t.Errorf("Candidates(16 GiB) = %v", got)
	}
}

// A chat model whose name carries no parameter count is rated from the
// table, not left unrated: Inkling-2-Mini-4bit is 16.1 GB of weights.
func TestAModelNamedWithoutItsSizeIsRated(t *testing.T) {
	if got := ParamsB("Inkling-2-Mini-4bit"); got != 26.4 {
		t.Errorf("ParamsB(Inkling-2-Mini-4bit) = %v, want 26.4", got)
	}
	if got := (Host{RAMGiB: 16}).Rate("Inkling-2-Mini-4bit"); got != FitTooBig {
		t.Errorf("on 16 GiB it is rated %v, want too big", got)
	}
	if got := (Host{RAMGiB: 32}).Rate("Inkling-2-Mini-4bit"); got != FitGood {
		t.Errorf("on 32 GiB it is rated %v, want good", got)
	}
	if got := ParamsB("bge-m3-mlx-fp16"); got != 0 {
		t.Errorf("an embedding model is rated %v", got)
	}
}

// A model of another organization goes by org/name, in the list and in the
// cache; one of the default organization keeps its bare name.
func TestAModelOfAnotherOrganizationGoesByOrgAndName(t *testing.T) {
	if got := Repo("Qwen3-4B-4bit"); got != "mlx-community/Qwen3-4B-4bit" {
		t.Errorf("Repo of a bare name = %q", got)
	}
	if got := RepoDir("netprojects/Inkling-2-Mini-MLX-2.5bit"); got != "models--netprojects--Inkling-2-Mini-MLX-2.5bit" {
		t.Errorf("RepoDir = %q", got)
	}
	if got := nameFromPath("/c/models--netprojects--Inkling-2-Mini-MLX-2.5bit/snapshots/abc"); got != "netprojects/Inkling-2-Mini-MLX-2.5bit" {
		t.Errorf("name from a path of another organization = %q", got)
	}
	if got := nameFromPath("/c/models--RadixArk--Muse-Glimmer-q4-MLX/snapshots/abc"); got != "RadixArk/Muse-Glimmer-q4-MLX" {
		t.Errorf("nameFromPath = %q", got)
	}
	if got := nameFromPath("/c/models--mlx-community--Qwen3-4B-4bit/snapshots/abc"); got != "Qwen3-4B-4bit" {
		t.Errorf("name from a path of the default organization = %q", got)
	}
	if got := ParamsB("netprojects/Inkling-2-Mini-MLX-2.5bit"); got != 26.4 {
		t.Errorf("ParamsB with an organization = %v, want 26.4", got)
	}
}
