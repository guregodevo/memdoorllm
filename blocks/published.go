package blocks

import (
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/guregodevo/memdoorllm/safetensors"
)

// ngramShard is a tensor of one shard of the n-gram tables: what is above
// the shards, the shard, the rest.
var ngramShard = regexp.MustCompile(`^(.*\.ngram_embedding)\.shards\.(\d+)\.(weight|scales|biases)$`)

// published is shapes as mlx-lm's conversion of Qwen4 writes them, from the
// layout Qwen publishes the model in, which some quantized checkpoints keep
// (mlx-community/Qwen4-35B-A3B-oQ4e-mtp); joins and plusOne say how each
// tensor that differs is read (Model.Joins, Model.PlusOne). The layout is
// told by its own tensor, block_inject_weight beside input_mix_weight_down:
//
//   - the two are one projection, block_inject_weight's rows after the
//     others (HyperConnection);
//   - the n-gram tables lie end to end in shards of one size
//     (ngram_embedding.shards.N). Table i has the i-th prime past
//     ngram_vocab_size_base for its rows, and the last shard ends in the
//     padding of make_ngram_vocab_size_divisible_by;
//   - every norm but the delta net's holds its weight less one;
//   - what the hash is computed from is stored too (layer_multipliers,
//     ngram_heads_*, weight_scale): read to check the computed one, by no
//     block.
//
// Any other layout is returned as it is.
func published(cfg Config, shapes map[string][]int) (out map[string][]int, joins map[string][]safetensors.Rows, plusOne []string, err error) {
	const inject, down = ".block_inject_weight.", ".input_mix_weight_down."
	is := false
	for n := range shapes {
		is = is || strings.Contains(n, inject)
	}
	if !is {
		return shapes, nil, nil, nil
	}
	out, joins = make(map[string][]int, len(shapes)), map[string][]safetensors.Rows{}
	shards := map[string][]string{} // a table set's tensor (….ngram_embedding, .weight) -> its shards' names
	for n, sh := range shapes {
		if m := ngramShard.FindStringSubmatch(n); m != nil {
			shards[m[1]+"\x00"+m[3]] = append(shards[m[1]+"\x00"+m[3]], n)
			continue
		}
		if strings.Contains(n, inject) {
			d := strings.Replace(n, inject, down, 1)
			ds, ok := shapes[d]
			if !ok || len(ds) != 2 || len(sh) != 2 || ds[1] != sh[1] {
				return nil, nil, nil, fmt.Errorf("%s of shape %v beside %s of shape %v: not the rows of one projection", n, sh, d, ds)
			}
			joins[d] = []safetensors.Rows{{Name: d, To: ds[0]}, {Name: n, To: sh[0]}}
			continue
		}
		if i := strings.LastIndex(n, ".ple_embedding."); i >= 0 {
			switch n[i+len(".ple_embedding."):] {
			case "layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes", "ngram_embedding.weight_scale":
				continue
			}
		}
		out[n] = sh
		if len(sh) == 1 && strings.HasSuffix(n, ".weight") && !strings.HasSuffix(n, ".linear_attn.norm.weight") {
			if segs := strings.Split(n, "."); strings.Contains(segs[len(segs)-2], "norm") && inStack(n) {
				plusOne = append(plusOne, n)
			}
		}
	}
	for d, rows := range joins {
		out[d] = []int{rows[0].To + rows[1].To, shapes[d][1]}
	}
	sizes := primesPast(cfg.Int("ngram_vocab_size_base"), (cfg.Int("ngram_size")-1)*cfg.Int("heads_per_ngram"))
	for key, names := range shards {
		base, suffix, _ := strings.Cut(key, "\x00")
		if len(sizes) == 0 {
			return nil, nil, nil, fmt.Errorf("%s in %d shards, and no ngram_vocab_size_base, ngram_size and heads_per_ngram to say its tables", base, len(names))
		}
		if err := cutTables(base, suffix, len(names), sizes, cfg.Int("make_ngram_vocab_size_divisible_by"), shapes, out, joins); err != nil {
			return nil, nil, nil, err
		}
	}
	slices.Sort(plusOne)
	return out, joins, plusOne, nil
}

// inStack: the tensor is of the text stack, not of the draft layers or a
// vision tower beside it.
func inStack(name string) bool {
	return !strings.HasPrefix(name, "mtp.") && !strings.Contains(name, ".mtp.") && !strings.Contains(name, "vision") && !strings.Contains(name, "visual")
}

// cutTables lists the n-gram tables, of sizes rows each, that lie end to end
// in base's n shards, multiple the count their rows were padded to.
func cutTables(base, suffix string, n int, sizes []int, multiple int, shapes, out map[string][]int, joins map[string][]safetensors.Rows) error {
	name := func(i int) string { return fmt.Sprintf("%s.shards.%d.%s", base, i, suffix) }
	first := shapes[name(0)]
	if len(first) != 2 || first[0] == 0 {
		return fmt.Errorf("%s of shape %v: not rows of n-gram tables", name(0), first)
	}
	total := 0
	for i := 0; i < n; i++ {
		if !slices.Equal(shapes[name(i)], first) {
			return fmt.Errorf("%s of shape %v, shard 0 of %v: %d shards of one shape, from 0", name(i), shapes[name(i)], first, n)
		}
		total += first[0]
	}
	need := 0
	for _, s := range sizes {
		need += s
	}
	if total < need || total-need >= max(multiple, 1) {
		return fmt.Errorf("%s: %d rows in %d shards, the tables %v are %d rows, padded to a multiple of %d", base, total, n, sizes, need, multiple)
	}
	at := 0
	for t, size := range sizes {
		var rows []safetensors.Rows
		for left := size; left > 0; {
			from := at % first[0]
			take := min(left, first[0]-from)
			rows = append(rows, safetensors.Rows{Name: name(at / first[0]), From: from, To: from + take})
			at, left = at+take, left-take
		}
		to := fmt.Sprintf("%s.%d.%s", base, t, suffix)
		joins[to], out[to] = rows, []int{size, first[1]}
	}
	return nil
}

// primesPast is the first n primes past base: the rows of Qwen4's n-gram
// tables.
func primesPast(base, n int) []int {
	if base <= 0 || n <= 0 {
		return nil
	}
	var out []int
	for c := base + 1; len(out) < n; c++ {
		prime := c > 1
		for d := 2; d*d <= c && prime; d++ {
			prime = c%d != 0
		}
		if prime {
			out = append(out, c)
		}
	}
	return out
}
