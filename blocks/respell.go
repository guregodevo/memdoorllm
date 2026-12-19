package blocks

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// respell is shapes with each tensor under the name the library reads it
// by, and what it renamed (the checkpoint's name to the library's). A
// checkpoint may spell a block's tensors otherwise; what a directory holds
// says which block it is, and so what its names mean:
//
//   - beside q_proj, k_proj and v_proj, the attention's output is o_proj
//     (out_proj, dense) and its q and k norms q_norm and k_norm
//     (q_layernorm, k_layernorm);
//   - w1, w2 and w3 together, with no gate_proj, are an MLP's gate, down
//     and up projections (Llama's original names);
//   - in a layer, the norm before the mixer is input_layernorm
//     (operator_norm, attention_norm, attention_layernorm) and the one
//     before the feed-forward block post_attention_layernorm (ffn_norm,
//     feedforward_layernorm); beside those two, the
//     norms of their blocks' outputs are post_self_attn_layernorm
//     (post_operator_norm) and post_feedforward_layernorm (post_ffn_norm);
//   - a stack with no norm and one other vector beside its layers and its
//     embedding has that vector as its final norm (LFM2's embedding_norm);
//   - the stack's embedding is embed_tokens (embeddings, Nemotron-H's),
//     and a layer's one norm, the only one it has, input_layernorm (norm);
//   - stacked experts of fc1 and fc2 alone are ungated: up_proj and
//     down_proj;
//   - beside stacked experts, a router whose linear is its child
//     (router.layer, AFMoE's router.gate) is the gate;
//   - a block of input_linear and output_linear alone is an MLP whose gate
//     and up are one projection (gate_up_proj, down_proj); beside an
//     experts block in its layer it is their shared expert, its output
//     added to theirs (Granite 4.0's shared_mlp).
//
// No name is read from the model's type: only from the directory's other
// tensors.
func respell(shapes map[string][]int, root string) (map[string][]int, map[string]string) {
	kids := map[string]map[string]bool{} // a directory's children
	for n := range shapes {
		segs := strings.Split(n, ".")
		for i := 0; i < len(segs)-1; i++ {
			dir := strings.Join(segs[:i], ".")
			if kids[dir] == nil {
				kids[dir] = map[string]bool{}
			}
			kids[dir][segs[i]] = true
		}
	}
	rootDir := strings.TrimSuffix(root, ".")
	// The stack's final norm under another name.
	finalNorm := ""
	if k := kids[rootDir]; k != nil && !k["norm"] {
		var vectors []string
		for c := range k {
			if c == "layers" || c == "embed_tokens" {
				continue
			}
			if sh, ok := shapes[join(rootDir, c)+".weight"]; ok && len(sh) == 1 && len(kids[join(rootDir, c)]) <= 2 {
				vectors = append(vectors, c)
			}
		}
		if len(vectors) == 1 {
			finalNorm = vectors[0]
		}
	}
	layer := func(dir string) bool {
		rest, ok := strings.CutPrefix(dir, join(rootDir, "layers")+".")
		return ok && rest != "" && !strings.Contains(rest, ".")
	}
	// stacked: a directory of the three projections, each [experts, out, in].
	stacked := func(d string) bool {
		k := kids[d]
		return k["gate_proj"] && k["up_proj"] && k["down_proj"] && len(shapes[d+".gate_proj.weight"]) == 3
	}
	// norms is how many of a layer's children are norms (a vector weight,
	// no directory below).
	norms := func(d string) int {
		n := 0
		for c := range kids[d] {
			if sh := shapes[join(d, c)+".weight"]; len(sh) == 1 && len(kids[join(d, c)]) == 0 {
				n++
			}
		}
		return n
	}
	spell := func(dir, seg string) string {
		k := kids[dir]
		switch {
		case dir == rootDir && (seg == "embeddings" || seg == "word_embeddings") && !k["embed_tokens"] && len(shapes[join(dir, seg)+".weight"]) == 2:
			return "embed_tokens"
		case seg == "query_key_value" && k["dense"] && !k["qkv_proj"]:
			return "qkv_proj" // Ling's attention: fused q, k, v and dense
		case k["query_key_value"] && seg == "dense" && !k["o_proj"]:
			return "o_proj"
		case layer(dir) && seg == "norm" && !k["input_layernorm"] && norms(dir) == 1:
			return "input_layernorm"
		case seg == "fc1" && k["fc2"] && !k["up_proj"] && len(shapes[join(dir, seg)+".weight"]) == 3:
			return "up_proj"
		case seg == "fc2" && k["fc1"] && !k["down_proj"] && len(shapes[join(dir, "fc1")+".weight"]) == 3:
			return "down_proj"
		case seg == "experts" && !k["switch_mlp"] && stacked(join(dir, seg)):
			return "switch_mlp" // gpt-oss's experts, stacked already
		case seg == "router" && !k["gate"] && (k["switch_mlp"] || k["experts"]) && shapes[join(dir, seg)+".weight"] != nil:
			return "gate" // a linear itself: a block (Gemma 4's router.proj) is a Router
		case k["q_proj"] && k["k_proj"] && k["v_proj"] && !k["o_proj"] && (seg == "out_proj" || seg == "dense"):
			return "o_proj"
		case (k["q_proj"] && k["k_proj"] || k["query_key_value"]) && (seg == "q_layernorm" || seg == "query_layernorm") && !k["q_norm"]:
			return "q_norm"
		case (k["q_proj"] && k["k_proj"] || k["query_key_value"]) && (seg == "k_layernorm" || seg == "key_layernorm") && !k["k_norm"]:
			return "k_norm"
		case k["w1"] && k["w2"] && k["w3"] && !k["gate_proj"]:
			switch seg {
			case "w1":
				return "gate_proj"
			case "w2":
				return "down_proj"
			case "w3":
				return "up_proj"
			}
		case layer(dir) && !k["input_layernorm"] && (seg == "operator_norm" || seg == "attention_norm" || seg == "attention_layernorm"):
			return "input_layernorm"
		case layer(dir) && !k["post_attention_layernorm"] && !k["pre_feedforward_layernorm"] && (seg == "ffn_norm" || seg == "feedforward_layernorm"):
			return "post_attention_layernorm"
		case layer(dir) && k["operator_norm"] && !k["post_self_attn_layernorm"] && seg == "post_operator_norm":
			return "post_self_attn_layernorm"
		case layer(dir) && k["ffn_norm"] && !k["post_feedforward_layernorm"] && seg == "post_ffn_norm":
			return "post_feedforward_layernorm"
		case dir == rootDir && finalNorm != "" && seg == finalNorm:
			return "norm"
		}
		return seg
	}
	out := make(map[string][]int, len(shapes))
	renames := map[string]string{}
	for n, sh := range shapes {
		segs := strings.Split(n, ".")
		for i := 0; i < len(segs)-1; i++ {
			segs[i] = spell(strings.Join(strings.Split(n, ".")[:i], "."), segs[i])
		}
		// A router's selection bias beside it (LFM2-MoE's expert_bias) is
		// the gate's e_score_correction_bias.
		if last := len(segs) - 1; segs[last] == "expert_bias" {
			if k := kids[strings.Join(n0(n, last), ".")]; (k["gate"] || k["router"]) && (k["switch_mlp"] || k["experts"]) {
				segs[last] = "gate.e_score_correction_bias"
			}
		}
		// A gate that holds the router's linear (Ling's gate.gate_proj,
		// beside its expert_bias) is the router.
		if last := len(segs) - 1; last >= 2 && segs[last-2] == "gate" {
			d := strings.Join(n0(n, last-1), ".")
			p := kids[strings.Join(n0(n, last-2), ".")]
			if k := kids[d]; segs[last-1] == "gate_proj" && len(k) <= 2 && (len(k) == 1 || k["expert_bias"]) && (p["switch_mlp"] || p["experts"]) {
				segs = append(segs[:last-1], segs[last])
			}
		}
		if last := len(segs) - 1; segs[last] == "expert_bias" && last >= 1 && segs[last-1] == "gate" {
			if p := kids[strings.Join(n0(n, last-1), ".")]; p["switch_mlp"] || p["experts"] {
				segs[last] = "e_score_correction_bias"
			}
		}
		to := strings.Join(segs, ".")
		if m := routerLayer.FindStringSubmatch(n); m != nil {
			if k := kids[m[1]]; !k["gate"] && (k["switch_mlp"] || k["experts"]) && len(kids[m[1]+".router"]) == 1 {
				to = m[1] + ".gate." + m[2]
			}
		}
		if m := fusedMLP.FindStringSubmatch(n); m != nil && len(kids[m[1]+"."+m[2]]) == 2 && kids[m[1]+"."+m[2]]["input_linear"] && kids[m[1]+"."+m[2]]["output_linear"] {
			proj := map[string]string{"input_linear": "gate_up_proj", "output_linear": "down_proj"}[m[3]]
			to = m[1] + "." + m[2] + "." + proj + "." + m[4]
			for e := range kids[m[1]] {
				if e != m[2] && (kids[m[1]+"."+e]["switch_mlp"] || stacked(m[1]+"."+e+".experts")) {
					to = m[1] + "." + e + ".shared_experts." + proj + "." + m[4]
				}
			}
		}
		out[to] = sh
		if to != n {
			renames[n] = to
		}
	}
	if len(out) != len(shapes) { // two names became one: leave them as they are
		return shapes, nil
	}
	return out, renames
}

func join(dir, seg string) string {
	if dir == "" {
		return seg
	}
	return dir + "." + seg
}

// routerLayer is a router's linear as its child: the block, the rest.
var routerLayer = regexp.MustCompile(`^(.*)\.router\.(?:layer|gate)\.([^.]+)$`)

// n0 is name's first i segments, as the checkpoint spells them.
func n0(name string, i int) []string { return strings.Split(name, ".")[:i] }

// fusedMLP is a layer's block of input_linear and output_linear: the
// layer, the block, the projection, the rest.
var fusedMLP = regexp.MustCompile(`^((?:.*\.)?layers\.\d+)\.([^.]+)\.(input_linear|output_linear)\.([^.]+)$`)

// expertName is a tensor of one numbered expert: its directory, the
// number, the rest of its name.
var expertName = regexp.MustCompile(`^(.*)\.experts\.(\d+)\.(.+)$`)

// stackExperts is shapes with each projection's numbered experts
// (….experts.N.gate_proj.weight, N from 0) as one tensor of them stacked,
// under the name a stacked checkpoint gives it (….switch_mlp.gate_proj.weight,
// [experts, …]), and the parts of each. Experts that are not numbered from
// 0 without a gap, or not of one shape, are left as they are.
func stackExperts(shapes map[string][]int) (map[string][]int, map[string][]string) {
	groups := map[string]map[int]string{} // stacked name -> number -> part
	for n := range shapes {
		m := expertName.FindStringSubmatch(n)
		if m == nil {
			continue
		}
		i, _ := strconv.Atoi(m[2])
		to := m[1] + ".switch_mlp." + m[3]
		if groups[to] == nil {
			groups[to] = map[int]string{}
		}
		groups[to][i] = n
	}
	stacks := map[string][]string{}
	for to, g := range groups {
		parts := make([]string, len(g))
		ok := true
		for i := range parts {
			p, has := g[i]
			if !has || !slices.Equal(shapes[p], shapes[g[0]]) {
				ok = false
				break
			}
			parts[i] = p
		}
		if _, taken := shapes[to]; ok && !taken {
			stacks[to] = parts
		}
	}
	if len(stacks) == 0 {
		return shapes, nil
	}
	out := make(map[string][]int, len(shapes))
	for n, sh := range shapes {
		out[n] = sh
	}
	for to, parts := range stacks {
		out[to] = append([]int{len(parts)}, shapes[parts[0]]...)
		for _, p := range parts {
			delete(out, p)
		}
	}
	return out, stacks
}
