package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/guregodevo/memdoorllm/hostfit"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/safetensors"
)

// draft writes a model's multi-token prediction layers (mtp.*), which an
// MLX conversion leaves out, beside it as mtp.safetensors, from the
// checkpoint it was converted from: memdoorllm draft MODEL FROM, e.g.
// draft Qwen4-35B-A3B-4bit-text Qwen/Qwen4-35B-A3B. Only the mtp.* tensors
// are fetched, by byte ranges of FROM's shards (1.6 GiB of Qwen4's 67). They
// are written as the conversion writes the model's own layers (mtpLayout),
// quantized as its config says.
func draft(args []string) error {
	if len(args) != 2 {
		return fmt.Errorf("usage: memdoorllm draft MODEL FROM (e.g. draft Qwen4-35B-A3B-4bit-text Qwen/Qwen4-35B-A3B)")
	}
	name, from := strings.TrimPrefix(args[0], "mlx-community/"), args[1]
	list, err := hostfit.ListInstalled()
	if err != nil {
		return err
	}
	dir := ""
	for _, m := range list {
		if m.Name == name {
			dir = m.Path
		}
	}
	if dir == "" {
		return fmt.Errorf("%s is not installed: memdoorllm pull %s", name, name)
	}
	gs, bits, err := modelQuant(dir)
	if err != nil {
		return err
	}
	client := &http.Client{}
	base := hubBase + "/" + from + "/resolve/main/"
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := getJSON(client, base+"model.safetensors.index.json", &idx); err != nil {
		return fmt.Errorf("%s: %w", from, err)
	}
	shards := map[string][]string{}
	for n, f := range idx.WeightMap {
		if strings.HasPrefix(n, "mtp.") {
			shards[f] = append(shards[f], n)
		}
	}
	if len(shards) == 0 {
		return fmt.Errorf("%s holds no mtp.* tensors", from)
	}
	src := map[string]safetensors.Entry{}
	for f, names := range shards {
		url := base + f
		hdrLen, hdr, err := shardHeader(client, url)
		if err != nil {
			return fmt.Errorf("%s: %w", f, err)
		}
		for _, n := range names {
			var t struct {
				Dtype   string   `json:"dtype"`
				Shape   []int    `json:"shape"`
				Offsets [2]int64 `json:"data_offsets"`
			}
			if err := json.Unmarshal(hdr[n], &t); err != nil {
				return fmt.Errorf("%s in %s: %w", n, f, err)
			}
			raw, err := getRange(client, url, 8+hdrLen+t.Offsets[0], t.Offsets[1]-t.Offsets[0])
			if err != nil {
				return fmt.Errorf("%s: %w", n, err)
			}
			src[n] = safetensors.Entry{Dtype: t.Dtype, Shape: t.Shape, Raw: raw}
			fmt.Printf("  %s %v %s\n", n, t.Shape, hostfit.HumanSize(int64(len(raw))))
		}
	}
	out, err := mtpLayout(src, gs, bits)
	if err != nil {
		return err
	}
	dst := filepath.Join(dir, "mtp.safetensors")
	if err := safetensors.Write(dst, out, map[string]string{"format": "mlx", "from": from}); err != nil {
		return err
	}
	st, _ := os.Stat(dst)
	fmt.Printf("✓ %s: %d tensors, %s\n", dst, len(out), hostfit.HumanSize(st.Size()))
	return nil
}

// mtpLayout writes a checkpoint's mtp.* tensors as an MLX conversion
// writes the model's own layers, read off Qwen4-35B-A3B's (its layer 3
// against the base checkpoint's): a norm's weight is stored plus one (the
// checkpoint's norms are centered on zero); a hyper-connection's
// block_inject_weight is the last rows of its input_mix_weight_down; the
// experts' gate_up_proj [E, 2I, H] is switch_mlp's gate_proj, its first I
// rows, and up_proj; the router (mlp.gate) stays as it is; every other
// matrix is quantized affine, groups of gs at bits.
func mtpLayout(src map[string]safetensors.Entry, gs, bits int) (map[string]safetensors.Entry, error) {
	out := map[string]safetensors.Entry{}
	floats := func(e safetensors.Entry) ([]float32, error) { return safetensors.DecodeFloats(e.Dtype, e.Raw) }
	quant := func(name string, v []float32, shape []int) error {
		cols := shape[len(shape)-1]
		rows := len(v) / cols
		w, s, b, err := qwen.QuantizeAffine(v, rows, cols, gs, bits, "BF16")
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		lead := shape[:len(shape)-1]
		out[name+".weight"] = safetensors.Entry{Dtype: "U32", Shape: append(append([]int{}, lead...), cols*bits/32), Raw: w}
		out[name+".scales"] = safetensors.Entry{Dtype: "BF16", Shape: append(append([]int{}, lead...), cols/gs), Raw: s}
		out[name+".biases"] = safetensors.Entry{Dtype: "BF16", Shape: append(append([]int{}, lead...), cols/gs), Raw: b}
		return nil
	}
	names := make([]string, 0, len(src))
	for n := range src {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		e := src[n]
		switch {
		case strings.HasSuffix(n, "block_inject_weight.weight"):
			continue // with its input_mix_weight_down
		case strings.HasSuffix(n, "norm.weight") || strings.HasSuffix(n, "layernorm.weight"):
			v, err := floats(e)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", n, err)
			}
			for i := range v {
				v[i]++
			}
			raw, err := safetensors.EncodeFloats(e.Dtype, v)
			if err != nil {
				return nil, err
			}
			out[n] = safetensors.Entry{Dtype: e.Dtype, Shape: e.Shape, Raw: raw}
		case strings.HasSuffix(n, ".mlp.gate.weight"):
			out[n] = e
		case strings.HasSuffix(n, ".mlp.experts.gate_up_proj"):
			v, err := floats(e)
			if err != nil {
				return nil, err
			}
			E, I2, H := e.Shape[0], e.Shape[1], e.Shape[2]
			I := I2 / 2
			gate, up := make([]float32, 0, E*I*H), make([]float32, 0, E*I*H)
			for x := 0; x < E; x++ {
				m := v[x*I2*H : (x+1)*I2*H]
				gate, up = append(gate, m[:I*H]...), append(up, m[I*H:]...)
			}
			p := strings.TrimSuffix(n, "experts.gate_up_proj") + "switch_mlp."
			if err := quant(p+"gate_proj", gate, []int{E, I, H}); err != nil {
				return nil, err
			}
			if err := quant(p+"up_proj", up, []int{E, I, H}); err != nil {
				return nil, err
			}
		case strings.HasSuffix(n, ".mlp.experts.down_proj"):
			v, err := floats(e)
			if err != nil {
				return nil, err
			}
			if err := quant(strings.TrimSuffix(n, "experts.down_proj")+"switch_mlp.down_proj", v, e.Shape); err != nil {
				return nil, err
			}
		case strings.HasSuffix(n, ".weight") && len(e.Shape) == 2:
			v, err := floats(e)
			if err != nil {
				return nil, err
			}
			shape := e.Shape
			if strings.HasSuffix(n, "input_mix_weight_down.weight") {
				in := strings.TrimSuffix(n, "input_mix_weight_down.weight") + "block_inject_weight.weight"
				if ie, ok := src[in]; ok {
					iv, err := floats(ie)
					if err != nil {
						return nil, err
					}
					v, shape = append(v, iv...), []int{shape[0] + ie.Shape[0], shape[1]}
				}
			}
			if err := quant(strings.TrimSuffix(n, ".weight"), v, shape); err != nil {
				return nil, err
			}
		default:
			return nil, fmt.Errorf("%s %v: no layout for it", n, e.Shape)
		}
	}
	return out, nil
}

// modelQuant is the group size and bits an MLX model's config quantizes by.
func modelQuant(dir string) (gs, bits int, err error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return 0, 0, err
	}
	var c struct {
		Q *struct {
			GroupSize int `json:"group_size"`
			Bits      int `json:"bits"`
		} `json:"quantization"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return 0, 0, err
	}
	if c.Q == nil || c.Q.GroupSize == 0 || c.Q.Bits == 0 {
		return 0, 0, fmt.Errorf("%s: its config names no quantization", dir)
	}
	return c.Q.GroupSize, c.Q.Bits, nil
}

func getJSON(client *http.Client, url string, v any) error {
	req, _ := http.NewRequest(http.MethodGet, url, nil)
	hfAuth(req)
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("the Hub answered %s", resp.Status)
	}
	return json.NewDecoder(resp.Body).Decode(v)
}

// getRange is n bytes of url from at.
func getRange(client *http.Client, url string, at, n int64) ([]byte, error) {
	req, _ := http.NewRequest(http.MethodGet, url, nil)
	hfAuth(req)
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", at, at+n-1))
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusPartialContent {
		return nil, fmt.Errorf("a range of %s: %s", url, resp.Status)
	}
	b, err := io.ReadAll(resp.Body)
	if err == nil && int64(len(b)) != n {
		err = fmt.Errorf("%d bytes of %d", len(b), n)
	}
	return b, err
}

// shardHeader is a safetensors shard's header, its length and its entries.
func shardHeader(client *http.Client, url string) (int64, map[string]json.RawMessage, error) {
	b, err := getRange(client, url, 0, 8)
	if err != nil {
		return 0, nil, err
	}
	n := int64(binary.LittleEndian.Uint64(b))
	h, err := getRange(client, url, 8, n)
	if err != nil {
		return 0, nil, err
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(h, &m); err != nil {
		return 0, nil, err
	}
	return n, m, nil
}
