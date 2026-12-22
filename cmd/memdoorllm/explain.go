package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	llm "github.com/guregodevo/memdoorllm"
	"github.com/guregodevo/memdoorllm/hostfit"
)

// rtx5090GB is an RTX 5090's memory as ggml reads it, in GB: the card the
// defaults were measured on.
const rtx5090GB = 33.7

// explainCmd is memdoorllm explain: what memdoorllm decides for a model on
// NVIDIA GPUs of a given memory before it loads it (the streams, the token
// budget, the path a decode step takes, what a step reads of its experts,
// what each GPU of several holds, the fast paths) and what each was counted
// from, read from the checkpoint's config and headers. No device is needed
// and no weights are read.
func explainCmd(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("explain", flag.ContinueOnError)
	deviceGB := fs.Float64("device-gb", rtx5090GB, "the GPU's memory in GB (33.7: an RTX 5090 as ggml reads it)")
	streams := fs.Int("streams", 0, "the replies decoded together, as MEMDOORLLM_PARALLEL sets them (0: the default)")
	context := fs.Int("context", 0, "the tokens a conversation is taken to hold (0: 2048)")
	devices := fs.Int("devices", 1, "the GPUs the model is split over, each of --device-gb, as MEMDOORLLM_GGML_DEVICES sets them")
	split := fs.Int("split", 0, "over two GPUs, the layers on the first, as MEMDOORLLM_GGML_SPLIT sets them (0: as many on each)")
	recorded := fs.Bool("recorded", false, "a limit: refuse a plan whose decode step is not recorded and replayed at --context")
	analyze := fs.Bool("analyze", false, "with no memory model for the checkpoint on this machine's GPUs, measure one first (memdoorllm analyze run), and plan for those GPUs")
	fits := fs.Bool("fits", false, "a limit: refuse a plan whose streams of --context tokens pass the token budget, the room or a device; with no --streams, plan the most that fit")
	gbPerS := fs.Float64("gb-per-s", 0, "the GB a second the GPU reads its memory at (an RTX 5090: 1792, an RTX 3090: 936), for the plan's cost in tok/s")
	off := fs.String("off", "", "fast paths turned off, as NAME=0 in the environment does, comma separated (MEMDOORLLM_GGML_INDEX_MASK)")
	load := fs.String("load", "", "the load an SLA is for, as analyze names its cells: one, burst, short, staggered, agents (burst)")
	maxFirst := fs.Float64("max-first-token", 0, "an SLA: the most seconds to a request's first token, p90")
	maxGap := fs.Float64("max-gap", 0, "an SLA: the most seconds between two tokens of a reply, p90 of the longest")
	minStream := fs.Float64("min-stream-tok-s", 0, "an SLA: the fewest tokens a second one stream decodes at")
	maxKL := fs.Float64("max-kl", 0, "an SLA: the most nats the next token may part from the default's")
	envOnly := fs.Bool("env", false, "print only what the plan sets that main does not, as NAME=value, for a shell to export")
	asJSON := fs.Bool("json", false, "the plan as one line of JSON, for a script to check a run against (scripts/bench/planloop.sh)")
	// The model may come before or after the flags.
	var model string
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		model, args = args[0], args[1:]
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if model == "" && fs.NArg() == 1 {
		model = fs.Arg(0)
	}
	if model == "" || *deviceGB <= 0 {
		return fmt.Errorf("usage: memdoorllm explain MODEL [--device-gb 33.7] [--devices 1] [--split K] [--streams N] [--context 2048] [--recorded] [--fits] [--json]")
	}
	dir, err := modelDirOf(model)
	if err != nil {
		return err
	}
	p, err := llm.Explain(dir, llm.Target{DeviceBytes: int64(*deviceGB * 1e9), Devices: *devices, Streams: *streams, Context: *context, Split: *split, Bandwidth: int64(*gbPerS * 1e9), Off: offList(*off),
		Limits:  llm.Limits{Recorded: *recorded, Fits: *fits},
		SLA:     llm.SLA{Load: *load, FirstToken: *maxFirst, Gap: *maxGap, StreamTokS: *minStream, KL: *maxKL},
		Analyze: *analyze})
	if err != nil {
		return err
	}
	if *asJSON {
		// Recorded is the plan's answer to "is a decode step replayed?",
		// the one a run's step counters confirm or contradict.
		return json.NewEncoder(out).Encode(struct {
			llm.Plan
			Recorded bool
		}{p, p.Recorded()})
	}
	if *envOnly {
		// Nothing is printed for a refused plan: a shell would export it.
		if len(p.Refused) > 0 {
			return fmt.Errorf("the plan is refused: %s", strings.Join(p.Refused, "; "))
		}
		_, err = io.WriteString(out, strings.Join(p.Env(), " ")+"\n")
		return err
	}
	if _, err = io.WriteString(out, p.String()); err != nil {
		return err
	}
	if len(p.Refused) > 0 {
		return fmt.Errorf("the plan does not hold %d of the limits asked for", len(p.Refused))
	}
	return nil
}

// modelDirOf is the snapshot directory of model: a directory as given, or
// an installed model by its name (memdoorllm list).
func modelDirOf(model string) (string, error) {
	if fi, err := os.Stat(model); err == nil && fi.IsDir() {
		return model, nil
	}
	installed, err := hostfit.ListInstalled()
	if err != nil {
		return "", err
	}
	for _, m := range installed {
		if m.Name == model {
			return m.Path, nil
		}
	}
	return "", fmt.Errorf("%s: not a directory and not an installed model (memdoorllm list)", model)
}

// offList is the names of --off.
func offList(s string) []string {
	var out []string
	for _, k := range strings.Split(s, ",") {
		if k = strings.TrimSpace(k); k != "" {
			out = append(out, k)
		}
	}
	return out
}
