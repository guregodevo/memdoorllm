package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"strings"

	llm "github.com/guregodevo/memdoorllm"
)

// analyzeCmd is memdoorllm analyze: a planner's statistics for a model on
// its cards, kept beside the JIT's plans (llm.PlanStats). A load is run by
// scripts/bench/analyze.sh against a server; this keeps what it measured:
//
//	analyze point MODEL --streams N --tokens T --base-mb B --peak-mb P [--no-room K]
//	analyze cell  MODEL --load L --streams N [--param NAME --value V] < a cell's JSON
//	analyze show  MODEL
//	analyze reset MODEL
//
// each with --device-gb and --devices, the cards the statistics are of.
func analyzeCmd(args []string, in io.Reader, out io.Writer) error {
	usage := fmt.Errorf("usage: memdoorllm analyze run|point|cell|show|reset MODEL [--device-gb 33.7] [--devices 1] ...")
	if len(args) < 2 {
		return usage
	}
	verb, model := args[0], args[1]
	if verb == "run" {
		// The loads in this process, on this machine's GPUs (llm.Analyze):
		// what the planner runs itself when it has no memory model.
		dir, err := modelDirOf(model)
		if err != nil {
			return err
		}
		stats, err := llm.Analyze(dir, nil, out)
		if err != nil {
			return err
		}
		fmt.Fprintf(out, "%d loads kept for %s on %d device(s) of %.1f GB together\n", len(stats.Points), model, stats.Devices, float64(stats.DeviceBytes)/1e9)
		return nil
	}
	fs := flag.NewFlagSet("analyze", flag.ContinueOnError)
	deviceGB := fs.Float64("device-gb", rtx5090GB, "one GPU's memory in GB")
	deviceBytes := fs.Int64("device-bytes", 0, "the devices' memory together in bytes, as the server's /metrics gives it (memdoorllm_device_bytes); in place of --device-gb")
	devices := fs.Int("devices", 1, "the GPUs the model is split over")
	streams := fs.Int("streams", 0, "the conversations the load decoded together")
	tokens := fs.Int("tokens", 0, "point: the tokens of each, a prompt and its reply")
	baseMB := fs.Float64("base-mb", 0, "point: the devices' memory in use with the model loaded and nothing served, MiB")
	peakMB := fs.Float64("peak-mb", 0, "point: the most in use during the load, MiB")
	noRoom := fs.Int("no-room", 0, "the times the run was out of device memory")
	load := fs.String("load", "", "cell: the load's name (one, burst, short, staggered, agents)")
	param := fs.String("param", "", "cell: the parameter the load was run with at --value; none for main's settings")
	value := fs.String("value", "", "cell: the parameter's value")
	kl := fs.Float64("kl", -1, "cell: the next token's KL from the default's, nats (-1: not measured)")
	if err := fs.Parse(args[2:]); err != nil {
		return err
	}
	dir, err := modelDirOf(model)
	if err != nil {
		return err
	}
	device := int64(max(*devices, 1)) * int64(*deviceGB*1e9)
	if *deviceBytes > 0 {
		device = *deviceBytes
	}
	stats := llm.LoadPlanStats(dir, device, *devices)
	stats.Model = model
	const mib = 1 << 20
	switch verb {
	case "point":
		if *streams <= 0 || *tokens <= 0 || *peakMB <= *baseMB {
			return fmt.Errorf("analyze point: --streams, --tokens, and --peak-mb above --base-mb")
		}
		stats.Points = append(stats.Points, llm.MemPoint{Streams: *streams, Tokens: *tokens, Base: int64(*baseMB * mib), Peak: int64(*peakMB * mib), NoRoom: *noRoom})
	case "cell":
		if *load == "" || *streams <= 0 || (*param == "") != (*value == "") {
			return fmt.Errorf("analyze cell: --load, --streams, and --param with --value or neither")
		}
		// What scripts/bench/cellmetrics.py writes with CELL_JSON.
		var c llm.PlanCell
		if err := json.NewDecoder(in).Decode(&c); err != nil {
			return fmt.Errorf("analyze cell: the cell's JSON on stdin: %w", err)
		}
		c.Param, c.Value, c.Load, c.Streams, c.KL = *param, *value, *load, *streams, *kl
		c.NoRoom = max(c.NoRoom, *noRoom)
		// A cell measured again replaces the one before it.
		kept := stats.Cells[:0]
		for _, o := range stats.Cells {
			if o.Param != c.Param || o.Value != c.Value || o.Load != c.Load || o.Streams != c.Streams {
				kept = append(kept, o)
			}
		}
		stats.Cells = append(kept, c)
	case "reset":
		stats.Points, stats.Cells = nil, nil
	case "show":
		fmt.Fprintf(out, "%s on %d x %.1f GB: %d memory loads, %d cells\n", stats.Model, max(*devices, 1), float64(device)/float64(max(*devices, 1))/1e9, len(stats.Points), len(stats.Cells))
		for _, p := range stats.Points {
			fmt.Fprintf(out, "point  %2d streams of %5d tokens: %.2f -> %.2f GB%s\n", p.Streams, p.Tokens, float64(p.Base)/1e9, float64(p.Peak)/1e9, noRoomNote(p.NoRoom))
		}
		for _, c := range stats.Cells {
			name := "main's settings"
			if c.Param != "" {
				name = strings.TrimPrefix(c.Param, "MEMDOORLLM_") + "=" + c.Value
			}
			fmt.Fprintf(out, "cell   %-9s %2d streams, %s: %.1f tok/s, one stream %.1f, first token p90 %.2f s, gap p90 %.2f s, steps %d/%d/%d%s\n",
				c.Load, c.Streams, name, c.TokS, c.OneStream, c.FirstP90, c.GapP90, c.Replay, c.Record, c.Plain, noRoomNote(c.NoRoom))
		}
		return nil
	default:
		return usage
	}
	return stats.Save(dir)
}

func noRoomNote(n int) string {
	if n == 0 {
		return ""
	}
	return fmt.Sprintf(", out of device memory %d times", n)
}
