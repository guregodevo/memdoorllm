package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/guregodevo/memdoorllm/evals"
)

const defaultURL = "http://127.0.0.1:8090"

// evalCmd is memdoorllm eval: the problems of a file asked of a running server
// with fixed seeds, the score written to --out. memdoorllm eval compare pairs two
// scores.
func evalCmd(args []string, out io.Writer) error {
	if len(args) > 0 && args[0] == "compare" {
		return compareCmd(args[1:], out)
	}
	if len(args) > 0 && args[0] == "failures" {
		return failuresCmd(args[1:], out)
	}
	if len(args) > 0 && args[0] == "curve" {
		return curveCmd(args[1:], out)
	}
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	u := fs.String("url", defaultURL, "the memdoorllm server")
	model := fs.String("model", "", "the model to ask (none: the one the server has loaded)")
	problems := fs.String("problems", "", "a JSONL file of {\"question\", \"answer\"}; the answer goes in \\boxed{}")
	dest := fs.String("out", "", "the score file to write")
	seed := fs.Int("seed", 1000, "problem i is asked with seed+i")
	maxTokens := fs.Int("max-tokens", 16384, "the token cap of one reply, thinking included")
	parallel := fs.Int("parallel", 1, "requests in flight (match MEMDOORLLM_PARALLEL)")
	temp := fs.Float64("temperature", 0.6, "")
	topP := fs.Float64("top-p", 0.95, "")
	topK := fs.Int("top-k", 20, "")
	effort := fs.String("effort", "high", "reasoning_effort: high thinks, none does not")
	penalty := fs.Float64("repetition-penalty", 0, "repetition_penalty, 1 for none; 0 leaves the server's own")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *problems == "" || *dest == "" {
		return errors.New("memdoorllm eval: --problems and --out are needed")
	}
	ps, set, err := evals.ReadProblems(*problems)
	if err != nil {
		return err
	}
	c := evals.Config{URL: *u, Model: *model, Seed: *seed, MaxTokens: *maxTokens, Parallel: *parallel,
		Temperature: *temp, TopP: *topP, TopK: *topK, ReasoningEffort: *effort, RepetitionPenalty: *penalty, Partial: *dest + ".partial"}
	s, err := evals.Run(context.Background(), c, ps, set)
	if err != nil {
		return fmt.Errorf("%w (the results so far are in %s: the same command again asks only what is missing)", err, c.Partial)
	}
	if err := writeJSON(*dest, s); err != nil {
		return err
	}
	os.Remove(c.Partial)
	fmt.Fprintln(out, s.Summary())
	return nil
}

// compareCmd pairs the last score with each one before it: the checkpoint,
// then any control (the checkpoint with a penalty, a bigger cap). PASS needs
// a PASS against every one, each at alpha: an intersection-union test, at
// level alpha as it stands.
func compareCmd(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("eval compare", flag.ContinueOnError)
	alpha := fs.Float64("alpha", 0.05, "PASS needs p below it against each")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 2 {
		return errors.New("memdoorllm eval compare: BASE.json [CONTROL.json...] EDITED.json")
	}
	paths := fs.Args()
	scores := make([]evals.Score, len(paths))
	for i, p := range paths {
		if err := readJSON(p, &scores[i]); err != nil {
			return err
		}
	}
	edited := scores[len(scores)-1]
	verdict := "PASS"
	for i, base := range scores[:len(scores)-1] {
		p, err := evals.Compare(base, edited)
		if err != nil {
			return fmt.Errorf("%s, %s: %w", paths[i], paths[len(paths)-1], err)
		}
		v := "FAIL"
		if p.Pass(*alpha) {
			v = "PASS"
		} else {
			verdict = "FAIL"
		}
		fmt.Fprintf(out, "| %s against %s | correct | at cap |\n|---|---|---|\n| %s | %d/%d | %d |\n| %s | %d/%d | %d |\n\n",
			filepath.Base(paths[len(paths)-1]), filepath.Base(paths[i]),
			arm(paths[i], base), p.Base, p.N, base.AtCap, arm(paths[len(paths)-1], edited), p.Edited, p.N, edited.AtCap)
		fmt.Fprintf(out, "gained %d  lost %d  p %.4f  %s  (one-sided exact sign test, alpha %g)\n\n", p.Gained, p.Lost, p.P, v, *alpha)
	}
	fmt.Fprintln(out, verdict)
	return nil
}

// failuresCmd prints what a score's wrong answers show: the counts, and a
// sample of each kind spread over the whole set, short enough for a model to
// read where the score file is not.
func failuresCmd(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("eval failures", flag.ContinueOnError)
	each := fs.Int("each", 10, "wrong answers shown of each kind: at the cap, finished wrong")
	chars := fs.Int("chars", 600, "the last characters of each one's tail")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("memdoorllm eval failures [--each 10] [--chars 600] SCORE.json")
	}
	var s evals.Score
	if err := readJSON(fs.Arg(0), &s); err != nil {
		return err
	}
	fmt.Fprint(out, evals.Failures(s, *each, *chars))
	return nil
}

// curveCmd prints, from one score at a large cap, the share of replies
// finished and right at each smaller token budget.
func curveCmd(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("eval curve", flag.ContinueOnError)
	list := fs.String("budgets", "", "token budgets, comma separated (none: the score's cap halved three times, then the cap)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("memdoorllm eval curve [--budgets 2048,4096] SCORE.json")
	}
	var s evals.Score
	if err := readJSON(fs.Arg(0), &s); err != nil {
		return err
	}
	var budgets []int
	for _, f := range strings.Split(*list, ",") {
		if f = strings.TrimSpace(f); f == "" {
			continue
		}
		t, err := strconv.Atoi(f)
		if err != nil || t <= 0 || t > s.MaxTokens || (len(budgets) > 0 && t <= budgets[len(budgets)-1]) {
			return fmt.Errorf("memdoorllm eval curve: --budgets takes rising token counts up to the score's cap, %d: %q", s.MaxTokens, f)
		}
		budgets = append(budgets, t)
	}
	fmt.Fprint(out, evals.Curve(s, budgets))
	return nil
}

// arm names a score in a table: its file, its penalty and its edits.
func arm(path string, s evals.Score) string {
	name := filepath.Base(path)
	if s.RepetitionPenalty > 0 {
		name += fmt.Sprintf(", repetition penalty %g", s.RepetitionPenalty)
	}
	if len(s.Edits) > 0 {
		name += fmt.Sprintf(", %d weights edited", len(s.Edits))
	}
	return name
}

// weightsCmd is memdoorllm weights: the weight-edit calls of a server started
// with --edit.
func weightsCmd(args []string, out io.Writer) error {
	if len(args) == 0 {
		return errors.New("memdoorllm weights shift|revert|save|load")
	}
	fs := flag.NewFlagSet("weights "+args[0], flag.ContinueOnError)
	u := fs.String("url", defaultURL, "the memdoorllm server, started with --edit")
	match := fs.String("match", "", "shift: a regular expression the weights' names match")
	by := fs.Float64("by", 0, "shift: the value added to every element")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	ctx := context.Background()
	var answer struct {
		Edits []string `json:"edits"`
	}
	switch args[0] {
	case "shift":
		n, err := shift(ctx, *u, *match, *by)
		if err != nil {
			return err
		}
		fmt.Fprintf(out, "shifted %d weights by %+g\n", n, *by)
		return nil
	case "revert":
		if err := evals.Call(ctx, http.MethodPost, *u+"/v1/weights/revert", map[string]any{}, &answer); err != nil {
			return err
		}
		fmt.Fprintln(out, "reverted: the checkpoint's weights")
		return nil
	case "save", "load":
		if fs.NArg() != 1 {
			return fmt.Errorf("memdoorllm weights %s PATH", args[0])
		}
		// The server reads and writes the path on this host, from its own
		// directory: it gets the path from here.
		p, err := filepath.Abs(fs.Arg(0))
		if err != nil {
			return err
		}
		if err := evals.Call(ctx, http.MethodPost, *u+"/v1/weights/"+args[0], map[string]string{"path": p}, &answer); err != nil {
			return err
		}
		fmt.Fprintf(out, "%s %s: %d weights edited\n", args[0], p, len(answer.Edits))
		return nil
	}
	return fmt.Errorf("memdoorllm weights: %q is not shift, revert, save or load", args[0])
}

// shift adds by to every element of each weight whose name matches.
func shift(ctx context.Context, u, match string, by float64) (int, error) {
	if match == "" {
		return 0, errors.New("memdoorllm weights shift: --match is needed")
	}
	re, err := regexp.Compile(match)
	if err != nil {
		return 0, err
	}
	var list struct {
		Data []struct {
			Name string `json:"name"`
		} `json:"data"`
	}
	if err := evals.Call(ctx, http.MethodGet, u+"/v1/weights", nil, &list); err != nil {
		return 0, err
	}
	n := 0
	for _, w := range list.Data {
		if !re.MatchString(w.Name) {
			continue
		}
		at := u + "/v1/weights/" + url.PathEscape(w.Name)
		var cur struct {
			Values []float32 `json:"values"`
		}
		if err := evals.Call(ctx, http.MethodGet, at, nil, &cur); err != nil {
			return n, fmt.Errorf("%s: %w", w.Name, err)
		}
		for i := range cur.Values {
			cur.Values[i] += float32(by)
		}
		if err := evals.Call(ctx, http.MethodPost, at, map[string]any{"values": cur.Values}, nil); err != nil {
			return n, fmt.Errorf("%s: %w", w.Name, err)
		}
		n++
	}
	if n == 0 {
		return 0, fmt.Errorf("memdoorllm weights shift: no weight's name matches %s", match)
	}
	return n, nil
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}
