// Command memdoorllm runs the local models on this machine the way llama.cpp or
// Ollama does, for any OpenAI-compatible client:
//
//	memdoorllm pull [NAME]                download a model (none: the one that fits this machine)
//	memdoorllm draft NAME FROM            NAME's multi-token prediction layers, from FROM's checkpoint (mtp.safetensors)
//	memdoorllm list                       the installed models
//	memdoorllm serve [--port N] [--model NAME] [--host ADDR] [--detach] [--edit]
//	memdoorllm start [--port N] [--model NAME] [--host ADDR] [--log FILE] [--edit]   serve --detach
//	memdoorllm stop [--port N]            stop it gracefully (SIGKILL after 10 s)
//	memdoorllm restart [--port N] [flags] stop, then start on the same flags, or the ones given; none running: start
//	memdoorllm status [--port N]          pid, version, model, uptime, and whether /health answers
//	memdoorllm eval --problems F --out S  a problems file asked of a server with fixed seeds, scored
//	memdoorllm eval compare BASE [CONTROL...] EDITED   the last score paired with each before it: PASS or FAIL
//	memdoorllm eval failures SCORE   the wrong answers' counts and a sample of their tails
//	memdoorllm eval curve SCORE   the share finished and right at each smaller token budget
//	memdoorllm weights shift|revert|save|load   the weight edits of a server started with --edit
//	memdoorllm version                    the release this binary is
//
// serve answers GET /v1/models and POST /v1/chat/completions (streamed or
// not, with tools) on 127.0.0.1:8090 by default. A client on another
// machine reaches it through the host the gateway runs on (Memdoor:
// `memdoor --gateway ssh://you@box connect local --base http://localhost:8090/v1`).
package main

import (
	"fmt"
	"os"

	"github.com/guregodevo/memdoorllm/hostfit"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "list":
		list()
	case "pull":
		if err := pull(os.Args[2:]); err != nil {
			fail(err)
		}
	case "draft":
		if err := draft(os.Args[2:]); err != nil {
			fail(err)
		}
	case "serve":
		run(os.Args[2:])
	case "start":
		startCmd(os.Args[2:])
	case "stop":
		stopCmd(os.Args[2:])
	case "restart":
		restartCmd(os.Args[2:])
	case "status":
		statusCmd(os.Args[2:])
	case "eval":
		if err := evalCmd(os.Args[2:], os.Stdout); err != nil {
			fail(err)
		}
	case "explain":
		if err := explainCmd(os.Args[2:], os.Stdout); err != nil {
			fail(err)
		}
	case "analyze":
		if err := analyzeCmd(os.Args[2:], os.Stdin, os.Stdout); err != nil {
			fail(err)
		}
	case "weights":
		if err := weightsCmd(os.Args[2:], os.Stdout); err != nil {
			fail(err)
		}
	case "upgrade":
		if err := upgrade(os.Args[2:]); err != nil {
			fail(err)
		}
	case "version", "--version", "-v":
		fmt.Println("memdoorllm " + version)
	default:
		usage()
		os.Exit(2)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, `usage: memdoorllm pull [NAME]
       memdoorllm draft NAME FROM
       memdoorllm list
       memdoorllm serve   [--port 8090] [--host 127.0.0.1] [--model NAME] [--detach] [--log FILE] [--edit]
       memdoorllm start   [--port 8090] [--host 127.0.0.1] [--model NAME] [--log FILE] [--edit]
       memdoorllm stop    [--port 8090]
       memdoorllm restart [--port 8090] [--host ADDR] [--model NAME] [--log FILE] [--edit]
       memdoorllm status  [--port 8090]
       memdoorllm eval    --problems FILE.jsonl --out SCORE.json [--url URL] [--model NAME] [--seed 1000] [--max-tokens 16384] [--parallel 1] [--effort high] [--repetition-penalty R]
       memdoorllm eval compare [--alpha 0.05] BASE.json [CONTROL.json...] EDITED.json
       memdoorllm eval failures [--each 10] [--chars 600] SCORE.json
       memdoorllm eval curve [--budgets 2048,4096] SCORE.json
       memdoorllm explain MODEL [--device-gb 33.7] [--devices 1] [--split K] [--streams N] [--context 2048] [--gb-per-s G] [--recorded] [--fits] [--json]
                          [--load L] [--max-first-token S] [--max-gap S] [--min-stream-tok-s T] [--max-kl K] [--env]
       memdoorllm analyze run|cell|show|reset MODEL [--device-gb 33.7] [--devices 1] ...
       memdoorllm weights shift --match REGEXP --by DELTA [--url URL]
       memdoorllm weights revert|save|load [--url URL] [PATH]
       memdoorllm upgrade [--check] [--force] [VERSION]
       memdoorllm version`)
}

func list() {
	models, err := hostfit.ListInstalled()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if len(models) == 0 {
		fmt.Println("no model installed: memdoorllm serves the mlx-community models in " + hostfit.CacheDir())
		return
	}
	host, _ := hostfit.Detect()
	for _, m := range models {
		fmt.Printf("%s %-40s %s\n", host.Rate(m.Name).Flag(), m.Name, hostfit.HumanSize(m.SizeBytes))
	}
}

func run(args []string) {
	f := newServeFlags("serve")
	detach := f.fs.Bool("detach", false, "pull the model if missing, serve in the background, and return once it has answered (memdoorllm start)")
	_ = f.fs.Parse(args)
	if *detach {
		detachServe(*f.host, *f.port, f.modelName(), *f.log, *f.edit)
		return
	}
	serveForeground(f)
}
