// Command llmsmoke proves memdoor can embed the engine in-process: load a model
// from the HF cache and run one chat, no subprocess/HTTP.
//
// Usage: llmsmoke [model-name-substring] [prompt]
// Defaults to Qwen2.5-3B-Instruct-4bit. Set MEMDOORLLM_BACKEND=cpu (on a Mac) to
// run the pure-Go CPU backend instead of MLX — running it both ways on the same
// model at temp=0 is how we verify the CPU forward matches MLX end-to-end.
package main

import (
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"os"
	"path/filepath"
	"runtime/pprof"
	"strconv"
	"time"

	"github.com/guregodevo/memdoorllm"
	"github.com/guregodevo/memdoorllm/hostfit"
)

func main() {
	model := "Qwen2.5-3B-Instruct-4bit"
	prompt := "What is the capital of France? Answer in one short sentence."
	if len(os.Args) > 1 {
		model = os.Args[1]
	}
	if len(os.Args) > 2 {
		prompt = os.Args[2]
	}

	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--mlx-community--"+model+"/snapshots/*"))
	if len(dirs) == 0 {
		fmt.Printf("model %q not cached\n", model)
		os.Exit(1)
	}

	backend := envvar.Getenv("MEMDOORLLM_BACKEND")
	if backend == "" {
		backend = "mlx (default)"
	}
	fmt.Printf("backend=%s model=%s\n", backend, model)

	eng, err := llm.Open(dirs[0])
	if err != nil {
		panic(err)
	}
	defer eng.Close()
	fmt.Println("loaded:", eng.ModelType())

	// MEMDOORLLM_WARMUP=1 runs the chat once before the one timed and
	// profiled: weights converted or read at their first use are not in it.
	if envvar.Getenv("MEMDOORLLM_WARMUP") == "1" {
		n, _ := strconv.Atoi(envvar.Getenv("MEMDOORLLM_MAXTOK"))
		if n <= 0 {
			n = 32
		}
		eng.Chat([]llm.Message{{Role: "user", Content: prompt}}, llm.Options{Temp: 0, MaxTokens: n})
	}

	// MEMDOORLLM_CPUPROFILE=path writes a CPU profile around the generation.
	if p := envvar.Getenv("MEMDOORLLM_CPUPROFILE"); p != "" {
		f, ferr := os.Create(p)
		if ferr != nil {
			panic(ferr)
		}
		_ = pprof.StartCPUProfile(f)
		defer pprof.StopCPUProfile()
	}

	maxTok := 32
	if v := envvar.Getenv("MEMDOORLLM_MAXTOK"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			maxTok = n
		}
	}
	start := time.Now()
	reply := eng.Chat([]llm.Message{
		{Role: "user", Content: prompt},
	}, llm.Options{Temp: 0, MaxTokens: maxTok})
	dur := time.Since(start)
	ntok := eng.NumTokens(reply)
	fmt.Printf("REPLY: %s\n", reply)
	fmt.Printf("[%d tok in %.1fs → %.2f tok/s]\n", ntok, dur.Seconds(), float64(ntok)/dur.Seconds())
}
