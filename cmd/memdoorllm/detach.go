package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"

	"github.com/guregodevo/memdoorllm/hostfit"
)

// detachServe is `serve --detach`, for a CI job or a script: the model named,
// else the one that fits this machine, pulled when it is missing, the server started in the background on the same flags,
// and the command returns once that server has answered one request with the
// model. Its first answer lays the weights out for the CPU's kernels (half a
// minute for an 8B on four vCPUs): paid here, not by the first client. The
// server's output goes to logPath; a server that dies prints it and fails.
func detachServe(host string, port int, model, logPath string, edit bool) {
	// Another server already on the port would answer for this one.
	addr := net.JoinHostPort(host, fmt.Sprint(port))
	if l, err := net.Listen("tcp", addr); err != nil {
		fail(fmt.Errorf("memdoorllm serve: %s is taken: %w", addr, err))
	} else {
		l.Close()
	}
	if model == "" {
		host, _ := hostfit.Detect()
		m, err := pickModel(&http.Client{}, host)
		if err != nil {
			fail(err)
		}
		model = m
	}
	if !installed(model) {
		if err := pull([]string{model}); err != nil {
			fail(err)
		}
	}
	if logPath == "" {
		logPath = filepath.Join(os.TempDir(), fmt.Sprintf("memdoorllm-%d.log", port))
	}
	// Appended: a restart keeps the output of the server it replaced.
	log, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		fail(err)
	}
	self, err := os.Executable()
	if err != nil {
		fail(err)
	}
	args := []string{"serve", "--host", host, "--port", fmt.Sprint(port), "--model", model}
	if edit {
		args = append(args, "--edit")
	}
	cmd := exec.Command(self, args...)
	cmd.Stdout, cmd.Stderr = log, log
	cmd.Env = append(os.Environ(), logEnv+"="+logPath)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		fail(err)
	}
	exited := make(chan struct{})
	go func() { _ = cmd.Wait(); close(exited) }()
	dead := func(what string) {
		out, _ := os.ReadFile(logPath)
		fmt.Fprintf(os.Stderr, "memdoorllm serve %s:\n%s", what, out)
		os.Exit(1)
	}

	base := "http://" + net.JoinHostPort(dialHost(host), fmt.Sprint(port)) + "/v1"
	probe := &http.Client{Timeout: 2 * time.Second}
	ready := time.Now().Add(10 * time.Minute)
	for {
		select {
		case <-exited:
			dead("stopped before it answered")
		default:
		}
		if resp, err := probe.Get(base + "/models"); err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				break
			}
		}
		if time.Now().After(ready) {
			_ = cmd.Process.Kill()
			dead("did not answer in 10 minutes")
		}
		time.Sleep(time.Second)
	}
	body, _ := json.Marshal(map[string]any{"model": model, "max_tokens": 1,
		"messages": []map[string]string{{"role": "user", "content": "ok"}}})
	client := &http.Client{Timeout: 30 * time.Minute}
	resp, err := client.Post(base+"/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		dead("failed its first answer: " + err.Error())
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		dead("failed its first answer: " + resp.Status)
	}
	pid := cmd.Process.Pid
	_ = cmd.Process.Release()
	served := model
	if served == "" {
		served = "the models a request names"
	}
	fmt.Printf("✓ memdoorllm serving %s on %s (pid %d, log %s)\n", served, base, pid, logPath)
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
