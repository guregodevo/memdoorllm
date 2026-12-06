package serve

import (
	"bufio"
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// UsageReport is what one granted call cost, as its reply's usage said.
type UsageReport struct {
	ID               string  `json:"id"`    // the completion's id: the endpoint counts a report once
	Key              string  `json:"kid"`   // the grant's key id
	Run              string  `json:"run"`   // the grant's run
	Model            string  `json:"model"` // the grant's model
	Host             string  `json:"host"`  // this host, as the grant named it
	PromptTokens     int     `json:"prompt_tokens"`
	CachedTokens     int     `json:"cached_tokens"` // of PromptTokens, those the caches held already
	CompletionTokens int     `json:"completion_tokens"`
	Finish           string  `json:"finish_reason"`
	Started          int64   `json:"started"` // Unix seconds
	Seconds          float64 `json:"seconds"` // from the request to the end of the reply
}

// UsageSignature is the header a report is signed in:
// "sha256=" and the hex HMAC-SHA256 of the body with the host's usage key.
const UsageSignature = "X-Memdoorllm-Signature"

// Reporter posts each report to the endpoint until the endpoint accepts
// it. A report is on disk (Spool) from the moment it is made until then:
// an endpoint that is down, or a memdoorllm that restarts, loses none.
type Reporter struct {
	url    string
	secret []byte
	spool  string
	client *http.Client
	logf   func(string, ...any)
	retry  time.Duration // the longest wait between rounds

	mu      sync.Mutex
	pending []UsageReport
	wake    chan struct{}
}

// NewReporter reads the reports spool still holds and starts posting.
func NewReporter(url string, secret []byte, spool string, logf func(string, ...any)) (*Reporter, error) {
	if url == "" || len(secret) == 0 || spool == "" {
		return nil, errors.New("a usage reporter needs the endpoint's address, the host's usage key and a spool file")
	}
	r := &Reporter{url: url, secret: secret, spool: spool, logf: logf, retry: time.Minute,
		client: &http.Client{Timeout: 30 * time.Second}, wake: make(chan struct{}, 1)}
	if err := os.MkdirAll(filepath.Dir(spool), 0o700); err != nil {
		return nil, err
	}
	f, err := os.Open(spool)
	switch {
	case errors.Is(err, os.ErrNotExist):
	case err != nil:
		return nil, err
	default:
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			var u UsageReport
			if json.Unmarshal(sc.Bytes(), &u) == nil && u.ID != "" {
				r.pending = append(r.pending, u)
			}
		}
		f.Close()
	}
	go r.loop()
	return r, nil
}

// Report keeps u on disk and has it posted.
func (r *Reporter) Report(u UsageReport) {
	r.mu.Lock()
	r.pending = append(r.pending, u)
	err := r.save()
	r.mu.Unlock()
	if err != nil {
		r.logf("usage: %s not written, the report is in memory only: %v", r.spool, err)
	}
	select {
	case r.wake <- struct{}{}:
	default:
	}
}

// Pending is how many reports the endpoint has not accepted yet.
func (r *Reporter) Pending() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.pending)
}

// save writes the pending reports, one a line. Called with mu held.
func (r *Reporter) save() error {
	var b bytes.Buffer
	for _, u := range r.pending {
		line, _ := json.Marshal(u)
		b.Write(line)
		b.WriteByte('\n')
	}
	tmp := r.spool + ".tmp"
	if err := os.WriteFile(tmp, b.Bytes(), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, r.spool)
}

func (r *Reporter) loop() {
	wait := time.Second
	for {
		r.mu.Lock()
		todo := append([]UsageReport(nil), r.pending...)
		r.mu.Unlock()
		failed := false
		for _, u := range todo {
			if err := r.post(u); err != nil {
				if !failed {
					r.logf("usage: %d reports wait, the endpoint did not accept one: %v", len(todo), err)
				}
				failed = true
				continue
			}
			r.mu.Lock()
			for i := range r.pending {
				if r.pending[i].ID == u.ID {
					r.pending = append(r.pending[:i], r.pending[i+1:]...)
					break
				}
			}
			if err := r.save(); err != nil {
				r.logf("usage: %s not written: %v", r.spool, err)
			}
			r.mu.Unlock()
		}
		if !failed {
			wait = time.Second
			<-r.wake
			continue
		}
		select {
		case <-r.wake:
		case <-time.After(wait):
		}
		if wait *= 2; wait > r.retry {
			wait = r.retry
		}
	}
}

// SignUsage is the UsageSignature header for body under a host's key.
func SignUsage(secret, body []byte) string {
	m := hmac.New(sha256.New, secret)
	m.Write(body)
	return "sha256=" + hex.EncodeToString(m.Sum(nil))
}

func (r *Reporter) post(u UsageReport) error {
	body, _ := json.Marshal(u)
	req, err := http.NewRequest(http.MethodPost, r.url, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(UsageSignature, SignUsage(r.secret, body))
	resp, err := r.client.Do(req)
	if err != nil {
		return err
	}
	resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return fmt.Errorf("%s", resp.Status)
	}
	return nil
}
