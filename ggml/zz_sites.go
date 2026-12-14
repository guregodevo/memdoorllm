//go:build ggml

package ggml

import (
	"fmt"
	"os"
	"sort"
	"sync"
	"time"
)

var zzSitesOn = os.Getenv("ZZ_SITES") == "1"
var zzSiteMu sync.Mutex
var zzSiteCounts = map[string]int{}

func zzSite() {
	if !zzSitesOn {
		return
	}
	s := profSite()
	zzSiteMu.Lock()
	zzSiteCounts[s]++
	zzSiteMu.Unlock()
}

// ZZSitesDump prints the counts since the last dump.
func ZZSitesDump(tag string) {
	if !zzSitesOn {
		return
	}
	zzSiteMu.Lock()
	defer zzSiteMu.Unlock()
	type kv struct {
		k string
		v int
	}
	var l []kv
	tot := 0
	for k, v := range zzSiteCounts {
		l = append(l, kv{k, v})
		tot += v
	}
	sort.Slice(l, func(i, j int) bool { return l[i].v > l[j].v })
	if tag == "small" {
		zzSiteCounts = map[string]int{}
		return
	}
	fmt.Fprintf(os.Stderr, "zz sites %s: %d ops\n", tag, tot)
	for _, e := range l[:min(len(l), 60)] {
		fmt.Fprintf(os.Stderr, "zz %6d %s\n", e.v, e.k)
	}
	zzSiteCounts = map[string]int{}
}

var _ = time.Now

