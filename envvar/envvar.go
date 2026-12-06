// Package envvar reads the environment under the project's name. A variable
// is MEMDOORLLM_X; the JANIS_X name from before the rename still works when the
// new one is not set.
package envvar

import (
	"os"
	"strings"
)

const (
	name = "MEMDOORLLM_"
	old  = "JANIS_"
)

// Getenv returns the value of key, or the old name's value when key is a
// MEMDOORLLM_ name that is unset or empty.
func Getenv(key string) string {
	v, _ := Lookup(key)
	return v
}

// Lookup is os.LookupEnv with the old-name fallback of Getenv.
func Lookup(key string) (string, bool) {
	if v := os.Getenv(key); v != "" {
		return v, true
	}
	if rest, ok := strings.CutPrefix(key, name); ok {
		return os.LookupEnv(old + rest)
	}
	return os.LookupEnv(key)
}
