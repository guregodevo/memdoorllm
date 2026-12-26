package serve

import (
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"
)

// Grant is the permit an endpoint in front of memdoorllm (gpudoor's pool,
// `pool serve --redirect`) gives a client for one call on this host: who
// asks, for which model and run, until when, with what cap on output
// tokens. The client carries it as `?grant=…`.
//
// On the wire it is two base64url parts (no padding) joined by a dot: the
// JSON of this struct, and the endpoint's Ed25519 signature over the first
// part's bytes as sent. gpudoor's package grant writes it.
type Grant struct {
	Key       string `json:"kid"`                  // the API key's id at the endpoint, never the key
	Model     string `json:"model"`                // the model the call names
	Run       string `json:"run"`                  // the client's run
	Host      string `json:"host"`                 // the host it is for
	Expires   int64  `json:"exp"`                  // Unix seconds: the call must start before
	MaxTokens int    `json:"max_tokens,omitempty"` // cap on output tokens, 0 for none
}

// Grants makes a server answer model calls only to a valid grant: memdoorllm
// then faces the internet behind an endpoint that holds the keys and the
// accounts. Each check is local; memdoorllm calls nobody.
type Grants struct {
	Key  ed25519.PublicKey // the endpoint's public key
	Host string            // this host's name at the endpoint; a grant for another is refused
	now  func() time.Time
}

// Why a grant is refused. Each is a 401.
var (
	errNoGrant        = errors.New("a grant is needed: ?grant=… from the endpoint")
	errGrantMalformed = errors.New("the grant is not a grant")
	errGrantSignature = errors.New("the grant is not signed by the endpoint")
	errGrantExpired   = errors.New("the grant has expired")
	errGrantHost      = errors.New("the grant is for another host")
	errGrantModel     = errors.New("the grant is for another model")
)

// ParseGrantKey reads an endpoint's public key: 32 bytes, base64url without
// padding, as `gpudoor grant pubkey` prints it.
func ParseGrantKey(s string) (ed25519.PublicKey, error) {
	b, err := base64.RawURLEncoding.DecodeString(strings.TrimSpace(s))
	if err != nil || len(b) != ed25519.PublicKeySize {
		return nil, errors.New("a grant key is 32 bytes, base64url without padding")
	}
	return ed25519.PublicKey(b), nil
}

// verify is the grant in s when the endpoint signed it, it has not expired
// and it is for this host. The model is checked by forModel, once the
// request's body is read.
func (g *Grants) verify(s string) (Grant, error) {
	var out Grant
	if s == "" {
		return out, errNoGrant
	}
	payload, sig, ok := strings.Cut(s, ".")
	if !ok {
		return out, errGrantMalformed
	}
	sb, err := base64.RawURLEncoding.DecodeString(sig)
	if err != nil {
		return out, errGrantMalformed
	}
	if !ed25519.Verify(g.Key, []byte(payload), sb) {
		return out, errGrantSignature
	}
	b, err := base64.RawURLEncoding.DecodeString(payload)
	if err != nil || json.Unmarshal(b, &out) != nil {
		return out, errGrantMalformed
	}
	now := time.Now
	if g.now != nil {
		now = g.now
	}
	switch {
	case now().Unix() >= out.Expires:
		return out, errGrantExpired
	case out.Host != g.Host:
		return out, errGrantHost
	}
	return out, nil
}

// modelName is a model as a grant, a request and the cache compare it: without the
// mlx-community/ prefix memdoorllm also accepts.
func modelName(s string) string { return strings.TrimPrefix(s, "mlx-community/") }

// granted is the request's grant on a server that needs one, nil on a
// server that does not. ok false: the 401 is written. The query string is
// read here and nowhere logged.
func (s *Server) granted(w http.ResponseWriter, r *http.Request) (g *Grant, ok bool) {
	if s.Grants == nil {
		return nil, true
	}
	got, err := s.Grants.verify(r.URL.Query().Get("grant"))
	if err != nil {
		refuseGrant(w, err)
		return nil, false
	}
	return &got, true
}

func refuseGrant(w http.ResponseWriter, err error) {
	w.Header().Set("WWW-Authenticate", "Grant")
	writeError(w, http.StatusUnauthorized, err.Error())
}

// needsGrant closes a route that has no grant of its own on a server that
// needs one: only a chat call can carry one.
func (s *Server) needsGrant(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.Grants != nil {
			refuseGrant(w, errors.New("this route is closed on a server that needs grants"))
			return
		}
		next(w, r)
	}
}
