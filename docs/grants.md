# Behind an endpoint that holds the keys (grants)

An endpoint in front of memdoorllm (hyperscalr's `pool serve --redirect`) checks the client's API key and redirects the call to this host with a grant. Started with the endpoint's public key, memdoorllm answers a model call only to a grant the endpoint signed. It calls nobody to check one. Off unless set.

| Variable | Is |
|---|---|
| `MEMDOORLLM_GRANT_KEY` | the endpoint's Ed25519 public key (32 bytes, base64url, as `hyperscalr grant pubkey` prints it), or a file that holds it |
| `MEMDOORLLM_GRANT_HOST` | this host's name at the endpoint; a grant names the host it is for |

| With both set | |
|---|---|
| `POST /v1/chat/completions?grant=…` | answered when the grant is signed by the key, has not expired, names this host and names the model in the request's body; else 401 with the reason |
| The grant's `max_tokens` | caps the reply, over a request that asks for more or for none |
| `POST /v1/systemone` | 401: it has no grant |
| `--edit` | refused at start |
| `GET /health`, `GET /v1/models`, `GET /metrics` | open, as before |

With these also set, memdoorllm tells the endpoint what each granted call cost:

| Variable | Is |
|---|---|
| `MEMDOORLLM_USAGE_URL` | the endpoint's intake (`https://<endpoint>/v1/usage`) |
| `MEMDOORLLM_USAGE_KEY` | this host's usage key (`hyperscalr usage key HOST`), or a file that holds it |
| `MEMDOORLLM_USAGE_SPOOL` | where reports wait (default `memdoorllm/usage-PORT.jsonl` in the user's cache folder) |

After each answered granted call memdoorllm posts one JSON report: `id` (the completion's id), `kid`, `run`, `model`, `host`, `prompt_tokens`, `completion_tokens` (the reply's own `usage`, streamed or not), `finish_reason`, `started`, `seconds`. The header `X-Memdoorllm-Signature` is `sha256=` and the hex HMAC-SHA256 of the body with the usage key. A report is written to the spool before it is posted and removed when the endpoint answers 2xx; until then it is posted again, 1 s to 60 s apart, across a restart of memdoorllm. A call that failed or that the client left is not reported.

A grant is `base64url(JSON) "." base64url(signature)`, no padding; the signature is over the first part as sent. The JSON has `kid` (the API key's id), `model`, `run`, `host`, `exp` (Unix seconds) and `max_tokens`. The query string is not logged.
