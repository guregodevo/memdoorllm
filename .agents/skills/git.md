---
name: git
description: How changes reach memdoorllm - the branch per task, the commit message and the agent co-author trailer, rebasing on main, pushing over ssh (and what to do when ssh or the gh token is dead), and the PR body a change carries
user-invocable: true
disable-model-invocation: false
---

# Getting a change into memdoorllm

Work on a branch, commit each change with its reason and what proved it, rebase on `origin/main` before pushing, open a PR. The repo is `git@github.com:guregodevo/memdoorllm.git`; `main` is what the next `git pull` gets.

## Branch, commit, rebase

| Step | Rule |
|---|---|
| Branch | one task, one branch (`fix/<what>`, `feat/<what>`, `docs/<what>`); never commit to `main` in the working checkout. A local branch whose name upstream has since reused (`reply-to-window`) is still yours — push to a fresh name instead of force-pushing over theirs |
| Before work | `git fetch origin && git log --oneline origin/main -3` — what landed while you were away is what you build on |
| Rebase | `git rebase origin/main`, never `merge` main into your branch. A commit already upstream (same change under another hash, e.g. merged as a squash) is dropped: git will show it as a conflict — `git rebase --skip`, then confirm the file's content matches main (`git diff origin/main -- <file>` empty) |
| After rebase | `go build ./...` and the tests the change names, on the rebased tree, before pushing |
| Push | `git push -u origin HEAD:refs/heads/<branch>`; `-u` on the first push, plain `git push` after. Never `--force` a shared branch |

## The commit message

| Part | Rule |
|---|---|
| Title | what changed, not a ticket number: `analyze: the default grid stops at MEMDOORLLM_PARALLEL`; `fix(describe): …`; a bare verb is fine (`tests: …`). No trailing period |
| Body | why (the measurement or the bug that forced it, with numbers), what it does, and what was verified — a sentence, not a list of files (`git show --stat` already lists them). Mention the issue: `(memdoorllm#526)`, `Fixes #530` |
| Agent trailer | every commit an agent writes ends with, on its own line after a blank line: `Co-authored-by: Memdoor Coder <356249678+memdoor@users.noreply.github.com>`. Never alter it, never drop it, never add it to a commit a person wrote |
| Trailer | check `git log -3 --format=%B` for the house style before your first commit in a session |

## Pushing: ssh and the login

The remote is ssh: `git@github.com:guregodevo/memdoorllm.git`, key `~/.ssh/id_ed25519`. `gh auth login -h github.com` sets up both the token (for `gh pr`, `gh issue`) and the ssh key; the protocol answer is SSH.

| Failure | What it means | Do |
|---|---|---|
| `No user exists for uid 501` (ssh, any host) | the local passwd lookup is broken in this shell — ssh cannot resolve your own uid, so it dies before the network. Not a GitHub problem, not a key problem; the same command fails for `ssh -T git@github.com` and even `ssh root@127.0.0.1` | do not debug the key: check `id -p` / `python3 -c 'import pwd; pwd.getpwuid(501)'`. Run the push from a normal terminal window (a login shell where the uid resolves), or `gh auth login -h github.com` + `gh auth setup-git` and push over https in that window |
| `gh auth status` → `The token in default is invalid` | the stored token is stale or the keychain read fails (`git credential-osxkeychain get` → `failed to get: -50`) | `gh auth login -h github.com` (web browser, one-time code), answer SSH, upload `~/.ssh/id_ed25519.pub`; then `gh auth status` shows the account and `gh auth token` returns a token |
| `curl: (6) Could not resolve host` for github but `--resolve api.github.com:443:140.82.121.6` answers 200 | DNS is flaky, not the network | retry; the API can still be used by IP for a one-off check |
| `! [rejected] … (fetch first)` | upstream moved: rebase and push again | `git fetch origin && git rebase origin/main && git push` |
| the push is impossible out of the box (uid lookup dead, DNS dead, no token) | do **not** route around it by writing the branch or PR through the GitHub REST API with a hand-made token | git over https with a device-flow token: the section below. Only if that is refused too, stop and leave the commits on the local branch. A branch built through the API is a different commit object: it loses the file mode (100755 → 100644, a script stops being executable) and its sha no longer matches the local one |

If a push is impossible from this shell, say so plainly and leave the commits on the local branch; do not rewrite history or move the change elsewhere to route around it.

## When ssh, DNS, TLS and the keychain all fail at once: restart the agent's host first

These all go through macOS system services (user lookup, name resolution, certificate checks, the keychain). When they fail together while `dig` still answers, suspect the process the agent runs under, not GitHub: on 2026-12-25 the failing commands were children of a `memdoor gateway` started at 12:30, whose parent was `launchd`, and the terminal app (cmux) had been restarted at 22:13. A shell opened in the new cmux, same machine and same minute, had ssh, DNS and `gh` all working. The likely cause is that the gateway outlived the login session it was started from; restarting it was not yet tried when this was written.

| Step | Do |
|---|---|
| 1. Find the host | walk up from `$$` with `ps -o pid,ppid,lstart,command -p <pid>`: a long-lived host with parent 1, older than the terminal app, is the suspect |
| 2. Compare | ask the person to run `ssh -T git@github.com` and `gh auth status` in a fresh terminal window. Both work there: the shell is the problem |
| 3. Fix | ask the person to restart the gateway from that window, or to push from it. Never kill the gateway yourself: other agents may be running under it |
| 4. Before asking for any login | `gh pr view <N> --json state,headRefOid` from the working window: a PR already merged takes no more commits, they need a new branch and a new PR |

The https route below is the fallback, for when the host cannot be restarted. It costs the person a login code each time.

## Fallback: git over https

A shell can be broken in two ways at once and still push: `getpwuid(501)` fails (so **ssh dies for every host**) and `getaddrinfo` fails (so **https cannot resolve github.com**), while `dig` still answers. The way that worked on 2026-12-25, with no API call:

| Step | Command |
|---|---|
| 1. Check what is broken | `python3 -c 'import pwd; pwd.getpwuid(501)'`; `python3 -c 'import socket; socket.getaddrinfo("github.com",443)'`; `dig +short github.com @$(grep nameserver /etc/resolv.conf \| head -1 \| awk '{print $2}')` |
| 2. A local CONNECT proxy that resolves names with `dig` | a ~40-line Python script on `127.0.0.1:8899`: read `CONNECT host:port`, `dig +short host @<nameserver>`, connect by IP, pump both ways. Then `HTTPS_PROXY=http://127.0.0.1:8899 curl -s -o /dev/null -w '%{http_code}' https://api.github.com` → 200 |
| 3. A token: the device flow, the person approves | `curl -s -X POST https://github.com/login/device/code -H 'Accept: application/json' -d 'client_id=178c6fc778ccc68e1d6a&scope=repo%20read%3Aorg%20gist'` prints `user_code`; **ask the person** to enter it at https://github.com/login/device; poll `POST https://github.com/login/oauth/access_token` with `-d "client_id=…&device_code=…&grant_type=urn:ietf:params:oauth:grant-type:device_code"` until `access_token` appears. `client_id` 178c6fc778ccc68e1d6a is the gh CLI's public one (no secret needed) |
| 4. git over https instead of ssh | `GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf GIT_CONFIG_VALUE_0=git@github.com:` rewrites the remote for that one command; no config file is edited |
| 5. the token for git, never printed | write it to a `chmod 600` file for the one command; `GIT_ASKPASS` a tiny script: `case "$1" in *Username*) echo gregoryd;; *) cat /tmp/tok.txt;; esac`, `chmod 700`; `GIT_TERMINAL_PROMPT=0` so git never hangs on a prompt; delete both in step 7. Never echo the token into the transcript |
| 6. push | `HTTPS_PROXY=http://127.0.0.1:8899 GIT_ASKPASS=… git push --force-with-lease=refs/heads/BR:s <local>:refs/heads/<branch>` — **fetch the branch first** so the lease knows its sha (`--force-with-lease` with no sha says "stale info"). A force-push here is to replace a branch an earlier API-built commit wrote |
| 7. clean up | `pkill -f dnsproxy.py`; `rm -f /tmp/tok.txt /tmp/askpass.sh`; never leave the token in a file or in the transcript |

What does **not** work in that shell, so do not spend turns on it: `gh` (TLS verify: `x509: OSStatus -26276`, and `SSL_CERT_FILE` does not fix it), `git` over ssh or https without the rewriting config (`url.insteadOf` is what picks https), the keychain (`git credential-osxkeychain get` → `-50`), `osascript` (`do shell script` is a syntax error in this build), and `launchctl kickstart`/`asuser` (`141: Reentrancy avoided`).

## The PR

`gh pr create --base main --head <branch> --title <the commit title> --body-file -`. The body is tables where it helps: what changed and why (the numbers), what was verified (commands and their result, honest about what was **not** run), what was not touched, and the issue links (`Fixes #N`). A docs PR says which doc rows it corrects and from what to what.

Never write a branch or a PR through the GitHub REST API when `git push` is blocked: the API-built commit is a different object (it dropped a script 100755 → 100644) and its sha stops matching the local branch. Push with git; open the PR with `gh pr create` from a terminal where `gh` works.

## Traps

| Trap | What happened |
|---|---|
| Pushing a branch whose remote name someone else reused | `origin/reply-to-window` sat on an old commit (`52cdc45`) the rebased history did not contain: push rejected as non-fast-forward. Pushed to `fix/<what>` instead and opened the PR from it |
| `git checkout <file>` to undo an edit | it restored the file to `origin`'s version and silently deleted a test that only existed in the index (uncommitted): `git diff` showed two tests gone. Read `git status` + `git diff --stat` right after any checkout/restore, and restore untracked work from the reflog or a copy |
| Rebase exit code 0 with a commit missing | the commit was already upstream (squashed): it is dropped, not lost. Confirm the content is on main before redoing it |
| An untracked doc left in the tree | `docs/w-measure-*.md`, `docs/primer.md` in this checkout are the person's: never commit or delete them unasked |
