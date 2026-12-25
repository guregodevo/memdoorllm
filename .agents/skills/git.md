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
| the push is impossible from the shell (uid lookup dead, no token) | do **not** route around it by writing the branch or PR through the GitHub REST API with a hand-made token | stop, say so, and leave the commits on the local branch for a terminal where `git push` works. A branch built through the API is a different commit object: it loses the file mode (100755 → 100644, a script stops being executable) and the sha no longer matches the local one |

If a push is impossible from this shell, say so plainly and leave the commits on the local branch; do not rewrite history or move the change elsewhere to route around it.

## The PR

`gh pr create --base main --head <branch> --title <the commit title> --body-file -` (or the API with a JSON body). The body is tables where it helps: what changed and why (the numbers), what was verified (commands and their result, honest about what was **not** run), what was not touched, and the issue links (`Fixes #N`). A docs PR says which doc rows it corrects and from what to what.

## Traps

| Trap | What happened |
|---|---|
| Pushing a branch whose remote name someone else reused | `origin/reply-to-window` sat on an old commit (`52cdc45`) the rebased history did not contain: push rejected as non-fast-forward. Pushed to `fix/<what>` instead and opened the PR from it |
| `git checkout <file>` to undo an edit | it restored the file to `origin`'s version and silently deleted a test that only existed in the index (uncommitted): `git diff` showed two tests gone. Read `git status` + `git diff --stat` right after any checkout/restore, and restore untracked work from the reflog or a copy |
| Rebase exit code 0 with a commit missing | the commit was already upstream (squashed): it is dropped, not lost. Confirm the content is on main before redoing it |
| An untracked doc left in the tree | `docs/w-measure-*.md`, `docs/primer.md` in this checkout are the person's: never commit or delete them unasked |
