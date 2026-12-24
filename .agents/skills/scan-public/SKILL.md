---
name: scan-public
description: Run the public static analysis and docs checks locally before every push or pull request - Bandit, ShellCheck, Trivy (Dockerfiles and dependencies), zizmor for workflows, ruff and a strict MkDocs build - for exactly the files that changed, so CI scan runners are not spent on findings a local run can catch. Use before pushing, opening or updating any pull request.
version: "0.1"
metadata:
  visibility: public
---

# Local scans (public tools)

Goal: catch locally what CI would catch, **before pushing**. The CI scan runners are a shared resource, and a
failed scan job re-runs the whole set; don't rely on push-and-see for checks that take seconds to run on your
machine. Every tool below is freely available to any contributor.

## Run this before every push and before opening or updating a PR
```bash
.agents/skills/scan-public/scripts/prepush_scans.sh            # what changed vs origin/main, plus uncommitted files
.agents/skills/scan-public/scripts/prepush_scans.sh --all      # the whole tree (before a large or risky change)
BANDIT_CONFIG=<file> .agents/skills/scan-public/scripts/prepush_scans.sh   # use a stricter Bandit config
```
It detects what changed with the same file patterns CI uses to decide whether scans run (code, shell scripts,
Dockerfiles, dependency and lock files, workflows) and runs only the applicable scans. A docs-only change needs no
security scan; the script says so and reminds you to build the docs. It prints a ✓ / ✗ / – table and exits 1
if any scan fails. **Do not push or open the PR while a scan shows ✗.** Missing tools are shown as skipped: run it
on the dev system (`remote-dev` projects) or install the tool.

| CI scan | Local check (done by the script) | Runs when |
|---|---|---|
| Bandit | `bandit` on the changed Python files, tests excluded (`--all`: whole tree) | a `.py` file changed |
| ShellCheck | `shellcheck` on the changed shell scripts (CI checks every script except `tests/`, `package.sh`, `setup.sh`) | a `.sh` file changed |
| Trivy Dockerfile | `trivy config` on Dockerfiles | a Dockerfile changed |
| Trivy filesystem | `trivy fs` (dependency vulnerabilities) | dependency, lock file or Dockerfile changed |
| Workflow scan | `zizmor` on the changed workflow files, no new findings compared with the base | a workflow file changed |
| (not a CI gate) | `ruff format --check`, and `ruff check` must add no new findings compared with the base (existing ones are not counted) | a `.py` file changed |
| Docs build | the strict MkDocs build below (a reminder only) | `docs/` or `mkdocs.yml` changed |

Put the result in the PR's `Testing` list as one item (for example "Scans: Bandit, ShellCheck, Trivy passed").

## Individual commands
```bash
uv run ruff check . ; uv run ruff format --check .
bandit -r <changed files> -q -f txt
git ls-files '*.sh' | xargs -r -n1 shellcheck
trivy fs --scanners vuln .
trivy config --file-patterns 'dockerfile:.*dockerfile' --skip-dirs '**/node_modules' .
uv run --with mkdocs-material --with mike mkdocs build --strict   # must pass before claiming "docs updated"
```

## Steps
1. Run `prepush_scans.sh` after your last code change and again before the push.
2. Fix findings. Safe patterns for Bandit findings: copy strings character by character to break taint
   chains, validate input with an allow-list, never use `shell=True`, run commands through the shared helpers
   (`run_command`, `start_process` from `sysagent.utils.core`) instead of importing `subprocess` (a native
   import and `Popen` raise `B404`/`B603`), and create files with restrictive permissions (`0o750`/`0o770`).
3. If a finding is a false positive, note it in the PR description with reasoning - don't silently suppress
   without explanation.
4. Once these are clean, push and let CI confirm; also self-review the diff with `review-guidelines`.

## Gotchas
- Bandit's default config is not necessarily the one CI uses; a stricter config can report more, so keep the
  script's Bandit result and the CI result in mind together and fix in the shared way, not by suppressing.
- `ruff`/`mkdocs` need the `dev`/doc dependency groups installed (`uv sync --group dev`,
  `requirements-docs.txt`) - install once per workspace, not per run. Without `ruff`, `bandit` or `zizmor`
  installed, the script runs them through `uvx` when it is available.
- These checks don't replace CI - they catch the majority of findings early so CI is mostly a confirmation,
  not a surprise. Some CI-only scans have no local equivalent.