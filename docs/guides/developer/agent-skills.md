# Agent Skills

Intel® ESQ ships a set of structured [Agent Skills](https://agentskills.io/specification) in
`.agents/skills/` at the repository root (see that folder's own `README.md` for the live index - it isn't
part of this documentation site since the folder lives outside `docs/`). They turn generic prompts
("add a test for X", "bump OpenVINO", "verify this change") into the exact steps this repo expects,
including which package owns the code, how profiles and tests are discovered, and how to verify a change
without wasting CI runner time.

They are **repo-owned**: any AI coding agent working in a checkout of this repository can use them,
regardless of which tool or IDE is driving it - they are not tied to any one contributor's personal setup.

## Why agent skills instead of just this guide

This developer guide is the authoritative *reference*. The skills in `.agents/skills/` are a
*task-oriented index* into it: each one is short, links back to the relevant guide page(s) instead of
duplicating them, and tells an agent exactly which steps to follow and in what order for a specific kind of
change. Running local checks through `scan-public`/`change-verify` before opening a pull request also
avoids spending CI runner minutes on problems that a few seconds of local linting/testing would have caught.

## Available skills

| Skill | Purpose |
|-------|---------|
| `package-architecture` | Where new code belongs across the core (`sysagent`) and extension (`esq`, custom) packages - read this first. |
| `test-suite-create` | Add a new suite/sub-suite/test following the 7-step pattern and file-discovery rules. |
| `profile-create` | Create or modify a qualification/horizontal/vertical profile. |
| `sysagent-core-change` | Change the core framework (CLI, plugins, config, reporting) without breaking extension packages. |
| `esq-suite-change` | Change ESQ-package-specific domain suites, utils, and profiles. |
| `dependency-update` | Bump a Python dependency or containerized runtime version and re-verify what depends on it. |
| `change-verify` | Verify a change: environment check, `esq list`, targeted run with/without cache, read results. |
| `scan-public` | Local static-analysis/docs scans (Bandit, ShellCheck, Trivy, zizmor, ruff) for the changed files, run before every push to save CI runner time. |
| `review-guidelines` | Review a PR: local-only networking, least-privilege containers, non-root Dockerfiles, secure coding, reuse and modularity. The root `REVIEW.md` is the short form that review tools read automatically. |

## Using the skills

- **GitHub Copilot** (CLI, VS Code, coding agent): discovers `.agents/skills/` automatically and reads the
  root `AGENTS.md`.
- **Claude Code**: reads `CLAUDE.md` (which imports `AGENTS.md`) but only auto-discovers skills under
  `.claude/skills/`, so `AGENTS.md` lists every skill with its path and Claude opens the matching
  `SKILL.md` on demand.
- **Any other Agent-Skills-compatible tool**: load `.agents/skills/` directly, or follow the `AGENTS.md`
  table.

## Example prompts
- "Add a new horizontal AI profile test for &lt;benchmark&gt;."
- "Bump the OpenVINO version used by the vision suite and re-verify."
- "Run the local scans before I push this branch."
