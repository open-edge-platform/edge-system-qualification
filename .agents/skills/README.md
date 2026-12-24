# ESQ agent skills

Agent skills for working in this repo, following the [Agent Skills specification](https://agentskills.io/specification)
(`<skill-name>/SKILL.md` with YAML frontmatter). Any AI coding agent that reads `.agents/skills/` (or is
pointed here via `AGENTS.md`) can use these - they're shared with every contributor, not tied to any one
person's tooling.

## Skills

| Skill | When to use |
|-------|-------------|
| [`package-architecture`](package-architecture/SKILL.md) | Read first for any change - where new code belongs across the core (`sysagent`) and extension (`esq`, custom) packages. |
| [`test-suite-create`](test-suite-create/SKILL.md) | Add a new suite/sub-suite/test. |
| [`profile-create`](profile-create/SKILL.md) | Add or modify a qualification/horizontal/vertical profile. |
| [`sysagent-core-change`](sysagent-core-change/SKILL.md) | Change the core framework (CLI, plugins, config, reporting). |
| [`esq-suite-change`](esq-suite-change/SKILL.md) | Change ESQ-package-specific domain suites/utils/profiles. |
| [`dependency-update`](dependency-update/SKILL.md) | Bump a Python dependency or containerized runtime version. |
| [`change-verify`](change-verify/SKILL.md) | Verify a change: setup check, `esq list`, targeted run, read results. |
| [`scan-public`](scan-public/SKILL.md) | Local scans anyone can run before pushing, for the changed files (Bandit, ShellCheck, Trivy, zizmor, ruff, docs build). |
| [`review-guidelines`](review-guidelines/SKILL.md) | Review a PR: local-only networking, least-privilege containers, non-root Dockerfiles, secure coding, reuse and modularity. Short form in the root `REVIEW.md`. |

## Using these with an agent
- **GitHub Copilot** (CLI, VS Code, coding agent): discovers `.agents/skills/` automatically and reads the
  root `AGENTS.md`.
- **Claude Code**: reads `CLAUDE.md` (which imports `AGENTS.md`) but only auto-discovers skills under
  `.claude/skills/`, not `.agents/skills/`. `AGENTS.md` therefore lists every skill with its path, and
  Claude opens the matching `SKILL.md` on demand. No symlinks or copies are needed.
- **Other Agent-Skills-compatible tools**: point them at `.agents/skills` directly, or follow the
  `AGENTS.md` table.

## Example prompts
- "Add a new horizontal AI profile test for <benchmark> in the retail vertical."
- "The OpenVINO version needs bumping to <version> for the vision suite - update and re-verify."
- "Add a CLI flag to `esq run` for selecting a non-default cache directory."
- "Run the local scans before I push this branch."
