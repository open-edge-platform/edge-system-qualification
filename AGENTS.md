# Agent instructions for this repository

Intel® Edge System Qualification (Intel® ESQ) is a multi-package Python CLI: a `sysagent` core framework
plus `esq` (and optionally other) extension packages providing domain-specific qualification test suites.

## Repository layout
- `src/sysagent/` - core framework (CLI, plugins, config, reporting, shared utils). Reusable by every
  extension package; never imports from them.
- `src/esq/` - ESQ extension package (`configs/profiles/`, `suites/{ai,media,system,vertical}/`, `utils/`).
- `docs/guides/developer/` - developer guide (architecture, writing tests, profiles, fixtures, KPI
  validation, assets, telemetry, best practices).

## Ground rules
- Use `uv pip install -e .` for editable installs; never plain `pip install`.
- Run `esq list` before using a profile name, and use the exact dotted name it reports.
- Don't wrap `esq run`/`esq -d run` with external `timeout` or output-truncating pipes - the CLI has its
  own per-test timeout and `-v`/`-d` verbosity flags; full logs are always under `<cli>_data/logs/`.
- Verify every change (see `change-verify` below) before considering it done.
- Run the local scans (`scan-public`, `.agents/skills/scan-public/scripts/prepush_scans.sh`) for what you changed before every push or PR to save CI runner time.
- Keep framework-level code in `sysagent` reusable by every extension package.

## Agent skills
Task-specific procedures live in `.agents/skills/<name>/SKILL.md` (see `.agents/skills/README.md`).
Read `package-architecture` first for any change, then the skill that matches the task:

| Task | Skill file |
|------|------------|
| Decide which package owns new code | `.agents/skills/package-architecture/SKILL.md` |
| Add a suite, sub-suite, or test | `.agents/skills/test-suite-create/SKILL.md` |
| Add or change a profile | `.agents/skills/profile-create/SKILL.md` |
| Change the core framework (CLI, plugins, config, reporting) | `.agents/skills/sysagent-core-change/SKILL.md` |
| Change ESQ domain suites, utils, or profiles | `.agents/skills/esq-suite-change/SKILL.md` |
| Bump a Python dependency or container/runtime version | `.agents/skills/dependency-update/SKILL.md` |
| Verify a change works | `.agents/skills/change-verify/SKILL.md` |
| Run local scans before pushing | `.agents/skills/scan-public/SKILL.md` |
| Review a pull request or self-review a diff | `.agents/skills/review-guidelines/SKILL.md` (short form: `REVIEW.md`) |

Tools that auto-discover `.agents/skills/` (for example GitHub Copilot) load these on demand. Tools that
don't (for example Claude Code, which only auto-discovers `.claude/skills/`) should open the matching
`SKILL.md` with their file-read tool before starting the task; do not copy or symlink the skills.
