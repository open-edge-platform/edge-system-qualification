---
name: dependency-update
description: Bump Python dependencies (pyproject.toml / uv.lock) or containerized runtime/tool versions (OpenVINO, DL Streamer, Docker images, etc.) used by sysagent, esq, or another extension package, and re-verify everything that depends on them. Use for version bumps, not for adding new test/profile logic.
version: "0.1"
metadata:
  visibility: public
---

# Updating a dependency or runtime version

## Scope
- **Python dependencies**: root `pyproject.toml` (shared) and each extension package's own
  `pyproject.toml`/`uv.lock` (e.g. `src/esq/pyproject.toml`, `tests/esq/pyproject.toml` if present).
- **Containerized/runtime versions**: Docker images, OpenVINO/DL Streamer/model-runtime versions referenced
  from suite code or profile YAML (not just Python packages).
- **GitHub Actions versions**: handled separately by Dependabot (`.github/dependabot.yml`) - don't hand-roll
  action version bumps; let Dependabot PRs flow through normal review instead.

## Steps
1. Identify every suite/profile that exercises the dependency being bumped (search for the package/image
   name across `src/*/suites/` and `src/*/configs/profiles/`) - a version bump is a change to all of them,
   not just the one you noticed.
2. Update the version pin(s); regenerate the lock file with `uv lock` (never hand-edit `uv.lock`).
3. Re-install in editable mode (`uv pip install -e .`) on the dev system to pick up the change.
4. Run `change-verify` for every affected profile, with and without cache (`-nc`) - a dependency bump is one
   of the few changes that can silently change numeric KPI results, not just break imports.
5. If a containerized tool's major version changed its CLI/output format, check the test's parsing logic
   still matches (don't assume the bump is purely cosmetic).
6. Document the bump in the PR body (old → new version, why) so reviewers can judge KPI-impact risk.

## Gotchas
- `esq`'s dependency list is large (OpenVINO, torch, transformers, ultralytics, etc.) - double-check you're
  bumping the package actually used by the suite in question, not a same-named but unrelated dependency.
- A bump that changes KPI-relevant output (e.g. a new OpenVINO version changing benchmark numbers) needs the
  KPI thresholds re-reviewed (`profile-create` → KPI Validation), not just a passing test run.
