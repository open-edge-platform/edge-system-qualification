---
name: sysagent-core-change
description: Change the sysagent core framework - CLI commands/parsers/handlers, the plugin system, config loading, reporting, or shared utils - without breaking esq or any other extension package. Use for framework-level changes, not domain-specific test/profile work (see esq-suite-change or test-suite-create for those).
version: "0.1"
metadata:
  visibility: public
---

# Changing sysagent (core framework)

Read `package-architecture` first - if the change is really domain-specific, it belongs in an extension
package instead (`esq-suite-change`), not here.

## Where things live
| Area | Path |
|------|------|
| CLI entry point | `src/sysagent/cli.py` |
| Argument parsing | `src/sysagent/utils/cli/parsers.py` |
| Command routing | `src/sysagent/utils/cli/handlers.py` |
| Individual commands (run/info/list/clean/deps/...) | `src/sysagent/utils/cli/commands/*.py` |
| Config loading | `src/sysagent/utils/config/config_loader.py`, `config.py` |
| Core abstractions | `src/sysagent/utils/core/` (`Result`, `Metrics`, `Cache`) |
| Pytest plugins | `src/sysagent/utils/plugins/` (fixtures, hooks, parameterization, caching, validation) |
| Reporting | `src/sysagent/utils/reporting/` (Allure, charts) |
| Infra helpers | `src/sysagent/utils/infrastructure/` (Docker, Node.js setup) |

## Steps
1. Identify every extension package that could be affected (at minimum `esq`; also `tests/esq` and any
   other extension package present) - a core change must keep working for all of them, not just the one
   you're testing against.
2. Make the change; keep the public surface (fixture names, CLI flags, `Result`/`Metrics` APIs) backward
   compatible unless this is an explicitly agreed breaking change (then it needs a `refactor!`/`feat!` PR
   title per Angular conventions, for example `refactor!: drop python 3.10 support`).
3. Regression-check against the example suites (`src/sysagent/suites/examples/`) - they exist specifically
   to exercise the framework without needing real hardware/domain assets.
4. Run `change-verify` for at least one profile from each affected extension package (e.g. one `esq`
   profile) to confirm nothing downstream broke.
5. Update any affected developer docs under `docs/guides/developer/` if the change alters a documented
   API, fixture, or CLI behavior.

## Gotchas
- Never import an extension package (`esq`, a custom package, or `tests/esq`) from `sysagent` - that
  inverts the dependency direction and breaks reusability (`package-architecture`).
- Config/plugin changes are easy to validate against `esq` alone and still break a less-used extension
  package - check `pyproject.toml` entry points for every registered extension before assuming scope.
- CLI changes: re-run `esq --version` and `esq list` as a smoke test even for "unrelated" changes - the CLI
  entry point is a single shared surface.
