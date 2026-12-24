---
name: package-architecture
description: Explains the Intel ESQ multi-package architecture (sysagent core framework plus esq and custom extension packages) and where new code belongs. Use this first before any other change - adding a test, a profile, a CLI command, or a new extension package - to decide which package owns the code and which utilities to reuse.
version: "0.1"
metadata:
  visibility: public
---

# Package architecture

Full reference: [Framework Architecture](../../../docs/guides/developer/index.md#framework-architecture).

## The shape of the repo
```
src/
├── sysagent/            # Core framework (reusable infrastructure, no domain knowledge)
│   ├── cli.py           # `esq` command entry point (via project.scripts in pyproject.toml)
│   ├── configs/         # Framework-level configuration
│   ├── suites/          # Example suites only (not real qualification tests)
│   └── utils/
│       ├── cli/         # Argument parsing, command handlers
│       ├── core/        # Result, Metrics, Cache abstractions
│       ├── config/      # YAML profile loading
│       ├── testing/     # System requirement validation
│       ├── reporting/   # Allure + chart generation
│       ├── infrastructure/ # Docker, Node.js setup helpers
│       └── plugins/     # Pytest fixtures/hooks (parameterization, caching, validation)
│
├── esq/                 # Extension package: domain-specific qualification suites
│   ├── configs/profiles/{qualifications,horizontals,verticals}/
│   ├── suites/{ai,media,system,vertical}/
│   └── utils/           # ESQ-only helpers (not reusable by other extension packages)
│
└── <custom>/            # Any other extension package follows the same shape
    ├── configs/
    ├── suites/
    └── utils/
```
Both `src/esq` and `tests/esq` (the test extension package under `tests/`, see its own `README.md`) follow
this same three-folder shape (`configs/`, `suites/`, `utils/`).

## Decision rule: where does new code go?
1. **Is it generic infrastructure with no domain knowledge** (a new CLI flag, a new pytest fixture, a new
   report format, a new cache/result abstraction)? → `sysagent/utils/...` or `sysagent/cli.py`. It must stay
   usable by every extension package - never import `esq` (or any extension package) from `sysagent`.
2. **Is it a qualification/horizontal/vertical test or profile for a specific domain** (AI, media, system,
   a vertical like retail/manufacturing)? → the matching extension package (`esq/suites/...`,
   `esq/configs/profiles/...`), or a new extension package if it's a genuinely separate product area.
3. **Is it a helper only that one extension package's tests need** (e.g. an ESQ-specific asset downloader)?
   → that package's own `utils/` - do not put it in `sysagent/utils` and do not import it from another
   extension package. If two extension packages need the same helper, promote it to `sysagent/utils`
   instead of duplicating it.
4. Dependency direction is always **extension → core**, never the reverse:
   `esq` (and any custom package) may import from `sysagent`; `sysagent` must never import from `esq` or
   any other extension package.

## Adding a brand-new extension package
1. Create `src/<pkg>/{__init__.py, configs/profiles/, suites/, utils/}` mirroring `src/esq`.
2. Register it via `pyproject.toml` entry points, mirroring `esq`'s:
   ```toml
   [project.entry-points.sysagent]
   sysagent_suites = "<pkg>"
   sysagent_configs = "<pkg>"
   ```
3. Keep its own CLI name if it should be distributable standalone (see `[project.scripts]`, e.g. how
   `tests/esq` registers `test-esq`), or rely on the shared `esq`/`sysagent` entry point if it's meant to
   extend the same CLI.
4. See `esq-suite-change` for ESQ-specific conventions, or treat a new package the same way but under its
   own name.

## Gotchas
- Don't duplicate a `sysagent/utils` capability inside an extension package "to be safe" - check
  `sysagent/utils/` first.
- Don't add domain-specific test/profile logic to `sysagent` even temporarily "to ship faster" - it breaks
  the reusability guarantee for every other extension package and custom integrators.
- Test file discovery is name-based: a profile YAML key `test_<name>` is expected to resolve to
  `<name>.py` in the suite path - keep file and profile key names in sync (see `test-suite-create`).
