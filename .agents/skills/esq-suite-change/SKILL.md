---
name: esq-suite-change
description: Change ESQ-package-specific code - domain suites (ai/media/system/vertical), ESQ-only utils, and ESQ profile families - without touching the shared sysagent core. Use for ESQ domain logic; use sysagent-core-change for framework-level changes and test-suite-create/profile-create for the generic add-a-test/add-a-profile steps.
version: "0.1"
metadata:
  visibility: public
---

# Changing the esq package (domain-specific)

This complements `test-suite-create`/`profile-create` with ESQ-package specifics. Read
`package-architecture` first.

## ESQ domain layout
```
src/esq/
├── configs/profiles/{qualifications,horizontals,verticals}/
├── suites/
│   ├── ai/          # vision, audio, gen(-llm) - DL Streamer, VLM, text-gen, OpenVINO benchmark, etc.
│   ├── media/        # media processing pipelines
│   ├── system/        # system-level checks (CPU, GPU, display, memory, network, peripheral, stress)
│   └── vertical/      # vertical-specific (retail order accuracy, manufacturing, loss-prevention, ...)
└── utils/             # ESQ-only helpers (asset downloaders, domain-specific validators, etc.)
```

## Steps
1. Confirm the right domain folder (`ai`/`media`/`system`/`vertical`) and sub-suite; don't create a new
   top-level domain without confirming it's genuinely a new category (treat that as a structural change,
   same bar as adding a new extension package).
2. Add/modify suites and tests per `test-suite-create`; add/modify profiles per `profile-create`, keeping
   ESQ's existing naming families (`profile.<type>.ai.*`, `profile.<type>.media.*`, etc.) consistent.
3. Keep ESQ-only logic in `src/esq/utils/` - if a helper is generic enough that another extension package
   (or `sysagent` itself) could use it unmodified, propose promoting it to `sysagent/utils` instead
   (`sysagent-core-change`), rather than leaving a copy here that others might duplicate later.
4. For a new vertical/industry addition (e.g. a new VBU request), check whether it's additive to
   `suites/vertical/` or large enough to warrant its own extension package - raise this as a question if
   unclear rather than guessing; it affects the issue/PR scope.
5. Update `docs/suites/` and `docs/profiles/` pages + `mkdocs.yml` nav for any new/changed suite or profile.
6. Verify with `change-verify`, then `scan-public` before handing off for review.

## Gotchas
- `esq`'s dependencies (`pyproject.toml`) pull in large ML/media stacks (OpenVINO, torch, ultralytics,
  transformers, etc.) - a new test that needs a new dependency should check whether an existing dependency
  already covers it before adding another (see `dependency-update`).
- Container/runtime version bumps (OpenVINO, DL Streamer, etc.) used by ESQ suites go through
  `dependency-update`, not ad hoc edits inside a suite file.
