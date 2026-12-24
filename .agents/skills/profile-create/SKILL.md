---
name: profile-create
description: Create or modify a test profile (qualification, horizontal, or vertical) in sysagent, esq, or any custom extension package, including profile inheritance, labels, and KPI config. Use when asked to add a new profile, change which tests a profile runs, or group tests for report sections.
version: "0.1"
metadata:
  visibility: public
---

# Creating or changing a profile

Full references: [Profile & Test Config](../../../docs/guides/developer/configuration.md),
[Profiles File Reference](../../../docs/guides/developer/profiles-file.md),
[KPI Validation](../../../docs/guides/developer/kpi-validation.md),
[Best Practices & Advanced Topics](../../../docs/guides/developer/advanced.md) (profile inheritance,
multi-device testing).

## Profile types and location
`src/<pkg>/configs/profiles/{type}/`:
- `qualifications/` - tests with KPI-based pass/fail criteria; included by default in `esq -v run`.
- `horizontals/` - data-collection tests, no KPI validation; need `--all` or an explicit `--profile`.
- `verticals/` - industry/vertical-specific tests, no KPI validation; same as horizontals for selection.

## Naming
- Full dotted notation: `profile.<type>.<domain>.<sub>` (e.g. `profile.horizontal.ai.vision`,
  `profile.qualification.media.pipelines`). Never shorten (`ai_vision` will not resolve).
- For ESQ specifically, keep the existing domain families (`ai`, `media`, `system`, `vertical`) consistent
  with `esq-suite-change` naming; a new domain family needs sign-off (treat as a structural change).

## Steps
1. Confirm whether this is a new profile or an edit to an existing one: `esq list` to see current profiles
   before writing YAML (names must be exact and unique).
2. Build the YAML: `suites` → `sub_suites` → `tests` → `params`, matching the file-discovery shape in
   `test-suite-create`. Use profile inheritance/labels (see Advanced Topics) instead of copy-pasting a
   near-duplicate profile when two profiles share most of their test list.
3. If the profile is a qualification, define/confirm KPI thresholds in the suite's `config.yml`
   (see KPI Validation) - a qualification profile without KPI config is almost certainly a mistake; use
   `horizontals`/`verticals` instead if no KPI applies.
4. Apply standardized profile labels (for report section grouping/selection) consistently with existing
   profiles of the same type - don't invent a new label scheme ad hoc.
5. Document the new profile under `docs/profiles/` (qualification.md / horizontal.md / vertical.md) and add
   any new suite pages under `docs/suites/` with a `mkdocs.yml` nav entry.
6. Verify with `change-verify`: `esq list` (loads correctly), then a targeted run with `--filter test_id=...`.

## Gotchas
- Profile keys are case-sensitive and must match test file names exactly (`test-suite-create`).
- `timeout` values are per-test in the profile YAML - don't rely on external `timeout` wrappers when running.
- Always re-run `esq list` after editing profile YAML before assuming it loaded correctly - a YAML syntax
  error fails silently from the test's perspective (it just won't show up).
