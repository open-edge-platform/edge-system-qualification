---
name: change-verify
description: Verify a change actually works - environment setup check, esq list, a targeted profile/test run with and without cache, and reading the JSON summary + Allure report. Use before handing off any code change for review, and whenever asked to check, verify, or test that something works.
version: "0.1"
metadata:
  visibility: public
---

# Verifying a change

Full reference: the developer guide in `docs/guides/developer/` (writing tests, profiles, results). This
skill is the quick-path checklist for verifying a change.

## 1. Confirm environment setup (never assume)
```bash
test -d ".venv" && echo "[OK] venv exists" || echo "[MISSING] run: uv venv"
test -n "$VIRTUAL_ENV" && echo "[OK] venv active" || echo "[INFO] run: source .venv/bin/activate"
command -v esq >/dev/null && esq --version || echo "[MISSING] run: uv pip install -e ."
```
Use `uv pip install -e .` only - never plain `pip install`. Re-run it whenever `pyproject.toml` changed.

## 2. List profiles first
```bash
esq list
```
Always confirm the exact profile name here before using it - `profile.horizontal.ai.vision`, not a
shortened form like `ai_vision`.

## 3. Run a targeted test
```bash
esq -d run --smoke <suite>/<sub_suite>[/<test>]                  # smoke tests of what you changed
esq -d run --profile <profile-name> --filter test_id=<id>
esq -d run -nc --profile <profile-name> --filter test_id=<id>   # repeat without cache
```
- Start with `--smoke` for the sub-suite you changed (or of each test that imports a shared util you
  changed): it is the quick minimum set that shows the change still works on every device. A changed
  profile YAML should be run whole, so run that profile too.
- Run the command directly - no `timeout` wrapper, no `| head`/`| tail` truncation (ESQ has its own
  per-test timeout and the CLI's `-v`/`-d` flags control verbosity; truncating breaks error analysis).
- For a broader check, drop `--filter` to run the whole profile, or add `--all` to include qualifications,
  horizontals, and verticals together.

### Match the run to what you are verifying
A full qualification profile can take hours (for example the Vision AI tests), so run only what answers the
question:

| Purpose | Run | Then check |
|---------|-----|------------|
| Which tier/profile content a system gets (tier detection, tier requirements, CPU/GPU/NPU detection) | One short test of the profile, for example `esq -d run -p profile.qualification.ai-edge-system --filter test_id=AES-GEN-001` (Gen AI) | Log line `Highest passed tier for profile ...` and the `Including/Excluding <test> param ... tiers [...]` lines; in the HTML report the highlighted tier under Summary > Qualifications |
| A changed test or suite | `--smoke <suite>/<sub_suite>[/<test>]`, then `--filter test_id=<id>` | `test_summary.json` (section 4) |
| A changed profile YAML or a release check | The whole profile | Whole summary and report |

- The tier is decided before any test runs, so a failed or slow benchmark does not change the answer; read
  the tier from the log and report, not from the test result. Note a failing KPI separately instead of
  mixing it into the tier finding.
- The pre-run readiness check needs network access. Behind a proxy, export `http_proxy`/`https_proxy` for the
  command if it aborts with "network connectivity".
- For a tier check without running any test, evaluate the tiers directly with
  `sysagent.utils.testing.tier_validator._validate_tiers(...)` and a `SystemValidator` (see the example in
  the tier issues' reproduction steps), but confirm once with a real filtered run.
- When the run produced an HTML report, attach it to the issue or PR as well, not only the pasted numbers:
  zip the report keeping its generated file name (GitHub does not accept `.html` uploads), plus a screenshot of
  the relevant section (images can be attached with `gh issue|pr edit --attach`, `gh` 2.105+).
- To show the result visually, screenshot **Summary > Qualifications** of the generated HTML report, which has
  the tier legend with the matched tier highlighted and the per-profile test rows. Use a headless browser
  (for example Playwright with Chrome or Edge) with a fixed viewport, serve the report over a local
  `http://localhost` server (the Allure report does not render from `file://` in every browser), hide the System
  Information card, and clip to the Qualifications section so the image has no scrollbars or cut-off columns.

## 4. Verify results from the JSON summary, not the log
Every run writes `<cli_data_folder>/results/core/test_summary.json` (default `esq_data/`, or `<cli-name>_data/`
for a custom CLI like `test-esq`). It holds, per test: `status`, `status_message`, `duration_seconds`, `metrics`
(`value`, `unit`, `is_key_metric`), `configs` and `metadata`, plus run totals (`summary.status_counts`,
`pass_rate`, platform, version). **Read this first**; it is short and structured. Open the log only when a test
failed and `status_message` does not explain why (then `<cli_data_folder>/logs/<cli-name>_run.log`), and the
Allure report (`<cli_data_folder>/reports/allure/...html`) only for charts or attachments.
```bash
python3 .agents/skills/change-verify/scripts/summarize_results.py                  # table of the latest run
python3 .agents/skills/change-verify/scripts/summarize_results.py --failed         # only not-passed tests + message
python3 .agents/skills/change-verify/scripts/summarize_results.py --test CPU-SKU-004 --metrics   # one test, all metrics
python3 .agents/skills/change-verify/scripts/summarize_results.py --markdown       # paste into a PR comment
```
- The file keeps history of earlier runs; the script shows only the latest run (`current_run_test_uuids`).
  For ad hoc queries use `jq`, for example
  `jq '.tests[] | select(.status!="passed") | {test_name,status,status_message}' esq_data/results/core/test_summary.json`.
- Check the outcome per test, not the exit code: `status` is `passed`, and for a new test the key metric
  (`is_key_metric`) exists with a sensible value and unit (exactly one key metric per result).

### Compare with a previous report (telemetry, charts)
The Allure HTML report is one file with the data embedded, so a run can be compared with an earlier one without
opening a browser. `report_telemetry.py` decodes it and reads the per-second telemetry samples (the
`[Telemetry] platform_telemetry (sample #N)` lines in each test's log):
```bash
python3 .agents/skills/change-verify/scripts/report_telemetry.py list report.html                       # tests + status
python3 .agents/skills/change-verify/scripts/report_telemetry.py telemetry report.html --test VSN-OBM-017 --prefix dgpu
python3 .agents/skills/change-verify/scripts/report_telemetry.py compare before.html after.html \
    --test VSN-OBM-017 --prefix dgpu --markdown --chart compare.png    # table (+ before/after PNG; needs matplotlib)
```
- Compare like with like: the same test ID, profile and system (runner), and a "before" from the base branch
  or the closest earlier version that still has the feature. Say which runs you used and why.
- Report sources: the `esq_report_*` artifact of a `Test Benchmark` run, the consolidated `uat_reports_*`
  artifact of a `Test UAT` run (`gh run download <run_id> -n <artifact>`; failed or cancelled jobs produce no
  report), or a report the author linked. Use the values that prove the point (non-zero counts, mean, max),
  not the whole table, and note runtime noise.
- For telemetry or report changes, show the report's own charts as a screenshot with the changed panel
  highlighted, before and after, instead of only numbers (`report_snapshot.py`, below). Do not reuse someone
  else's screenshot as the comparison, and fall back to `--chart` (re-plotted PNG) only when the report keeps no chart.
```bash
python3 .agents/skills/change-verify/scripts/report_telemetry.py find a.html b.html --test VSN-OBM-017   # which reports have the test
pip install playwright pillow    # once; uses the installed Edge/Chrome
python3 .agents/skills/change-verify/scripts/report_snapshot.py compare before.html after.html --test VSN-OBM-017 \
    --panel dGPU --before-highlight Utilization:bad --after-highlight Utilization:good \
    --labels "Before (<run>)" "After (<run>)" --out compare.png
```
  `--panel` is the device group (`dGPU`, `iGPU`, `CPU`, `NPU`, `System`) and `--highlight` the chart title to
  outline (`Utilization`, `Frequency`, `Temperature`, `Power`; repeatable). Colours carry a fixed meaning
  (`Title:good|bad|warn|info`): green good or fixed, red error or defect, orange uncertain, blue reference; a
  bare title is blue. `--before-highlight` and `--after-highlight` colour each side separately (defect red on
  the before side, fixed green on the after side). `shot` captures one report.

### Report the result (conversation and PR)
Whenever you tested something, give the user a **short, grouped summary** with a metrics table, and put the
same in the PR body or a PR comment when you create or update a PR. Group the content under bold labels instead
of one long list, and never write it as a run-on sentence. Use this shape (drop groups that do not apply):
````markdown
## Testing

**Setup**

- System: <platform / CPU, host>
- Commit: `<sha>`
- Command: `<exact command>`
- Note: <anything that changes how to read the results, for example a skipped pre-run check and why>

**Test results**

1. <Test or scenario 1>: <outcome, counts, time>

   | Test | Status | Key metric |
   |---|---|---|
   | ... | passed | hash_throughput: 1494 MB/s |

2. <Test or scenario 2>: <outcome>
   - <detail without its own identity>
   - <detail>

**Checks**

1. <Scans, lint, smoke run>: <result>

**Not run**

- <what and why, for example no GPU on this system>
````
When to use which marker:
1. **Numbers** for things a reviewer may point to ("on item 2 ..."): test cases or scenarios, steps, checks,
   findings. Keep the numbering inside its group (`Test results`, `Checks`) so the numbers stay short.
2. **Bullets** for facts that need no identity: setup and configuration (system, commit, command, notes),
   what was not run, and the details under a numbered item. A group that is a plain list of facts is all bullets.
3. **Both together** when a numbered item has details: bullets nested under the number (3-space indent), or numbers
   under a bullet when the order of steps matters.
4. Put setup and configuration in `Setup`, not among the results, so a reader sees the conditions first and the
   outcomes after.
Rules:
1. One fact per item; commands and IDs in backticks. Nest a table inside its item with a blank line before it
   and the **item's content indent** on every table line (3 spaces under `1. `, 2 under `- `, and 5 under a
   bullet that is itself under a number). A table at column 0 ends the list and restarts the numbering.
2. The table comes from `summarize_results.py --markdown`: key metrics only, failed or broken tests first;
   summarize the rest (for example "All 27 smoke tests passed") and point to the JSON for details.
3. For fixes and performance work, the table is the `--compare` one (before, after, change) in its own numbered
   item ("Compared with `<base sha>`: ...").
4. Scans (see `scan-public`) go under `Checks` as one item: which ran and the result.
5. No logs. In a PR the heading is `## Testing`; **update that section in place** on later pushes, never
   add a second one.
### Report evidence in the PR
Show reviewers numbers, not a log dump. Copy the JSON from before the change (stash a copy of
`test_summary.json`, or take it from the base-branch run) and again after:
```bash
cp esq_data/results/core/test_summary.json /tmp/before.json      # run on the base, then re-run with the change
python3 .agents/skills/change-verify/scripts/summarize_results.py --compare /tmp/before.json esq_data/results/core/test_summary.json --markdown
```
Put the table (metric, before, after, change) under `Test results` as shown above, with the platform and the command you ran under `Setup`. For a new
test, paste the `--markdown` table of its tests. Add log lines only for a failure you could not explain from
`status_message`. Include the system (the `platform` and CPU/GPU in the summary header).

## 5. Regression check and scans before the push
- Run the local scans for what you changed **before every push** (`scan-public`: `prepush_scans.sh`), so CI scan
  runners are not used to find what a local run finds in seconds. Docs-only changes need none.
- Re-run any profile/tests that exercise code paths your change touched beyond the one you're adding
  (especially for `sysagent-core-change` - check every affected extension package, not just `esq`).
- `esq clean --all` and re-run once cache-free to rule out stale-cache false positives/negatives.
- For a test that starts containers, servers or processes, run the **interrupt check** below.

### Interrupt check (Ctrl+C)
Needed when you **create a new test suite**, or change how a test starts, runs or stops something (see
`test-suite-create`, "Interrupt and cleanup"). **Skip it** for changes that leave that logic alone, such as
editing parameters, devices, durations or KPIs of an existing suite (run the normal checks above instead). The test needs
a workload of at least about 30 seconds so there is time to interrupt it; use a long-enough profile entry
(or a temporary larger duration), not the smoke entry. On a terminal press Ctrl+C mid-workload. On a remote or
non-interactive system emulate it by sending SIGINT to the whole process group, as a terminal does (a plain
`timeout` wrapper is not needed for normal runs, but `setsid` and `kill -INT` are for this check). **Wait for the
workload to start instead of using a fixed sleep** (start-up time varies, and an interrupt before the test starts
proves nothing):
```bash
setsid esq -d run -nc --profile <profile> --filter test_id=<ID> < /dev/null > /tmp/run.log 2>&1 &
PID=$!
for i in $(seq 1 120); do pgrep -f <marker-in-the-workload-command> >/dev/null && break; sleep 1; done
sleep 15                                           # let it run for a while
kill -INT -- -$PID; wait $PID; echo "exit=$?"      # Ctrl+C
pgrep -af <marker>; docker ps -a; docker compose ls    # expect: nothing left
python3 .agents/skills/change-verify/scripts/summarize_results.py --metrics     # expect: broken/failed + valid metrics
```
Check all of these, not only "nothing is left":
1. **Cleanup:** the CLI stops within a few seconds, and every process, container, port and temp folder the test
   started is gone, **including ones that ignore SIGINT or run in their own session** (so the cleanup must
   stop them explicitly). Put a
   distinctive marker in the workload's command line so `pgrep -f` can find leftovers.
2. **Status:** the test is recorded as **broken** (data-collection profile) or **failed** (qualification
   profile) with the interrupt message, in `test_summary.json` (`status`, `status_message`), in the Allure
   result (`esq_data/results/allure/*-result.json`) and in the generated HTML report
   (`esq_data/reports/allure/*.html`).
3. **Metrics:** the interrupted test still carries **valid metrics** for what ran before the interrupt (the key
   metric with its unit, plus how far it got, for example `duration` and `completed`), not an empty `metrics`
   object. The test records progress while it runs and builds a partial result in its `except KeyboardInterrupt`
   branch; an empty placeholder is only for an interrupt before anything was measured.
4. **Next run:** `test_summary.json` keeps earlier runs, and the CLI exits with 1 while a **broken** test from an
   earlier run is still in it, so run `esq clean --all` (or use a fresh data folder) before judging the next
   run's exit code, or check the current run's `status` in the JSON instead.

If the run aborts before the workload starts, read the log first. A flaky network can fail the pre-run
readiness check (`Readiness checks failed - aborting`); for a test that needs no network, retry with
`CORE_SKIP_PRERUN_CHECKS=1`, and say so in the report.
## Gotchas
- Don't wrap commands with `&&` shortcuts that assume setup is already done - check each precondition
  separately (see step 1); this mirrors the repo's own Copilot instructions.
- A KPI-validated (qualification) test passing/failing can depend on the exact hardware - note the system's
  hardware (see the dev system's inventory) when reporting a result, especially for `dependency-update`.
