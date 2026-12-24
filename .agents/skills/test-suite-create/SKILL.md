---
name: test-suite-create
description: Add a new suite, sub-suite, or test (and its profile entry) to sysagent, esq, or any custom extension package following the 7-step test pattern. Use when asked to add a test, integrate a benchmark/application, or extend an existing suite with a new case.
version: "0.1"
metadata:
  visibility: public
---

# Creating a new test

Read `package-architecture` first to confirm which package the test belongs in. Full references:
[Writing Tests](../../../docs/guides/developer/writing-tests.md),
[Integration Types](../../../docs/guides/developer/integration-types.md),
[Fixtures Reference](../../../docs/guides/developer/fixtures.md),
[System Requirements](../../../docs/guides/developer/requirements.md),
[Asset Management](../../../docs/guides/developer/assets.md),
[Results & Metrics](../../../docs/guides/developer/results-metrics.md),
[Modular Telemetry](../../../docs/guides/developer/telemetry.md).

## File discovery (how profiles find your test)
A profile YAML test key maps directly to a file name in the suite path:
```yaml
suites:
  - name: "ai"                 # -> src/<pkg>/suites/ai/
    sub_suites:
      - name: "vision"         # -> src/<pkg>/suites/ai/vision/
        tests:
          test_dlstreamer:     # -> discovers ai/vision/test_dlstreamer.py
            params:
              - test_id: "T0001"
                devices: ["cpu", "gpu"]
                timeout: 300
```
Multiple functions in one file: give each `params` entry a `test:` field naming the function to route to
(see `profile-create` for the full profile schema).

## Steps
1. Confirm the package and suite path (`package-architecture`); create `suites/<suite>/<sub_suite>/` dirs if
   new, each with `__init__.py`.
2. Write the test file `<suite_path>/test_<name>.py` following the standard 7-step pattern: extract params
   from `configs`, validate system requirements, prepare assets/dependencies, execute test logic, collect
   metrics (`Metrics`/`Result` from `sysagent.utils.core`), validate against KPIs if applicable, cache
   results. Use the `configs` fixture - it receives the fully-merged profile params for this test.
3. Add/extend a profile entry under the right type: `qualifications/` (KPI pass/fail), `horizontals/` (data
   collection, no KPI), or `verticals/` (industry-specific, no KPI) - see `profile-create`.
4. If the test needs a KPI, define its thresholds in the suite/profile's `config.yml` (see
   [KPI Validation](../../../docs/guides/developer/kpi-validation.md)).
5. Add or update the sub-suite's `smoke.yml`: the fastest variant of each test on every device it supports
   (see [Smoke Tests](../../../docs/guides/developer/writing-tests.md#smoke-tests)). Without it, CI runs a whole
   profile whenever the suite changes. Check it with `esq -v run --smoke <suite>/<sub_suite>`.
6. Add or update the matching docs page under `docs/suites/` and the `mkdocs.yml` nav entry - the acceptance
   bar for a new test suite includes discoverable documentation, not just passing code.
7. Run the local scans (`scan-public` script: Bandit, ShellCheck, Trivy for what you changed) before the push and
   verify with `change-verify` before handing off for
   review: check each result in `test_summary.json` (status, key metric, unit) with `summarize_results.py`
   instead of reading the log, and paste the table in the PR. Run the interrupt check only when it applies (see
   below).

## Run commands with the shared helpers, not `subprocess`
Do not `import subprocess` in a test or suite helper. Use the shared helpers from `sysagent.utils.core`
(`src/sysagent/utils/core/process.py`), which run argument lists securely, apply timeouts and are covered by
the scans. A native `subprocess` import or `Popen` call is flagged by Bandit (`B404`, `B603`) and fails the
scan.
1. **One-shot command**: `result = run_command(["tool", "--flag"], timeout=60)`, then `result.success`,
   `result.returncode`, `result.stdout`, `result.stderr` (`run_command_with_output` returns the tuple;
   `check_command_available("tool")` checks the PATH; `run_command_with_retry` is in
   `sysagent.utils.infrastructure.retry`).
2. **Long-running or background process**: `handle = start_process([...], stdout=<open file>)` returns a
   `ProcessHandle` (own session and process group). Use `handle.wait(timeout=s)` (returns `-1` while it is
   still running), `handle.communicate()`, and `handle.terminate()` in your `cleanup()`, which stops the whole
   process group and falls back to `SIGKILL`. Read progress from the file you passed as `stdout` (for example
   in pytest's `tmp_path`).
3. Pass an **argument list**, never a shell string, and never `shell=True`; validate anything that comes from
   the profile before it reaches a command line.
4. Containers go through the shared Docker helpers (`sysagent.utils.infrastructure`) rather than ad hoc
   `docker` commands. Search the package for an existing helper before writing a new one (`package-architecture`).
Existing examples: `test_stress_ng.py` (`run_command`) and `cyclictest/runner.py` (`start_process`).

## Choose the integration type first
Full guide: [Integration Types](../../../docs/guides/developer/integration-types.md). Decide before writing code:
1. **Type 1, generic suite**: the workload can be expressed as ingredients plus config. If a suitable generic
   suite exists, add a **profile only**; otherwise create a generic suite when it is reusable. Read the model,
   media, pipeline or prompt from `configs` (never hard-code them), declare assets with a pinned URL and
   `sha256`, extend the suite with optional parameters so existing profiles keep working, reuse shared helpers,
   and prefer a `uv` venv over a container for Python-only tools. Group workloads by kind, not by application.
2. **Type 2, reproduce the original flow**: the workload cannot be reduced to ingredients, or results must match
   the upstream benchmark. One suite per workload: pin a stable release tag (not `main`) as a profile parameter
   such as `commit_id`, reuse the upstream scripts instead of re-implementing them, clone once, attach upstream
   logs to Allure and convert results to `Metrics`, and check host ports for collisions with fixed-port compose
   files.
State the type on the suite's docs page.

## Interrupt and cleanup (new suites, and changes to what a test starts or stops)
Required when you **create a new test suite**, or change how a test starts, runs or stops something (containers,
servers, processes, threads, temp files). **Not needed** for changes that leave that logic alone, such as editing
profile parameters, devices, KPIs, durations or docs for an existing suite; run the normal verification only.
Full pattern: the
[Test Execution Pattern](../../../docs/guides/developer/writing-tests.md#test-execution-pattern). Anything the
test starts (containers, compose stacks, servers, background processes, threads, temp files, mounted or
cloned resources) must be stopped and removed when the test fails **or the user presses Ctrl+C**:
1. Wrap step 4 in `try` / `except KeyboardInterrupt` / `except Exception` / `finally`. `KeyboardInterrupt`
   sets `test_interrupted`, `Exception` sets `test_failed`, and `finally: cleanup()` always runs.
2. `cleanup()` must be safe to call at any point (even if nothing started yet) and stop running services
   explicitly. Docker `run(remove=True)` does **not** remove the container on an interrupt, so stop and remove
   containers, compose projects and processes by name in `cleanup()`. For Type 2, bring the upstream services
   down there too.
3. Record progress while the workload runs (for example elapsed time and work done) and, on interrupt, build a
   **partial `Result` with valid metrics** from it (key metric with unit, plus how far it got, `status` False).
   Use the empty placeholder (`metadata={"status": False}`) only when nothing was measured yet. Then still run
   validation and summarization (each in its own `try`) so the broken test is reported with its metrics.
4. Surface the outcome last: interrupt -> `pytest.fail` for qualification profiles, `RuntimeError` for
   data-collection profiles; failure -> `pytest.fail`. Do not swallow `KeyboardInterrupt` or call
   `sys.exit` inside the test.
5. Guard prerequisites with `(pytest.fail if is_qualification else pytest.skip)(reason)`.
6. For a new suite (or changed start/stop logic), check it for real before handoff with the **interrupt check** in
   `change-verify` (Ctrl+C in the middle of the workload, and once while still downloading or building):
   nothing may be left running (`docker ps -a`, `docker compose ls`, `ps`, ports, temp folders), also
   processes that ignore SIGINT or run in their own session, and the next run must start cleanly.

## Conventions
- One function per `test_id`; prefer one file per test topic unless several closely related functions
  genuinely share setup (then use `test:` routing within the same profile, see above).
- Don't hardcode device/model lists in the test - pass them through `configs` so profiles can vary them.
- Mark tests needing specific hardware with the appropriate requirement flag (see
  [System Requirements](../../../docs/guides/developer/requirements.md)) instead of hand-rolled `skipif`.

## Gotchas
- A profile key and file name mismatch silently fails discovery - double-check spelling/case.
- Don't put domain-specific test helpers in `sysagent/utils` (see `package-architecture`).
- Use `-nc`/`--no-cache` while iterating; verify both with and without cache before done (`change-verify`).
