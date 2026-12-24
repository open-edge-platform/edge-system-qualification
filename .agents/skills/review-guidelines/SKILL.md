---
name: review-guidelines
description: Review a pull request against this repo's developer guidelines - package architecture, local-only (loopback) networking, least-privilege containers, non-root Dockerfiles, secure coding, and code reuse/modularity/low complexity. Use when asked to review a PR or diff, when requested as a reviewer, or to self-review before opening a PR.
version: "0.2"
metadata:
  visibility: public
---

# Reviewing a pull request

ESQ runs locally on a single system, so a change must not widen the attack surface of that machine. Review
against the developer guide (`docs/guides/developer/`) plus the rules below. The short always-on version of
these rules is `REVIEW.md` at the repo root; this file is the detailed reference.

## Process
1. Read the PR description and linked issue: does the diff match the stated scope and acceptance criteria?
2. Read the whole diff once, then group findings by severity (see Output). Don't comment on style that ruff
   already enforces (`line-length = 120`, double quotes).
3. For each new function, helper, class, or container option, search the repo before accepting it as new
   (see section 6). Open the surrounding files, not just the diff hunk.
4. Run the quick detector below on the diff, then judge each hit in context.

```bash
git diff origin/main...HEAD -U0 | grep -nE '^\+.*(privileged|0\.0\.0\.0|"::"|network_mode|pid_mode|ipc_mode|docker\.sock|USER root|shell=True|verify=False|:latest|unconfined|cap_add|SYS_ADMIN|os\.system|eval\(|pickle)'
```

## 1. Developer-guideline conformance
- PR is linked to an issue (`closes #n`), the title follows Angular conventions, and the scope is one issue.
- Package ownership is right (see `package-architecture`): generic infrastructure in `sysagent`, domain
  logic in the extension package, and `sysagent` never imports an extension package.
- A component (dependency, util, suite, profile, container, CLI option) that is added, moved, or removed is
  handled in every package that uses it and only there: search all `src/*` packages, each package's
  `pyproject.toml` and lock file, profiles, and docs **at the PR head, including files the PR did not
  touch**. A dependency removed from one package may still be listed in a sibling manifest or imported by
  another package; a shared util another package still uses must stay or move to `sysagent`.
- New tests follow `test-suite-create`: profile key == file name, the 7-step pattern, parameters read from
  the `configs` fixture, requirement flags instead of hand-rolled skips, `Result`/`Metrics` for output,
  KPIs only in qualification profiles. A new test, device or replacing profile is listed in the sub-suite's
  `smoke.yml` (fastest variant per device), and a removed or renamed test ID is removed from it.
- New or changed profiles follow `profile-create`: exact dotted names, inheritance/labels instead of copies.
- Docs updated: a `docs/suites/` or `docs/profiles/` page and the `mkdocs.yml` nav for anything user-facing.
- The PR states how it was verified (see `change-verify`) and the local public scans pass (`scan-public`).

## 2. Local-only networking (must not listen on all interfaces)
- Published ports bind loopback explicitly: `127.0.0.1:<host>:<container>`. Flag `0.0.0.0`, `::`, an empty
  host IP, and the short form `"8888:8888"` (Docker binds that to all interfaces).
- Servers started by Python code bind `127.0.0.1`/`localhost`, never `0.0.0.0` or `::`.
- `network_mode="host"` / `--network host` needs a written justification in the code. Prefer a bridge
  network with a loopback-published port. Also flag `pid: host`, `ipc: host`, and `publish_all_ports`.
- Reuse the existing loopback enforcement in `esq/suites/ai/gen/src/chatqna_core/runtime.py` instead of
  writing a second one; if another package needs it, promote it to `sysagent/utils` (`package-architecture`).
- The Docker daemon is never exposed over TCP, and `/var/run/docker.sock` is never mounted into a container
  (a read-only mount still gives full daemon access).

## 3. Container runtime: least privilege
- No `privileged=True`, `--privileged`, or `privileged: true`. This is a blocking finding.
- Start from `cap_drop: [ALL]` and add only what is needed with `cap_add`; every added capability needs a
  comment saying why. Treat `SYS_ADMIN` as near-privileged: require a justification and ask whether a
  narrower capability (for example `PERFMON`) or a device mapping would do.
- Set `security_opt: ["no-new-privileges:true"]`. Do not use `seccomp=unconfined` or `apparmor=unconfined`
  without a justification.
- Give hardware access through specific `devices` (for example `/dev/dri`) plus `group_add` (`render`,
  `video`), not privileged mode.
- Run as a non-root `user`. Mount the root filesystem read-only (`read_only: true` plus `tmpfs`) where the
  workload allows. Mount volumes read-only (`:ro`) unless the container must write, and never mount `/`,
  `/etc`, `/proc`, `/sys`, or a home directory read-write.
- Set resource limits (memory, cpus, pids) for long-running services where practical.
- Start containers through `sysagent/utils/infrastructure/docker_client.py` (`run_container`) rather than
  shelling out to `docker run`, and pass the hardening options through it. Its `privileged` default is
  `False`; flag any new call or default that turns it on.
- Secrets are never baked into images, build args, compose files, or logs.

**Elevated privileges that were added for a reason** (`pid_mode: host`, `SYS_PTRACE`, `PERFMON`, `SYS_ADMIN`,
`network_mode: host`): first read the author's justification, then judge it. Look at the comment next to the
setting, the PR description, the PR conversation and the linked issue, and at any report or screenshot they
attached as evidence (it may already show the symptom and the fix). If the reason and the evidence are
there, do not ask for the same explanation again.
- **Establish the facts before suggesting anything.** What user does the container run as (the image's `USER`,
  a compose/`run_container` `user`; an unset `user` means the image default, often root)? How do the
  component's own docs and compose file run it? What does the tool's documentation say it
  needs and which alternatives it supports? A suggestion whose premise you did not confirm (for example
  "run as non-root" when the image needs root for its sysfs reads, or when a capability such as `SYS_PTRACE`
  is only effective for root) is noise; leave it out, or state why it does not apply. Open the file that
  proves each fact (Dockerfile, entrypoint, process supervisor config) and cite it only for what it proves.
- State the purpose of each option: whether root or the extra capabilities can be avoided, as the rules in
  this section ask (non-root `user`, `cap_drop: [ALL]`, no broad `cap_add`).
- Compare with the component's own default deployment: when it is already narrower than that (not
  `privileged`, `no-new-privileges`, only the needed capabilities added), say so.
- Offer only options that are real for that tool, each with its reason and cost, to evaluate (never
  claimed to work without a run). Examples of the kinds that are sometimes available: a tool option that
  reads the data from perf/PMU counters instead of per-process `/proc` (no host PID or `SYS_PTRACE`, needs a
  kernel and tool version that support it, and an upstream change when the image does not expose the option);
  `cap_drop: [ALL]` plus only the capabilities needed (works only if the image's own processes do not need
  the dropped ones; needs a trial run with the health check and all metrics); a narrower device or mount.
- If no option applies, a short written note on why is enough to resolve the point; the finding is then
  **Optional** rather than **Should fix**.

## 4. Dockerfiles
- The final stage ends with a non-root `USER` (a dedicated user and group, ideally a numeric UID). No
  trailing `USER root`. Use `COPY --chown=` instead of a later recursive `chown`.
- The service the container runs starts and stays as that non-root user. If setup needs root, do it at build
  time, not in the entrypoint.
- Pin base images to a specific version tag or digest, never `latest`. Prefer multi-stage builds so build
  tools and caches are not in the final image.
- `apt-get install --no-install-recommends` followed by cleaning the package lists, in one `RUN`.
- No `curl | sh` without a checksum or signature check; use `COPY` rather than `ADD` with a URL.
- Add `HEALTHCHECK` for long-running services, and a `.dockerignore` that excludes `.git`, keys, and data.
- `EXPOSE` documents a port but does not publish it; check how it is actually published (section 2).

## 5. Secure coding
- No `shell=True`, `os.system`, or string-built commands: pass `subprocess` an argument list. Validate
  user-controlled input with an allow-list, and resolve and check paths before use.
- Files and directories are created with restrictive permissions (`0o750`/`0o770`, `0o600` for secrets).
- `yaml.safe_load`, never `yaml.load`; no `eval`, `exec`, or `pickle` on untrusted data; no
  `verify=False` or disabled certificate checks; no hardcoded credentials or tokens; secrets are not logged.
- Downloaded assets are fetched over HTTPS from a pinned source and verified where a checksum exists.

**Third-party components and data sources** (a package, image, repository, model, dataset or downloaded file
that is new or changes): the review keeps the risk of third-party use low.
- **Still maintained?** Check upstream yourself: archived or read-only, last release and last commit, open
  advisories, owner (an organization versus a personal account), license. Archived, abandoned or personal-account
  sources are high risk; give the facts and dates in the finding.
- **Pinned.** Anything merged to `main` or a release branch uses a stable release tag or a fixed commit or
  digest (named in a comment), never a branch (`main`, `master`, `refs/heads/...`), `latest`, or a random dev
  commit. Point to the exact tag or commit to use.
- **Open Edge Platform (OEP) release versions.** A suite pinned to "the OEP release" does not need a tag in
  its own upstream repo. Each suite in the [OEP profile README](https://github.com/open-edge-platform/.github/blob/main/profile/README.md)
  links to its versioned documentation (for example the 2026.3 Loss Prevention page under
  `docs.openedgeplatform.intel.com/2026.3/edge-ai-suites/ai-suite-retail/`), and that release points at a commit,
  tag or `release-<version>` branch of the suite repo (for example `intel-retail/loss-prevention`
  `release-2026.3.0`). Accept the head commit of that release branch when the upstream has no final tag yet.
  Verify it (`gh api repos/<o>/<r>/branches/<release-branch> --jq .commit.sha`) and ask that the comment names
  what it is ("OEP 2026.3 release, `release-2026.3.0` branch head") rather than a tag that does not exist.
- **Release branches.** After code freeze the release's third-party list (BOM) is approved, so a bug fix on
  `release/<year>.<q>` must not add a new component; only components already approved or already used in the
  repo qualify. Search the tree (`git grep` for the source, `pyproject.toml`, profile URLs, Dockerfiles) for one
  already in use. A genuinely new component needs the normal approval first, on `main` as well.
- **Ask why.** If the PR description, conversation, linked issue and a comment or docstring at the change do not
  say why a component or source changed, ask that question in the thread before proposing a fix; the reason
  decides the right approach and is what the re-review checks.

## 6. Code quality: reuse, modularity, low complexity
**Reuse before adding.** For every new helper, class, constant block, or container/config option, search
first:
```bash
grep -rniE "def .*(<keyword>)" src/sysagent/utils src/esq/utils
grep -rn "<distinctive string or option>" src
```
Check `sysagent/utils` (docker client, config loader, `Result`/`Metrics`/`Cache`, asset management, system
checks, telemetry) and the package's own `utils/` and suite `src/` folders. Ask for the existing function to
be used or extended instead of a parallel one. Flag blocks of roughly ten or more lines copied across tests
or suites, and ask for a shared helper in the owning package (or `sysagent` if several packages need it).

**Judge where the existing helper lives, not only that it exists.** A match inside one suite's `src/` (or a
single test module) is not reusable by other suites, and importing it from there couples unrelated code to that
suite. When the helper is generic (process liveness, file locking, port checks, size or time formatting, command
wrappers) and the PR needs it, do not accept a second copy and do not accept an import across suites either:
suggest **moving** it to a shared module and updating every caller. Pick the home by who uses it and whether it
names an extension: used by several suites of one package -> that package's `utils/` (for example
`esq/utils/`); needed by several packages or free of any extension naming -> `sysagent/utils/`. Prefer an
existing module with the same purpose over a new file; a new module needs one clear purpose. A move is a
**Should fix** when the PR would otherwise duplicate or cross-import, and the finding names the source
function, the target module and the callers to switch. Check the move keeps behavior (compare the old and the
new body, and call out differences such as error handling), keeps the tests, and leaves no stale copy.
Example (#1563): `is_process_running` lived in the KVM suite's `qemu.py`; the PR needed the same check in the
Metrics Manager code, so it was moved to `esq/utils/process_utils.py`, both callers use it, and the private copy
was removed.

**Modularize.** A test file orchestrates; reusable logic belongs in the suite's `src/` package or the
package `utils/`. Flag files that keep growing past a few hundred lines, functions past roughly fifty
lines, and one function doing several unrelated jobs. When a PR does split code into modules, check that
each module has one clear purpose and does not duplicate an existing one.

**Keep it simple.** Flag deep nesting (more than three levels), long parameter lists (group them in a config
object), speculative flexibility nobody uses, new dependencies that an existing one already covers, dead or
commented-out code, leftover debug prints, and logic that hardcodes values the profile `configs` should
carry. Prefer the straightforward version.

## 7. Recurring review points
These come up again and again in reviews of this repo; check each one that applies to the diff.

**Tests** (`docs/guides/developer/writing-tests.md`)
- Test IDs follow the naming convention with at least three segments (`ROB-ACT-001`, not `ROB-001`).
- Display names are short, without a prefix that repeats the section (no `Robotics -` inside the robotics
  section), and the device suffix is consistent and correct: `(CPU)`, `(iGPU)`, `(dGPU)`, `(NPU)`, matching
  where the test really runs. Test files are named `test_<feature>.py` (no `_benchmark` suffix).
- The test follows the full execution pattern: stages run inside `execute_test_with_cache` and proper
  `try`/`except` blocks so an interrupt or error is reported as **Broken**, not Passed, and the same test with
  the same parameters is not re-run. `cleanup()` stops any running container (`remove=True` does not run on
  an interrupt), so a cancelled run does not leave workloads behind.
- Suite-based hierarchy only: no Allure behavior labels (`epic`/`feature`/`story`).
- Requirements sit at the right level: a profile-level requirement blocks the whole profile, a test-level
  one only skips that test (so a 16 GB system can still run the rest). Device-specific tests set the device
  requirement flag (for example `igpu_required`) so they skip, rather than pass, on systems without it.
- `config.yml`, `kpi_refs`, and the status column belong to qualification profiles only; horizontal and
  vertical profiles collect data.

**Profiles and reports**
- No new profile parameter or test-specific report customization when an existing mechanism covers it
  (for example `verified_reference_data`). One profile file per use case rather than one large file.
- The key metric is meaningful for comparing systems (a rate or latency, not a pass/fail status) and stays
  comparable when the duration changes (per second rather than a total). On failure the same key metric
  reports `-1`. Units are short labels in common use (`fps`, `ms`, `%`, `devices`); configuration values
  go in metadata, not metrics. Say how a value is aggregated (for example the average of five runs).
- Attachments are the tool's original output, not a reformatted copy, and empty attachments are not added.
- Report changes come with before and after screenshots or reports, including telemetry graphs. Compare
  against an earlier report without a browser with `report_telemetry.py` and take highlighted before/after
  panel screenshots with `report_snapshot.py` (`change-verify`, "Compare with a previous report").

**Code**
- Use the shared helpers: `sysagent.utils.core.process.run_command` instead of `subprocess`, and
  `sysagent.utils.infrastructure.setup_dependency.download_file` instead of `urllib` or a new downloader.
  Do not keep a second copy of a helper in an extension package when `sysagent` already has one.
- Generic code in `sysagent` (and shared CSS/JS) does not hardcode the extension name (`esq_profiles.yml`
  becomes `custom_profiles.yml`), so other packages can use it unchanged.
- Fix scanner and linter findings instead of suppressing them (`# nosec`, `# noqa`), unless the suppression
  is justified in a comment.
- No proxy settings or sudoers changes in source, scripts, or images: proxies belong to the user's Docker
  client or daemon configuration. No `http://` download sources.
- No commented-out code, comments that list what is disabled, or comments that only say something is "for
  security".

**Containers and dependencies**
- Third-party code comes from a stable release tag (with a comment naming the tag), not a commit on a main
  branch; a commit that is the head of an OEP release branch is fine when the comment says so (see section 5).
  `requirements.txt` files declare minimum versions.
- Dockerfiles install Python packages with `uv` instead of `pip --break-system-packages`.
- A version bump is applied everywhere the component is used: every suite, container, profile, doc page,
  and each package's `pyproject.toml` and lock file.
- Docker builds use the closest common directory as the build context plus a `.dockerignore`, instead of
  copying shared files into a temporary context.
- Services started by the framework itself use non-default host ports so they don't collide with the
  application under test. Don't hardcode group IDs such as the `render` GID; detect them.

**Docs and PR**
- Update the existing page instead of adding a second one that repeats it; keep test ID lists, profile
  names, commands, and versions in the docs in step with the change. CLI help text stays short.
- The PR describes the change, carries verification evidence (a run or report that shows the result, and a
  before/after comparison for bug fixes and performance changes), and contains no unrelated edits such as
  `.gitignore` or editor settings changes. Good evidence is a short metrics table built from
  `test_summary.json` (`change-verify`, `summarize_results.py --compare ... --markdown`), not a pasted log.
  A reviewer can read the same JSON (workflow artifact or local run) instead of scrolling the log.
- Performance changes are compared against the previous numbers; a large drop needs an explanation.
- **New platform support** (CPU generation mapping, new SKU in a tier): the PR carries a qualification report from
  the new system, and the review compares it with earlier platforms of the same tier (profile and test IDs, KPIs,
  CPU cores split into P/E/LPE, iGPU EUs, RAM; the core mix and RAM change the numbers). A report built from
  local changes with the same key changes is accepted as evidence if the PR says what differs from the head; a
  re-run at the head is welcome, not required. Check the report's core topology and codename look right for the
  new CPU (a detection heuristic can mislabel a new core layout); if so, the detection fix belongs in the same PR.
  The `verified_reference_data` rows of the AI Edge System qualification profile come from the program owner
  once the platform is validated, so they are not an author task: write a **Note** ("reference data will follow
  from the program owner"), not an Optional change request.
- **Dockerfile variants that became identical** (for example `.dgpu`/`.npu` after a base image bump) are the
  author's call: separate files keep later driver or customization changes to a version edit. Do not require
  consolidating; ask the author to weigh it against the new platform's results versus older platforms (already
  optimized, or does it still need newer drivers) and to note why the variants stay.

## Output
Give a verdict (approve, comment, or request changes) and group findings with these plain labels:
- **Must fix** (blocking): privileged containers, services exposed beyond loopback, root-only images or
  processes, docker socket or sensitive host mounts, secrets, command or path injection, wrong package
  direction.
- **Should fix**: missing capability justification, duplicated or oversized code, missing docs or tests,
  unpinned images, missing verification evidence.
- **Optional**: naming, comments, minor simplifications and matters of preference; the author may decline.

Each finding: `path:line`, what is wrong, why it matters here, and a concrete fix. Also say what you checked
and found fine, so the author knows the review covered it.
