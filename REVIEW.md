# Review guidelines

ESQ runs locally on a single system. Review every pull request so it does not widen that system's attack
surface, and so the code stays small, reused, and modular. The full checklist is
`.agents/skills/review-guidelines/SKILL.md`; the developer guide is `docs/guides/developer/`.

## Blocking (request changes)
- Privileged containers: `privileged=True`, `--privileged`, `privileged: true`.
- Services reachable beyond the local machine: ports published without `127.0.0.1:` (including the short
  form `"8888:8888"`), `0.0.0.0` or `::` binds, an exposed Docker daemon, a mounted `/var/run/docker.sock`.
- Containers or Dockerfiles that run as root: no non-root `USER` in the final stage, a trailing `USER root`,
  or a service that must start as root.
- Hardcoded secrets or tokens, `shell=True` or string-built commands, `verify=False`, `eval`/`pickle` on
  untrusted data, unvalidated paths.
- `sysagent` importing from `esq` or any other extension package.

## Container least privilege
- `cap_drop: [ALL]`, then the minimum `cap_add`, each with a comment. Question `SYS_ADMIN`.
- `security_opt: ["no-new-privileges:true"]`; no `seccomp`/`apparmor` `unconfined` without a reason.
- Use specific `devices` plus `group_add` for GPU/NPU access, not privileged mode.
- `network_mode="host"`, `pid: host`, `ipc: host` need a written justification; prefer a bridge network with
  a loopback-published port.
- Read-only root filesystem and `:ro` volumes where possible; pin base images (no `latest`).
- Start containers through `sysagent/utils/infrastructure/docker_client.py`, not a raw `docker run`.

## Code quality
- Search `src/sysagent/utils`, `src/esq/utils`, and the suite's `src/` for an existing helper before
  accepting a new one; ask for reuse or extension instead of a parallel copy.
- Flag copy-pasted blocks, long functions (about 50 lines), large files, and deep nesting. Keep test files
  thin and move reusable logic into the suite's `src/` package or `utils/`.
- Prefer the simple version: no speculative options, no new dependency an existing one covers, no dead code.

## Conformance
- PR links an issue, has an Angular-style title, and states how it was verified.
- Tests and profiles follow the developer guide; user-facing changes update `docs/` and `mkdocs.yml`.

## Also check (frequent findings)
- Test IDs have three segments; display names are short with a correct, consistent device suffix.
- Tests use `execute_test_with_cache`, report interrupts as Broken, and stop their containers in cleanup.
- Shared helpers (`run_command`, `download_file`) instead of `subprocess`/`urllib`; no `esq` naming in
  `sysagent`; components added or removed in every package that uses them (each `pyproject.toml` and lock).
- Stable release tags (not main-branch commits), minimum versions, `uv` in Dockerfiles, no proxy settings
  in source, no `http://` sources, findings fixed rather than suppressed, no commented-out code.
- Key metrics are meaningful and report `-1` on failure; attachments are original tool output.
- Evidence attached: a run or report, and before/after for bug and performance fixes.
- Details: section 7 of `.agents/skills/review-guidelines/SKILL.md`.

For each finding give the file and line, why it matters, and a concrete fix.
