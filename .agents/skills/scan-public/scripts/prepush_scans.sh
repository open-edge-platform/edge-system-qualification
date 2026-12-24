#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Pre-push scans for what changed. Mirrors the static-analysis checks that run in CI, so scan runners are not
# spent on findings a local run can catch first.
#
# Usage:
#   prepush_scans.sh [--base <ref>] [--all]
#     --base <ref>  compare against this ref (default: origin/main); uncommitted files are included
#     --all         scan everything instead of only what changed
#   BANDIT_CONFIG=<file> prepush_scans.sh   use this Bandit config instead of the default one
#
# Scans only run when a relevant file changed (code, shell, Dockerfile, dependency or lock files), like CI.
# Bandit checks the changed Python files (--all: the whole tree). Ruff lint and zizmor must not add findings
# compared with the base ref (existing ones are not counted).
# Missing tools are reported as skipped; install them or run on the dev system. Exit code 1 if any scan fails.

set -uo pipefail

# uv installs tools here; non-interactive shells often do not have it on the PATH.
PATH="$HOME/.local/bin:$PATH"

BASE="origin/main"
ALL=false
while [ $# -gt 0 ]; do
    case "$1" in
        --base) BASE="${2:?--base needs a ref}"; shift 2 ;;
        --all) ALL=true; shift ;;
        -h | --help) sed -n '2,16p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

cd "$(git rev-parse --show-toplevel)" || exit 2

if $ALL; then
    files=$(git ls-files)
else
    files=$({ git diff --name-only "$BASE"...HEAD; git diff --name-only HEAD; git ls-files --others --exclude-standard; } 2>/dev/null | sort -u)
fi
existing=$(printf '%s\n' "$files" | while IFS= read -r f; do [ -n "$f" ] && [ -f "$f" ] && printf '%s\n' "$f"; done)

has() { printf '%s\n' "$existing" | grep -qE "$1"; }
list() { printf '%s\n' "$existing" | grep -E "$1" || true; }

# Same file patterns that trigger the security scans in CI.
CODE_PATTERN='\.(py|js|jsx|ts|tsx|sh|patch)$|[Dd]ockerfile(\.[a-zA-Z0-9_-]+)?$|\.dockerfile$|requirements.*\.txt$|package.*\.json$|yarn\.lock$|uv\.lock$|Pipfile|pyproject\.toml$'
DEP_PATTERN='requirements.*\.txt$|package.*\.json$|yarn\.lock$|uv\.lock$|Pipfile|pyproject\.toml$|[Dd]ockerfile(\.[a-zA-Z0-9_-]+)?$|\.dockerfile$'

# Resolve a tool: installed, or run through uvx when available.
tool() {
    if command -v "$1" > /dev/null 2>&1; then echo "$1"
    elif command -v uvx > /dev/null 2>&1; then echo "uvx $1"
    fi
}

summary=""
failed=false
record() { summary+="$(printf '| %-22s | %s | %s |' "$1" "$2" "$3")"$'\n'; }
run_step() {
    local name="$1"; shift
    echo "=== $name"
    if "$@"; then record "$name" "✓" "passed"; else record "$name" "✗" "failed"; failed=true; fi
}
skip_step() { echo "=== $1: skipped ($2)"; record "$1" "–" "$2"; }

if ! $ALL && ! has "$CODE_PATTERN" && ! has '\.github/workflows/'; then
    echo "Only documentation or other non-code files changed: the security scans are not needed."
    if has '^docs/|^mkdocs\.yml$'; then echo "Docs changed: run the strict docs build (see SKILL.md)."; fi
    exit 0
fi

# Findings that existed before are not yours to fix: compare the count in the changed files with the base ref and
# fail only when the change adds findings. $1 name, $2 tool command, $3 regex of one finding per line, then files.
no_new_findings() {
    local name="$1" cmd="$2" re="$3" tmp f head_n base_n
    shift 3
    echo "=== $name (no new findings)"
    head_n=$($cmd "$@" 2>&1 | grep -cE "$re" || true)
    tmp=$(mktemp -d)
    for f in "$@"; do
        if git cat-file -e "$BASE:$f" 2> /dev/null; then
            mkdir -p "$tmp/$(dirname "$f")"
            git show "$BASE:$f" > "$tmp/$f"
        fi
    done
    base_n=0
    if [ -n "$(find "$tmp" -mindepth 1 -print -quit)" ]; then
        base_n=$( (cd "$tmp" && $cmd "$@" 2>&1) | grep -cE "$re" || true)
    fi
    rm -rf "$tmp"
    if [ "${head_n:-0}" -le "${base_n:-0}" ]; then
        record "$name" "✓" "no new findings (${head_n:-0} existing)"
    else
        record "$name" "✗" "$((head_n - base_n)) new finding(s): run it on the changed files"
        failed=true
    fi
}

# Python: format is checked; lint must not add findings (existing files already carry some).
if has '\.py$'; then
    ruff=$(tool ruff)
    if [ -n "$ruff" ]; then
        # shellcheck disable=SC2046,SC2086
        run_step "ruff format" $ruff format --check $(list '\.py$')
        # shellcheck disable=SC2046
        no_new_findings "ruff check" "$ruff check --output-format concise" '^[^ ]+:[0-9]+:[0-9]+: ' $(list '\.py$')
    else
        skip_step "ruff" "ruff and uvx not found"
    fi
fi

# Bandit: the changed Python files (tests are not scanned, like CI). --all scans the whole tree.
if $ALL; then
    bandit_targets="-r . -x ./.git,./.github,./tests,./.venv,./node_modules"
else
    bandit_targets=$(list '\.py$' | grep -vE '^tests/' | tr '\n' ' ' || true)
fi
if [ -n "${bandit_targets// /}" ]; then
    bandit=$(tool bandit)
    if [ -n "$bandit" ]; then
        # shellcheck disable=SC2086
        run_step "bandit" $bandit $bandit_targets ${BANDIT_CONFIG:+-c "$BANDIT_CONFIG"} -q -f txt
    else
        skip_step "bandit" "bandit and uvx not found"
    fi
fi

# ShellCheck: changed shell scripts (CI checks every script except tests/, package.sh and setup.sh).
shell_files=$(list '\.sh$' | grep -vE '^tests/|^package\.sh$|^setup\.sh$' || true)
if [ -n "$shell_files" ]; then
    if command -v shellcheck > /dev/null 2>&1; then
        # shellcheck disable=SC2086
        run_step "shellcheck" shellcheck $shell_files
    else
        skip_step "shellcheck" "shellcheck not found"
    fi
fi

# Trivy: Dockerfile misconfigurations and dependency vulnerabilities.
if $ALL || has '[Dd]ockerfile(\.[a-zA-Z0-9_-]+)?$|\.dockerfile$'; then
    if command -v trivy > /dev/null 2>&1; then
        run_step "trivy config" trivy config --exit-code 1 --file-patterns 'dockerfile:.*dockerfile' \
            --skip-dirs '**/node_modules' --skip-dirs '**/.venv' --quiet .
    else
        skip_step "trivy config" "trivy not found"
    fi
fi
if $ALL || has "$DEP_PATTERN"; then
    if command -v trivy > /dev/null 2>&1; then
        run_step "trivy fs" trivy fs --exit-code 1 --scanners vuln --severity UNKNOWN,LOW,MEDIUM,HIGH,CRITICAL \
            --skip-dirs '**/node_modules' --skip-dirs '**/.venv' --quiet .
    else
        skip_step "trivy fs" "trivy not found"
    fi
fi

# GitHub workflow files: the changed ones must not add findings.
if has '\.github/workflows/.*\.ya?ml$'; then
    zizmor=$(tool zizmor)
    if [ -n "$zizmor" ]; then
        # shellcheck disable=SC2046
        no_new_findings "zizmor" "$zizmor --no-progress" '^(error|warning|info|note|help)\[' $(list '\.github/workflows/.*\.ya?ml$')
    else
        skip_step "zizmor" "zizmor and uvx not found"
    fi
fi

if has '^docs/|^mkdocs\.yml$'; then record "docs build" "–" "run it (see SKILL.md)"; fi

echo
echo "| Scan                   | Status | Result |"
echo "|------------------------|--------|--------|"
printf '%s' "$summary"
echo
echo "✓ passed   ✗ failed   – skipped or manual"
if $failed; then exit 1; fi
