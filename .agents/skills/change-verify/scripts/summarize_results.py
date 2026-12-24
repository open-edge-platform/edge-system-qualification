# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""
Summarize an ESQ ``test_summary.json`` without reading the run log.

Examples:
    python3 summarize_results.py                         # compact table of the latest run
    python3 summarize_results.py --failed                # only failed, broken or skipped tests
    python3 summarize_results.py --test CPU-SKU          # tests whose name contains the text
    python3 summarize_results.py --metrics               # every metric, not only the key one
    python3 summarize_results.py --markdown              # table to paste into a PR comment
    python3 summarize_results.py --compare before.json after.json   # before/after with deltas

The file is written by every run to ``<cli>_data/results/core/test_summary.json`` (``esq_data`` for ``esq``).
Only the latest run's tests are shown by default.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

DEFAULT_GLOB = "*_data/results/core/test_summary.json"
NOT_PASSED = {"failed", "broken", "skipped", "unknown"}


def find_summary(path: str | None) -> Path:
    if path:
        return Path(path)
    matches = sorted(glob.glob(DEFAULT_GLOB), key=lambda p: Path(p).stat().st_mtime, reverse=True)
    if not matches:
        sys.exit(f"No summary found ({DEFAULT_GLOB}); run a test first or pass the path.")
    return Path(matches[0])


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def latest_tests(data: dict) -> list:
    """Tests of the latest run (the file also keeps history of earlier runs)."""
    latest = set(data.get("summary", {}).get("current_run_test_uuids") or [])
    tests = data.get("tests", [])
    selected = [t for t in tests if t.get("latest_uuid") in latest] if latest else tests
    return selected or tests


def fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 1e6 else f"{value:.3e}"
    return str(value)


def metric_text(metric: dict) -> str:
    return f"{fmt(metric.get('value'))} {metric.get('unit') or ''}".strip()


def key_metric(test: dict) -> str:
    metrics = test.get("metrics") or {}
    for name, metric in metrics.items():
        if isinstance(metric, dict) and metric.get("is_key_metric"):
            return f"{name}: {metric_text(metric)}"
    return ""


def header(data: dict) -> str:
    summary, meta = data.get("summary", {}), data.get("summary", {}).get("metadata", {})
    counts = summary.get("status_counts", {})
    shown = ", ".join(f"{k} {v}" for k, v in counts.items() if v)
    return (
        f"{meta.get('cli_name', 'esq')} {meta.get('version', '')} on {meta.get('platform', '?')}: "
        f"{summary.get('current_run_test_count', '?')} tests in {summary.get('current_run_duration_seconds', '?')} s "
        f"({shown})"
    )


def rows(data: dict, args) -> list:
    out = []
    for test in latest_tests(data):
        if args.failed and test.get("status") not in NOT_PASSED:
            continue
        if args.test and args.test.lower() not in test.get("test_name", "").lower():
            continue
        out.append(test)
    return out


def table(header_cells: list, body: list, markdown: bool) -> str:
    if markdown:
        lines = ["| " + " | ".join(header_cells) + " |", "|" + "---|" * len(header_cells)]
        lines += ["| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in body]
        return "\n".join(lines)
    widths = [max(len(str(r[i])) for r in [header_cells] + body) for i in range(len(header_cells))]
    return "\n".join("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)) for r in [header_cells] + body)


def show(data: dict, args) -> None:
    tests = rows(data, args)
    print(header(data) + "\n")
    body = []
    for test in tests:
        if args.metrics:
            for name, metric in (test.get("metrics") or {}).items():
                mark = "*" if metric.get("is_key_metric") else ""
                body.append([test["test_name"], test["status"], f"{name}{mark}: {metric_text(metric)}"])
            if not test.get("metrics"):
                body.append([test["test_name"], test["status"], ""])
        else:
            body.append([test["test_name"], test["status"], key_metric(test), fmt(test.get("duration_seconds"))])
    cells = ["Test", "Status", "Metric (* = key)"] if args.metrics else ["Test", "Status", "Key metric", "Seconds"]
    print(table(cells, body, args.markdown) if body else "No matching tests.")
    for test in tests:
        message = (test.get("status_message") or "").strip()
        if test.get("status") in NOT_PASSED and message:
            print(f"\n{test['test_name']}: {message.splitlines()[0][:300]}")


def compare(before: dict, after: dict, args) -> None:
    def key_metrics(data):
        found = {}
        for test in latest_tests(data):
            for name, metric in (test.get("metrics") or {}).items():
                if metric.get("is_key_metric") or args.metrics:
                    found[(test["test_name"], name)] = (metric, test["status"])
        return found

    old, new = key_metrics(before), key_metrics(after)
    body = []
    for key in sorted(set(old) | set(new)):
        o, n = old.get(key), new.get(key)
        o_text = metric_text(o[0]) if o else "-"
        n_text = metric_text(n[0]) if n else "-"
        delta = ""
        both_numeric = o and n and all(isinstance(x[0].get("value"), (int, float)) for x in (o, n))
        if both_numeric and o[0]["value"]:
            delta = f"{(n[0]['value'] - o[0]['value']) / abs(o[0]['value']) * 100:+.1f}%"
        status = f"{o[1] if o else '-'} -> {n[1] if n else '-'}"
        body.append([key[0], key[1], o_text, n_text, delta, status])
    print("Before: " + header(before) + "\nAfter:  " + header(after) + "\n")
    cells = ["Test", "Metric", "Before", "After", "Change", "Status"]
    print(table(cells, body, args.markdown) if body else "No metrics to compare.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", help="test_summary.json (default: newest */results/core/test_summary.json)")
    parser.add_argument("--failed", action="store_true", help="only failed, broken, skipped or unknown tests")
    parser.add_argument("--test", help="only tests whose name contains this text (for example a test ID)")
    parser.add_argument("--metrics", action="store_true", help="list every metric, not only the key metric")
    parser.add_argument("--markdown", action="store_true", help="markdown table for a PR comment")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="compare two summary files")
    args = parser.parse_args()
    if args.compare:
        compare(load(Path(args.compare[0])), load(Path(args.compare[1])), args)
    else:
        show(load(find_summary(args.path)), args)


if __name__ == "__main__":
    main()
