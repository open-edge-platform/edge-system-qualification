#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Read telemetry and metrics out of an ESQ Allure HTML report, and compare two reports.

The report is a single HTML file; its data is embedded as base64 (``d('<name>','<base64>')``).
This script decodes it in memory, so no server or browser is needed.

Examples:
    report_telemetry.py list report.html
    report_telemetry.py find a.html b.html c.html --test VSN-OBM-017      # which reports have the test + telemetry
    report_telemetry.py telemetry report.html --test VSN-OBM-017 --prefix dgpu
    report_telemetry.py compare before.html after.html --test VSN-OBM-017 --prefix dgpu \\
        --chart pr_compare.png --markdown

Telemetry comes from the per-test log lines ``[Telemetry] platform_telemetry (sample #N): key=value ...``
(sampled about once per second while the test runs), so it works for any report that kept the test log.
"""

import argparse
import base64
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

_BLOB = re.compile(r"d\('([^']+)','([A-Za-z0-9+/=]*)'\)")
_SAMPLE = re.compile(r"\[Telemetry\] platform_telemetry \(sample #\d+\): (.*)")


def load_report(path: Path) -> dict:
    """Return ``{embedded file name: bytes}`` for the report."""
    html = Path(path).read_text(encoding="utf-8", errors="ignore")
    return {name: base64.b64decode(data) for name, data in _BLOB.findall(html)}


def _attachment_ids(node, found: list) -> None:
    if isinstance(node, dict):
        if node.get("ext") == ".txt" and node.get("id"):
            found.append(node["id"])
        for value in node.values():
            _attachment_ids(value, found)
    elif isinstance(node, list):
        for value in node:
            _attachment_ids(value, found)


def tests(blobs: dict) -> list:
    """List the tests in the report: name, status and the log attachment ids."""
    result = []
    for name, raw in blobs.items():
        if not name.startswith("data/test-results/"):
            continue
        data = json.loads(raw)
        ids: list = []
        _attachment_ids(data, ids)
        result.append({"name": data.get("name", ""), "status": data.get("status", ""), "logs": ids})
    return sorted(result, key=lambda t: t["name"])


def samples(blobs: dict, test: dict) -> list:
    """Return the ordered telemetry samples of a test as a list of ``{metric: value}``."""
    rows = []
    for log_id in test["logs"]:
        raw = blobs.get(f"data/attachments/{log_id}.txt")
        if not raw:
            continue
        for line in raw.decode("utf-8", errors="ignore").splitlines():
            match = _SAMPLE.search(line)
            if not match:
                continue
            row = {}
            for pair in match.group(1).split():
                key, _, value = pair.partition("=")
                try:
                    row[key] = float(value)
                except ValueError:
                    continue
            rows.append(row)
        if rows:
            break  # the test log is the attachment that holds the samples
    return rows


def find_test(blobs: dict, needle: str) -> dict:
    matches = [t for t in tests(blobs) if needle.lower() in t["name"].lower()]
    if not matches:
        sys.exit(f"No test matching '{needle}'")
    return matches[0]


def summarize(rows: list, prefix: str) -> dict:
    series = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if key.startswith(prefix):
                series[key].append(value)
    return {
        key: {
            "n": len(values),
            "nonzero": sum(1 for v in values if v > 0),
            "mean": statistics.mean(values),
            "max": max(values),
        }
        for key, values in sorted(series.items())
    }


def _table(summary: dict, label: str) -> str:
    lines = [f"{label}", "metric                        n  nonzero      mean       max"]
    for key, s in summary.items():
        lines.append(f"{key:26} {s['n']:5} {s['nonzero']:8} {s['mean']:9.2f} {s['max']:9.2f}")
    return "\n".join(lines)


def _chart(before_rows: list, after_rows: list, keys: list, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(keys), 2, figsize=(11, 3 * len(keys)), squeeze=False)
    for col, (label, rows) in enumerate((("Before", before_rows), ("After", after_rows))):
        x = [i / 60 for i in range(len(rows))]
        for row_idx, key in enumerate(keys):
            y = [r.get(key, 0) for r in rows]
            axes[row_idx][col].plot(x, y)
            axes[row_idx][col].fill_between(x, y, alpha=0.2)
            axes[row_idx][col].set_ylabel(key)
            axes[row_idx][col].grid(alpha=0.3)
        axes[0][col].set_title(label)
        axes[-1][col].set_xlabel("Test duration (min)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list", help="list tests and status")
    p_list.add_argument("report", type=Path)
    p_tel = sub.add_parser("telemetry", help="telemetry statistics of one test")
    p_tel.add_argument("report", type=Path)
    p_tel.add_argument("--test", required=True, help="test id or part of the name")
    p_tel.add_argument("--prefix", default="", help="metric prefix, e.g. dgpu, igpu, cpu, npu")
    p_find = sub.add_parser("find", help="which reports contain a test, and do they keep telemetry samples")
    p_find.add_argument("reports", type=Path, nargs="+")
    p_find.add_argument("--test", required=True)
    p_cmp = sub.add_parser("compare", help="compare the same test in two reports")
    p_cmp.add_argument("before", type=Path)
    p_cmp.add_argument("after", type=Path)
    p_cmp.add_argument("--test", required=True)
    p_cmp.add_argument("--prefix", default="")
    p_cmp.add_argument("--chart", type=Path, help="write a before/after PNG chart")
    p_cmp.add_argument("--markdown", action="store_true", help="wrap the tables in a fenced block")
    args = parser.parse_args()

    if args.cmd == "list":
        for t in tests(load_report(args.report)):
            print(f"{t['status']:8} {t['name']}")
        return

    if args.cmd == "telemetry":
        blobs = load_report(args.report)
        test = find_test(blobs, args.test)
        print(_table(summarize(samples(blobs, test), args.prefix), f"{test['name']} ({args.report.name})"))
        return

    if args.cmd == "find":
        for report in args.reports:
            blobs = load_report(report)
            matches = [t for t in tests(blobs) if args.test.lower() in t["name"].lower()]
            if not matches:
                print(f"no test    {report.name}")
                continue
            rows = samples(blobs, matches[0])
            print(f"{matches[0]['status']:8} samples={len(rows):4}  {report.name}")
        return

    blobs_a, blobs_b = load_report(args.before), load_report(args.after)
    test_a, test_b = find_test(blobs_a, args.test), find_test(blobs_b, args.test)
    rows_a, rows_b = samples(blobs_a, test_a), samples(blobs_b, test_b)
    text = "\n\n".join(
        [
            _table(summarize(rows_a, args.prefix), f"Before: {test_a['name']} ({args.before.name})"),
            _table(summarize(rows_b, args.prefix), f"After: {test_b['name']} ({args.after.name})"),
        ]
    )
    print(f"```text\n{text}\n```" if args.markdown else text)
    if args.chart:
        keys = [k for k in summarize(rows_b, args.prefix)]
        _chart(rows_a, rows_b, keys, args.chart, test_b["name"])
        print(f"chart: {args.chart}")


if __name__ == "__main__":
    main()
