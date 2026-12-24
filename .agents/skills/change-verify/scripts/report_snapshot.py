#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Screenshot a telemetry panel of one test in an ESQ Allure HTML report, with an area highlighted.

Opens the report in a headless Chromium-based browser (Playwright, system Edge or Chrome), expands the test row,
opens its Telemetry section, captures the requested device panel and draws a coloured outline around the
chart(s) you want the reader to look at. Two reports can be captured and joined into one before/after image.

Setup (once): ``pip install playwright pillow`` (uses the installed Edge/Chrome, no browser download).

Highlight colours carry a meaning (same in every image): green = good (correct, fixed, expected), red = error
(wrong value, regression, defect), orange = uncertain or needs a closer look, blue = reference or context.
Write them as `Title:good|bad|warn|info`; a bare title is blue.

Examples:
    report_snapshot.py shot report.html --test VSN-OBM-017 --panel dGPU --highlight Power:good --out after.png
    report_snapshot.py compare before.html after.html --test VSN-OBM-017 --panel dGPU \\
        --before-highlight Utilization:bad --after-highlight Utilization:good \\
        --labels "Before (6b89e704)" "After (7e1f7b14)" --out compare.png

Panels are the device groups in the Telemetry section (``dGPU``, ``iGPU``, ``CPU``, ``NPU``, ``System``);
highlights are the chart titles inside the panel (``Utilization``, ``Frequency``, ``Temperature``, ``Power``).
"""

import argparse
import sys
from pathlib import Path

_FIND_PANEL = """
([panel, needles]) => {
  const leaf = [...document.querySelectorAll('*')].find(
    e => e.children.length === 0 && e.innerText && e.innerText.trim() === panel && e.offsetParent !== null);
  if (!leaf) return null;
  let node = leaf;
  while (node && node.parentElement) {
    node = node.parentElement;
    const t = node.innerText || '';
    if (needles.every(n => t.includes(n)) && node.getBoundingClientRect().height > 150) break;
  }
  node.setAttribute('data-esq-panel', '1');
  return true;
}
"""

_COLORS = {
    "good": "#00a000",  # green: correct, fixed, expected
    "bad": "#e00000",  # red: error, regression, wrong value
    "warn": "#ff9500",  # orange: uncertain, needs a closer look
    "info": "#1976d2",  # blue: reference or context
}

_HIGHLIGHT = """
([title, color]) => {
  const panel = document.querySelector('[data-esq-panel="1"]');
  const leaf = [...panel.querySelectorAll('*')].find(
    e => e.children.length === 0 && e.innerText && e.innerText.trim() === title);
  if (!leaf) return false;
  let card = leaf;
  while (card.parentElement && card.parentElement !== panel) {
    card = card.parentElement;
    const t = card.innerText || '';
    if (t.includes('AVG') && card.getBoundingClientRect().width < panel.getBoundingClientRect().width * 0.6) break;
  }
  card.style.outline = '5px solid ' + color;
  card.style.outlineOffset = '4px';
  card.style.borderRadius = '6px';
  return true;
}
"""


def _parse_highlight(spec: str) -> tuple:
    """``Title`` or ``Title:good|bad|warn|info`` -> (title, css colour). A bare title is blue (context)."""
    title, _, kind = spec.partition(":")
    kind = kind or "info"
    if kind not in _COLORS:
        sys.exit(f"Unknown highlight meaning '{kind}'; use one of {', '.join(_COLORS)}")
    return title, _COLORS[kind]


def capture(report: Path, test: str, panel: str, highlights: list, out: Path) -> None:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = None
        for channel in ("msedge", "chrome", None):
            try:
                options = {"headless": True, **({"channel": channel} if channel else {})}
                browser = p.chromium.launch(**options)
                break
            except PlaywrightError as exc:
                print(f"browser '{channel or 'chromium'}' not available: {str(exc).splitlines()[0]}", file=sys.stderr)
        if browser is None:
            sys.exit("No Edge, Chrome or Playwright Chromium found")
        page = browser.new_page(viewport={"width": 1500, "height": 1000})
        page.goto(report.resolve().as_uri())
        page.wait_for_timeout(6000)
        for button in page.get_by_role("button", name="Expand All").all():
            try:
                button.click(timeout=2000)
            except PlaywrightError as exc:
                print(f"skipped an 'Expand All' button: {str(exc).splitlines()[0]}", file=sys.stderr)
        page.wait_for_timeout(1500)
        row = page.locator("tr", has_text=test).first
        row.scroll_into_view_if_needed()
        row.locator("td").first.click()
        page.wait_for_timeout(3000)
        telemetry = page.get_by_text("Telemetry", exact=True).first
        telemetry.scroll_into_view_if_needed()
        telemetry.click()
        page.wait_for_timeout(4000)
        needles = ["Utilization", "Power"] if panel.lower().endswith("gpu") else ["Power"]
        if not page.evaluate(_FIND_PANEL, [panel, needles]):
            sys.exit(f"Panel '{panel}' not found for test '{test}' in {report.name}")
        for spec in highlights:
            title, color = _parse_highlight(spec)
            if not page.evaluate(_HIGHLIGHT, [title, color]):
                print(f"warning: chart '{title}' not found in panel '{panel}'", file=sys.stderr)
        page.locator('[data-esq-panel="1"]').screenshot(path=str(out))
        browser.close()


def _header_font(size: int):
    """A regular TrueType font; the default bitmap font is tiny and unreadable once GitHub scales the image down."""
    from PIL import ImageFont

    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def join(before: Path, after: Path, labels: list, out: Path) -> None:
    from PIL import Image, ImageDraw

    images = [Image.open(before).convert("RGB"), Image.open(after).convert("RGB")]
    width = max(i.width for i in images)
    # GitHub shows images about 800-900 px wide, so size the header relative to the image width.
    font_size = max(20, width // 52)
    pad, bar = 12, font_size + 24
    font = _header_font(font_size)
    height = sum(i.height for i in images) + bar * 2 + pad * 3
    canvas = Image.new("RGB", (width + pad * 2, height), "white")
    draw = ImageDraw.Draw(canvas)
    y = pad
    for label, image in zip(labels, images):
        draw.rectangle([0, y, canvas.width, y + bar - 6], fill="#1f2937")
        draw.text((pad + 8, y + (bar - 6) // 2), label, fill="white", font=font, anchor="lm")
        y += bar
        canvas.paste(image, (pad, y))
        y += image.height + pad
    canvas.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    shot = sub.add_parser("shot", help="screenshot one panel with highlights")
    shot.add_argument("report", type=Path)
    cmp_ = sub.add_parser("compare", help="screenshot the same panel in two reports and stack them")
    cmp_.add_argument("before", type=Path)
    cmp_.add_argument("after", type=Path)
    cmp_.add_argument("--labels", nargs=2, default=("Before", "After"))
    for p in (shot, cmp_):
        p.add_argument("--test", required=True, help="test id, e.g. VSN-OBM-017")
        p.add_argument("--panel", default="dGPU", help="device panel: dGPU, iGPU, CPU, NPU, System")
        p.add_argument(
            "--highlight",
            action="append",
            default=[],
            help="chart title to outline, optionally with a meaning: Title:good|bad|warn|info (repeatable)",
        )
        p.add_argument("--out", type=Path, required=True)
    cmp_.add_argument("--before-highlight", action="append", default=[], help="highlights for the before report only")
    cmp_.add_argument("--after-highlight", action="append", default=[], help="highlights for the after report only")
    args = parser.parse_args()

    if args.cmd == "shot":
        capture(args.report, args.test, args.panel, args.highlight, args.out)
    else:
        a, b = args.out.with_suffix(".before.png"), args.out.with_suffix(".after.png")
        capture(args.before, args.test, args.panel, args.before_highlight or args.highlight, a)
        capture(args.after, args.test, args.panel, args.after_highlight or args.highlight, b)
        join(a, b, list(args.labels), args.out)
        a.unlink()
        b.unlink()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
