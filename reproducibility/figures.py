"""Rebuild the README figures from published scores and the optional frame cache."""
import argparse
import base64
import csv
import io
from pathlib import Path
from xml.sax.saxutils import escape

from protocol import BUDGETS, CLIPS, MODELS, RESULTS, SITES, SIZES, WORK, require, splits

SCORE_FIGURE = "figure-2-model-comparison.svg"
INK = "#122f35"
GREEN = "#006652"
MUTED = "#536e74"
LINE = "#c8d9dc"
MINT = "#e9f5ef"
WHITE = "#ffffff"


class Figure:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.svg = [f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
                    'xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI,Arial,sans-serif" '
                    'style="display:block;font-variant-numeric:tabular-nums">']
        self.rect(0, 0, width, height, WHITE)

    def rect(self, x, y, w, h, color):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def text(self, x, y, value, size, color=INK, weight=400, align="middle"):
        self.svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                        f'font-weight="{weight}" text-anchor="{align}">{escape(value)}</text>')

    def path(self, d, color=MUTED, fill="none", width=2.5):
        self.svg.append(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}"/>')

    def photo(self, x, y, side, pixels):
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        self.svg.append(f'<image x="{x}" y="{y}" width="{side}" height="{side}" href="{url}"/>')

    def render(self, browser, output):
        page = browser.new_page(viewport={"width": self.w, "height": self.h}, device_scale_factor=2)
        page.set_content('<body style="margin:0">' + "".join(self.svg) + "</svg></body>")
        page.evaluate("document.fonts.ready")
        page.screenshot(path=str(output))
        page.close()


def workflow(frames):
    f = Figure(1240, 354)
    for j, (x, end, name) in enumerate([(17, 426, "Sample a video"), (481, 794, "Classify the clip"),
                                        (858, 1223, "Compare seven models")], 1):
        f.text(x, 40, f"0{j}", 23, GREEN, 500, "start")
        f.text(x+40, 40, name, 27, INK, 700, "start")
        f.rect(x, 59, end-x, 1.5, LINE)
    f.text(221, 111, "16 evenly spaced frames per clip", 21)
    for i, j in enumerate((0, 9, 15)):
        x = 17 + 139*i
        f.photo(x, 135, 131, frames[15182, j])
        f.text(x+65.5, 296, f"Frame {j+1}", 18, MUTED)
    f.path("M434 153 H462")
    f.path("M461 146 L473 153 L461 160 Z", fill=MUTED, width=0)
    f.rect(481, 91, 313, 88, INK)
    f.text(637.5, 143, "Frozen video encoder", 23, WHITE, 700)
    f.path("M638 179 V219")
    f.path("M631 218 L638 231 L645 218 Z", fill=MUTED, width=0)
    f.rect(481, 232, 313, 96, MINT)
    f.text(637.5, 288, "Linear classifier", 24, GREEN, 700)
    f.path("M794 280 H807 Q819 280 819 268 V222 Q819 210 831 210 H840")
    f.path("M839 203 l12 7 l-12 7 Z", fill=MUTED, width=0)
    f.rect(858, 162, 365, 96, MINT)
    f.text(1040, 218, "Mean macro-F1", 24, GREEN, 700)
    return f


def comparison(scores):
    """Build the standalone Figure 2 SVG from the 28 mean macro-F1 scores."""
    require(set(scores) == {(m, b) for m in MODELS for b in BUDGETS}, "Incomplete plot data")
    models = sorted(MODELS, key=lambda m: -scores[m, "600"])
    best = {b: max(scores[m, b] for m in models) for b in BUDGETS}
    f = Figure(960, 480)
    f.svg.append("<title>Mean macro-F1 across four held-out sites by model and training set size</title>")

    symbols = {
        "150": '<circle r="7.5" fill="#3261a5"/>',
        "600": '<rect x="-7" y="-7" width="14" height="14" fill="#007663"/>',
        "2400": '<path d="M0 -9 L9 7 H-9 Z" fill="#b34a12"/>',
        "all": '<path d="M0 -9 L9 0 L0 9 L-9 0 Z" fill="#6f449f"/>',
    }

    def marker(x, y, budget):
        f.svg.append(f'<g transform="translate({x} {y})" stroke="white" stroke-width="1.5">'
                     f'{symbols[budget]}</g>')

    def position(value):
        return round(186 + (value-15) * (930-186) / (50-15), 2)

    for tick in range(15, 51, 5):
        x = position(tick)
        f.path(f"M{x} 9 V436", "#d4e0e3", width=1.4)
        f.text(x, 464, f"{tick}%", 18, MUTED)

    for i, model in enumerate(models):
        y = 44 + i*62
        f.svg.append(f'<g id="{model}">')
        f.text(14, y-2, MODELS[model], 20, weight=600, align="start")
        xs = [position(scores[model, b]) for b in BUDGETS]
        f.path(f"M{min(xs)} {y} H{max(xs)}", "#b6cace", width=2.5)
        for x, b in zip(xs, BUDGETS):
            value = scores[model, b]
            f.rect(round(x-28, 2), y-33, 56, 23, WHITE)
            f.text(x, y-15, f"{value:.2f}", 19, weight=700 if value == best[b] else 400)
            marker(x, y, b)
        f.svg.append("</g>")

    # The lower three rows end before 40%, leaving room for an inset key.
    f.rect(728, 253, 192, 171, WHITE)
    for i, b in enumerate(BUDGETS):
        y = 275 + i*42
        marker(746, y, b)
        label = "All training clips" if b == "all" else f"{int(b):,} clips"
        f.text(765, y+6, label, 19, weight=500, align="start")
    return "\n".join([*f.svg, "</svg>", ""])


def by_site(frames):
    with (RESULTS/"summary.csv").open(encoding="utf8") as f:
        values = {r["model"]: r for r in csv.DictReader(f) if r["budget"] == "600"}
    f = Figure(1160, 638)
    f.text(26, 49, "Held-out site", 27, INK, 700, "start")
    f.text(26, 102, "Wing flapping", 22, GREEN, 600, "start")
    f.text(26, 133, "One example", 20, MUTED, 400, "start")
    f.text(26, 160, "from each site", 20, MUTED, 400, "start")
    f.text(26, 220, "Test clips", 20, MUTED, 500, "start")
    f.rect(25, 238, 1109, 1.5, LINE)
    f.text(26, 274, "Macro-F1 (%)", 24, INK, 700, "start")
    f.text(283, 274, "600 labeled training clips", 22, MUTED, 500, "start")
    ordered = sorted(values, key=lambda n: -float(values[n]["macro_f1_pct"]))
    for k, model in enumerate(ordered):
        y = 290+47*k
        f.text(26, y+29, MODELS[model], 22, INK, 600, "start")
    for j, (site, (idx, frame)) in enumerate(zip(SITES, [(15182, 8), (14980, 2), (15012, 6), (437, 0)])):
        x = 282 + j*214
        f.text(x+104, 38, site, 24, INK, 700)
        f.photo(x+36, 51, 136, frames[idx, frame])
        f.text(x+104, 220, f"{SIZES[site]:,}", 20, MUTED)
        best = max(float(r[site]) for r in values.values())
        for k, model in enumerate(ordered):
            v = float(values[model][site])
            y = 290+47*k
            f.rect(x, y, 208, 42, GREEN if v == best else (MINT if k % 2 == 0 else "#f5f8f8"))
            f.text(x+104, y+29, f"{v:.2f}", 22, WHITE if v == best else INK, 700 if v == best else 400)
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=WORK/"rgb.npy")
    parser.add_argument("--output", type=Path, default=WORK/"figures")
    parser.add_argument("--channel", help="Optionally use a browser channel such as msedge")
    parser.add_argument("--scores-only", action="store_true", help="Render Figure 2 without video frames")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with (RESULTS/"summary.csv").open(encoding="utf8") as f:
        scores = {(r["model"], r["budget"]): float(r["macro_f1_pct"]) for r in csv.DictReader(f)}
    (args.output/SCORE_FIGURE).write_text(comparison(scores), encoding="utf8", newline="\n")
    if args.scores_only:
        return

    import numpy as np
    from playwright.sync_api import sync_playwright

    frames = np.load(args.frames, mmap_mode="r", allow_pickle=False)
    require(len(frames) == CLIPS, "Wrong clip count")
    rows, _, _, _ = splits()
    for site, i in zip(SITES, (15182, 14980, 15012, 437)):
        require(rows[i]["group"] == site and rows[i]["behavior"] == "wing_flapping",
                "Wrong demonstration clip")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        workflow(frames).render(browser, args.output/"figure-1-workflow.png")
        by_site(frames).render(browser, args.output/"figure-3-held-out-sites.png")
        browser.close()


if __name__ == "__main__":
    main()
