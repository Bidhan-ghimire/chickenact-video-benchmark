"""Rebuild the two README figures from the frame cache and published predictions."""
import argparse
import base64
import csv
import gzip
import io
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from protocol import CLIPS, HERE, MODELS, RESULTS, SITES, SIZES, WORK, require, splits

INK = "#122f35"
GREEN = "#006652"
BLUE = "#245ba3"
MUTED = "#536e74"
LINE = "#c8d9dc"
MINT = "#e9f5ef"
SKY = "#edf3fa"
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


def example(model):
    with gzip.open(RESULTS/"predictions"/(model+".csv.gz"), "rt", encoding="utf8") as f:
        raw = next(r["pred_600"] for r in csv.DictReader(f)
                   if r["draw"] == "234" and r["clip_id"] == "15182")
    return raw.replace("_", " ").capitalize()


def workflow(frames):
    f = Figure(1240, 354)
    for j, (x, end, name) in enumerate([(17, 426, "Sample a video"), (481, 794, "Classify the clip"),
                                        (858, 1223, "Compare predictions")], 1):
        f.text(x, 40, f"0{j}", 23, GREEN, 500, "start")
        f.text(x+40, 40, name, 27, INK, 700, "start")
        f.rect(x, 59, end-x, 1.5, LINE)
    f.text(221, 99, "16 frames from one JARTU clip", 21)
    for i, j in enumerate((0, 9, 15)):
        x = 17 + 139*i
        f.photo(x, 118, 131, frames[15182, j])
        f.text(x+65.5, 274, f"Frame {j+1}", 18, MUTED)
    f.text(199, 322, "True label", 20, MUTED, 400, "end")
    f.text(214, 322, "Wing flapping", 22, INK, 700, "start")
    f.path("M434 153 H462")
    f.path("M461 146 L473 153 L461 160 Z", fill=MUTED, width=0)
    f.rect(481, 91, 313, 88, INK)
    f.text(637.5, 126, "Frozen video encoder", 23, WHITE, 700)
    f.text(637.5, 155, "Mean of patch features", 19, WHITE)
    f.path("M638 179 V219")
    f.path("M631 218 L638 231 L645 218 Z", fill=MUTED, width=0)
    f.rect(481, 232, 313, 96, MINT)
    f.text(637.5, 269, "Linear classifier", 24, GREEN, 700)
    f.text(637.5, 302, "600 labeled training clips", 20)
    f.path("M794 278 H840")
    f.path("M818 278 V151 Q818 138 831 138 H840")
    for y in (138, 278):
        f.path(f"M839 {y-7} l12 7 l-12 7 Z", fill=MUTED, width=0)
    for y, model, tint, color in [(91, "vjepa-l", MINT, GREEN), (232, "vjepa21-b", SKY, BLUE)]:
        f.rect(858, y, 365, 96, tint)
        f.text(1040, y+34, MODELS[model], 20, INK, 500)
        f.text(1040, y+74, example(model), 28, color, 700)
    return f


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
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    frames = np.load(args.frames, mmap_mode="r", allow_pickle=False)
    require(len(frames) == CLIPS, "Wrong clip count")
    rows, _, _, _ = splits()
    for site, i in zip(SITES, (15182, 14980, 15012, 437)):
        require(rows[i]["group"] == site and rows[i]["behavior"] == "wing_flapping",
                "Wrong demonstration clip")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        workflow(frames).render(browser, args.output/"figure-1-workflow.png")
        by_site(frames).render(browser, args.output/"figure-2-held-out-sites.png")
        browser.close()


if __name__ == "__main__":
    main()
