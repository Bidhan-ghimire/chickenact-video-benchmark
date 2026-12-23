"""Rebuild the standalone README SVGs from published scores and the optional frame cache."""
import argparse
import base64
import csv
import io
from math import ceil
from pathlib import Path
from xml.sax.saxutils import escape

from protocol import (
    BUDGETS,
    CLIPS,
    MODELS,
    RESULTS,
    SITES,
    SIZES,
    TEMPORAL_MODELS,
    TEMPORAL_VIEWS,
    WORK,
    count,
    require,
    splits,
)

SCORE_FIGURE = "figure-2-model-comparison.svg"
SITE_FIGURE = "figure-3-held-out-sites.svg"
TEMPORAL_FIGURE = "figure-4-temporal-sensitivity.svg"
INK = "#122f35"
GREEN = "#006652"
MUTED = "#536e74"
LINE = "#c8d9dc"
MINT = "#e9f5ef"
WHITE = "#ffffff"


class Figure:
    def __init__(self, width, height, title):
        self.svg = [(f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
                    'xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI,Arial,sans-serif" '
                    'style="display:block;font-variant-numeric:tabular-nums">')]
        self.rect(0, 0, width, height, WHITE)
        self.svg.append(f"<title>{escape(title)}</title>")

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

    def to_svg(self):
        return "\n".join([*self.svg, "</svg>", ""])


def workflow(frames):
    f = Figure(1240, 354, "Workflow for comparing seven video foundation models on ChickenAct")
    for j, (x, end, name) in enumerate([(17, 426, "Sample a video"), (481, 794, "Classify the clip"),
                                        (858, 1223, "Compare seven models")], 1):
        f.text(x, 40, f"0{j}", 23, GREEN, 500, "start")
        f.text(x+40, 40, name, 27, INK, 700, "start")
        f.rect(x, 59, end-x, 1.5, LINE)
    f.text(221, 111, "16 evenly spaced frames per clip", 23)
    for i, j in enumerate((0, 9, 15)):
        x = 17 + 139*i
        f.photo(x, 135, 131, frames[15182, j])
        f.text(x+65.5, 299, f"Frame {j+1}", 22, MUTED)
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
    return f.to_svg()


def comparison(scores):
    """Build the standalone Figure 2 SVG from the 28 mean macro-F1 scores."""
    require(set(scores) == {(m, b) for m in MODELS for b in BUDGETS}, "Incomplete plot data")
    models = sorted(MODELS, key=lambda m: -scores[m, "600"])
    best = {b: max(scores[m, b] for m in models) for b in BUDGETS}
    f = Figure(960, 480, "Mean macro-F1 across four held-out sites by model and training set size")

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
    return f.to_svg()


def by_site(frames):
    with (RESULTS/"summary.csv").open(encoding="utf8") as f:
        values = {r["model"]: r for r in csv.DictReader(f) if r["budget"] == "all"}
    require(values.keys() == MODELS.keys(), "Missing full-training results for Figure 3")
    f = Figure(1160, 672, "Macro-F1 by held-out site using all labeled clips from the other three sites")
    f.text(26, 49, "Held-out site", 27, INK, 700, "start")
    f.text(26, 102, "Wing flapping", 22, GREEN, 600, "start")
    f.text(26, 133, "One example", 22, MUTED, 400, "start")
    f.text(26, 160, "from each site", 22, MUTED, 400, "start")
    f.text(26, 220, "Training clips", 22, MUTED, 500, "start")
    f.text(26, 254, "Test clips", 22, MUTED, 500, "start")
    f.rect(25, 272, 1109, 1.5, LINE)
    f.text(26, 308, "Macro-F1 (%)", 24, INK, 700, "start")
    f.text(283, 308, "Trained on all labeled clips from the other three sites", 22, MUTED, 500, "start")
    ordered = sorted(values, key=lambda n: -float(values[n]["macro_f1_pct"]))
    f.svg.append('<g id="models">')
    for k, model in enumerate(ordered):
        y = 324+47*k
        f.text(26, y+29, MODELS[model], 22, INK, 600, "start")
    f.svg.append("</g>")
    for j, (site, (idx, frame)) in enumerate(zip(SITES, [(15182, 8), (14980, 2), (15012, 6), (437, 0)])):
        f.svg.append(f'<g id="{site}">')
        x = 282 + j*214
        f.text(x+104, 38, site, 24, INK, 700)
        f.photo(x+36, 51, 136, frames[idx, frame])
        f.text(x+104, 220, f"{count(site, 'all'):,}", 22, MUTED)
        f.text(x+104, 254, f"{SIZES[site]:,}", 22, MUTED)
        best = max(float(r[site]) for r in values.values())
        for k, model in enumerate(ordered):
            v = float(values[model][site])
            y = 324+47*k
            f.rect(x, y, 208, 42, GREEN if v == best else (MINT if k % 2 == 0 else "#f5f8f8"))
            f.text(x+104, y+29, f"{v:.2f}", 22, WHITE if v == best else INK, 700 if v == best else 400)
        f.svg.append("</g>")
    return f.to_svg()


def temporal_comparison(records):
    """Use the same zero-based scale for the four-site mean and the F03 follow-up."""
    scores = {(r["model"], r["view"]): r for r in records}
    require(set(scores) == {(n, v) for n in TEMPORAL_MODELS for v in TEMPORAL_VIEWS},
            "Incomplete temporal comparison")
    colors = {"vjepa-l": "#315e9e", "vjepa21-b": GREEN, "videomaev2-b": "#bd511e"}
    inputs = {"original": "Original video", "shuffled": "Shuffled frames",
              "repeated": "Repeated frame", "grayscale": "Grayscale"}
    panels = [(202, "mean_macro_f1_pct", "Four-site mean"), (644, "F03", "F03")]
    maximum = max(float(row[field]) for row in scores.values() for _, field, _ in panels)
    limit = 10 * ceil(maximum/10)
    width = 336
    f = Figure(1060, 544, "Macro-F1 (%) on original and altered videos across four sites and at F03")
    f.text(14, 33, "Macro-F1 (%)", 22, INK, 700, "start")
    for x, model in zip((245, 496, 782), TEMPORAL_MODELS):
        f.rect(x, 17, 25, 16, colors[model])
        f.text(x+36, 33, MODELS[model], 21, INK, 600, "start")
    f.rect(14, 53, 1030, 1.5, LINE)
    for i, view in enumerate(TEMPORAL_VIEWS):
        y = 106 + 102*i
        f.text(14, y+44, inputs[view], 21, INK, 600, "start")
        if i:
            f.rect(14, y-14, 1030, 1, LINE)
    for x, field, title in panels:
        f.svg.append(f'<g id="{field}">')
        f.text(x+width/2, 85, title, 23, INK, 700)
        for tick in range(0, limit+1, 10):
            t = x + round(width*tick/limit, 2)
            f.path(f"M{t} 98 V498", "#abc0c5" if tick == 0 else "#e0e9eb", width=1.5)
            f.text(t, 526, str(tick), 18, MUTED)
        for i, view in enumerate(TEMPORAL_VIEWS):
            for j, model in enumerate(TEMPORAL_MODELS):
                y = 106 + 102*i + 28*j
                value = float(scores[model, view][field])
                length = round(width*value/limit, 2)
                f.rect(x, y, length, 18, colors[model])
                f.rect(x+length+4, y-3, 58, 24, WHITE)
                f.text(x+length+8, y+16, f"{value:.2f}", 19, INK, 500, "start")
        f.svg.append("</g>")
    return f.to_svg()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=WORK/"rgb.npy")
    parser.add_argument("--output", type=Path, default=WORK/"figures")
    parser.add_argument("--scores-only", action="store_true", help="Render Figures 2 and 4 without video frames")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with (RESULTS/"summary.csv").open(encoding="utf8") as f:
        scores = {(r["model"], r["budget"]): float(r["macro_f1_pct"]) for r in csv.DictReader(f)}
    (args.output/SCORE_FIGURE).write_text(comparison(scores), encoding="utf8", newline="\n")
    with (RESULTS/"temporal"/"summary.csv").open(encoding="utf8") as f:
        temporal = temporal_comparison(csv.DictReader(f))
    (args.output/TEMPORAL_FIGURE).write_text(temporal, encoding="utf8", newline="\n")
    if args.scores_only:
        return

    import numpy as np

    frames = np.load(args.frames, mmap_mode="r", allow_pickle=False)
    require(len(frames) == CLIPS, "Wrong clip count")
    rows, _, _, _ = splits()
    for site, i in zip(SITES, (15182, 14980, 15012, 437)):
        require(rows[i]["group"] == site and rows[i]["behavior"] == "wing_flapping",
                "Wrong demonstration clip")
    (args.output/"figure-1-workflow.svg").write_text(workflow(frames), encoding="utf8", newline="\n")
    (args.output/SITE_FIGURE).write_text(by_site(frames), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
