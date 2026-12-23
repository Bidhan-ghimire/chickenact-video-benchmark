"""Recompute the study scores and verify Figures 2–4 against the saved predictions."""
import argparse
import csv
import gzip
import io
from pathlib import Path
from statistics import mean, stdev
from xml.etree import ElementTree

from protocol import (
    BUDGETS,
    CLIPS,
    HERE,
    MODELS,
    RESULTS,
    SEEDS,
    SITES,
    SIZES,
    TEMPORAL_MODELS,
    TEMPORAL_VIEWS,
    count,
    require,
    splits,
)

from figures import (
    SCORE_FIGURE,
    SITE_FIGURE,
    TEMPORAL_FIGURE,
    comparison,
    temporal_comparison,
)


def matrices(directory, model, rows, labels):
    k = len(labels)
    index = {label: j for j, label in enumerate(labels)}
    out = {(g, s, b): [[0]*k for _ in labels] for g in SITES for s in SEEDS for b in BUDGETS}
    seen = set()
    same_all = {}
    path = directory / "predictions" / f"{model}.csv.gz"
    with gzip.open(path, mode="rt", encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            i, seed = int(r["clip_id"]), int(r["draw"])
            require(0 <= i < CLIPS and seed in SEEDS and (i, seed) not in seen,
                    f"Invalid or repeated test prediction in {model}")
            seen.add((i, seed))
            group, truth = rows[i]["group"], index[rows[i]["behavior"]]
            require(same_all.setdefault(i, r["pred_all"]) == r["pred_all"],
                    "Full-budget order changed a prediction")
            for budget in BUDGETS:
                guess = index[r["pred_"+budget]]
                out[group, seed, budget][truth][guess] += 1
    require(len(seen) == CLIPS*len(SEEDS), f"Incomplete predictions for {model}")
    return out


def metrics(cm):
    support = [sum(r) for r in cm]
    predicted = [sum(c) for c in zip(*cm)]
    hit = [cm[i][i] for i in range(len(cm))]
    f1 = [200*h/(n+p) if n else None for h, n, p in zip(hit, support, predicted)]
    recall = [100*h/n if n else None for h, n in zip(hit, support)]
    return {"accuracy": 100*sum(hit)/sum(support), "macro": mean(v for v in f1 if v is not None),
                "support": support, "f1": f1, "recall": recall}


def score(directory):
    rows, labels, tests, draws = splits()
    summary = [["model", "budget", "macro_f1_pct", *SITES, "worst_site_pct", "pooled_f1_pct",
                "mean_accuracy_pct", "draw_sd_pp", "common14_f1_pct"]]
    details = [["model", "budget", "group", "draw", "n_train", "n_test", "train_classes",
                "macro_f1_pct", "accuracy_pct"]]
    classes = [["model", "budget", "group", "behavior", "test_clips", "f1_pct", "recall_pct"]]
    observed = {}
    train_classes = {(g, seed, b): len({rows[i]["behavior"] for i in a[:count(g, b)]})
                     for (g, seed), a in draws.items() for b in BUDGETS}
    for name in MODELS:
        cms = matrices(directory, name, rows, labels)
        for budget in BUDGETS:
            sites, by_draw, accuracy, pooled, shared = {}, [], [], [], []
            for seed in SEEDS:
                total = [[0]*len(labels) for _ in labels]
                values = []
                for g in SITES:
                    cm = cms[g, seed, budget]
                    m = metrics(cm)
                    require(sum(m["support"]) == len(tests[g]), "Wrong held-out population")
                    require({labels[i] for i, n in enumerate(m["support"]) if not n}
                            == ({"feeding"} if g == "F02" else set()), "Unexpected class support")
                    for i, row in enumerate(cm):
                        for j, n in enumerate(row):
                            total[i][j] += n
                    sites[g, seed] = m
                    values.append(m["macro"])
                    accuracy.append(m["accuracy"])
                    shared.append(mean(f for l, f in zip(labels, m["f1"]) if l != "feeding"))
                    details.append([name, budget, g, seed, count(g, budget), len(tests[g]),
                                    train_classes[g, seed, budget], m["macro"], m["accuracy"]])
                pooled.append(metrics(total)["macro"])
                by_draw.append(mean(values))
            site_scores = []
            for g in SITES:
                site_scores.append(mean(sites[g, s]["macro"] for s in SEEDS))
                for i, label in enumerate(labels):
                    n = sites[g, SEEDS[0]]["support"][i]
                    scores = [mean(sites[g, s][metric][i] for s in SEEDS) if n else None
                              for metric in ("f1", "recall")]
                    classes.append([name, budget, g, label, n, *scores])
            result = mean(site_scores)
            observed[name, budget] = result
            summary.append([name, budget, result, *site_scores, min(site_scores), mean(pooled),
                            mean(accuracy), stdev(by_draw) if budget != "all" else None, mean(shared)])
    return {"summary.csv": summary, "by_draw.csv": details, "behaviors.csv": classes}, observed


def temporal_scores():
    """Pair altered predictions with the original full-budget predictions by clip ID."""
    rows, labels, _, _ = splits()
    index = {label: i for i, label in enumerate(labels)}
    summary = [["model", "view", "mean_macro_f1_pct", "change_pp", *SITES]]
    behaviors = [["model", "site", "view", "behavior", "examples", "f1_pct", "change_pp", "recall_pct"]]
    for model in TEMPORAL_MODELS:
        cms = {(g, v): [[0]*len(labels) for _ in labels] for g in SITES for v in TEMPORAL_VIEWS}
        originals = {}
        with gzip.open(RESULTS/"temporal"/f"{model}.csv.gz", "rt", encoding="utf8") as f:
            for r in csv.DictReader(f):
                i = int(r["clip_id"])
                require(0 <= i < CLIPS and i not in originals, f"Invalid temporal clip ID for {model}")
                site, label = rows[i]["group"], rows[i]["behavior"]
                require((r["site"], r["behavior"]) == (site, label), "Temporal split or label mismatch")
                originals[i] = r["original"]
                for v in TEMPORAL_VIEWS:
                    cms[site, v][index[label]][index[r[v]]] += 1
        require(len(originals) == CLIPS, f"Missing temporal predictions for {model}")
        with gzip.open(RESULTS/"predictions"/f"{model}.csv.gz", "rt", encoding="utf8") as f:
            for r in csv.DictReader(f):
                require(originals[int(r["clip_id"])] == r["pred_all"], f"Original prediction changed for {model}")
        scores = {key: metrics(cm) for key, cm in cms.items()}
        reference = mean(scores[g, "original"]["macro"] for g in SITES)
        for v in TEMPORAL_VIEWS:
            values = [scores[g, v]["macro"] for g in SITES]
            summary.append([model, v, mean(values), mean(values)-reference, *values])
        for g in SITES:
            for v in TEMPORAL_VIEWS:
                s = scores[g, v]
                for i, label in enumerate(labels):
                    f1 = s["f1"][i]
                    delta = f1-scores[g, "original"]["f1"][i] if f1 is not None else None
                    behaviors.append([model, g, v, label, s["support"][i], f1, delta, s["recall"][i]])
    return {"summary.csv": summary, "behaviors.csv": behaviors}


def render_csv(rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for row in rows:
        w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in row])
    return buf.getvalue()


def table(scores):
    maximum = {b: max(scores[n, b] for n in MODELS) for b in BUDGETS}
    lines = ["| Model | " + " | ".join(BUDGETS) + " |", "| --- |" + " ---: |"*len(BUDGETS)]
    for n in sorted(MODELS, key=lambda n: -scores[n, "600"]):
        cells = [MODELS[n]]
        for b in BUDGETS:
            x = scores[n, b]
            label = f"{x:.2f}%"
            cells.append(f"**{label}**" if x == maximum[b] else label)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def verify_site_figure(path, summary):
    """Check the published site columns without requiring the original video frames."""
    fields, *rows = summary
    full = {row[0]: dict(zip(fields, row)) for row in rows if row[1] == "all"}
    ordered = sorted(MODELS, key=lambda m: -full[m]["macro_f1_pct"])
    svg = ElementTree.parse(path)
    ns = {"s": "http://www.w3.org/2000/svg"}
    labels = svg.findall("s:g[@id='models']/s:text", ns)
    require([t.text for t in labels] == [MODELS[m] for m in ordered], "Wrong model order in Figure 3")
    for site in SITES:
        column = svg.findall(f"s:g[@id='{site}']/s:text", ns)
        scores = [full[m][site] for m in ordered]
        expected = [site, f"{count(site, 'all'):,}", f"{SIZES[site]:,}"] + [f"{v:.2f}" for v in scores]
        require([t.text for t in column] == expected, f"Wrong counts or scores for {site} in Figure 3")
        require([t.get("font-weight") == "700" for t in column[3:]] == [v == max(scores) for v in scores],
                f"Wrong leading model for {site} in Figure 3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path,
                        help="Score a fresh prediction directory and show differences from Figure 2.")
    args = parser.parse_args()
    files, baseline = score(RESULTS)
    for name, content in files.items():
        require(render_csv(content) == (RESULTS/name).read_text(encoding="utf8"), f"Mismatch in {name}")
    original = (HERE.parent/"README.md").read_text(encoding="utf8")
    image = Path("figures") / SCORE_FIGURE
    require(f"]({image.as_posix()})" in original, "README is missing the dot plot")
    # Use summary.csv precision to reproduce the exact SVG, including marker positions.
    plotted = {key: round(value, 6) for key, value in baseline.items()}
    require((HERE.parent/image).read_text(encoding="utf8") == comparison(plotted),
            "Figure 2 does not match the saved predictions")
    require(f"](figures/{SITE_FIGURE})" in original, "README is missing the site comparison")
    verify_site_figure(HERE.parent/"figures"/SITE_FIGURE, files["summary.csv"])
    temporal = temporal_scores()
    for name, content in temporal.items():
        require(render_csv(content) == (RESULTS/"temporal"/name).read_text(encoding="utf8"),
                f"Mismatch in temporal/{name}")
    inputs = csv.DictReader(io.StringIO(render_csv(temporal["summary.csv"])))
    require(f"](figures/{TEMPORAL_FIGURE})" in original, "README is missing the temporal comparison")
    require((HERE.parent/"figures"/TEMPORAL_FIGURE).read_text(encoding="utf8") == temporal_comparison(inputs),
            "Figure 4 does not match the saved predictions")
    print(table(baseline))
    print(f"Verified {len(files['by_draw.csv'])-1} fits, {len(baseline)} mean scores, "
          f"{len(MODELS)*len(SITES)} full-training site scores and all behavior scores.")
    print(f"Verified Figure 4 and {CLIPS*len(TEMPORAL_MODELS):,} sets of paired video predictions.")
    if args.compare:
        directory = args.compare.resolve()
        require(directory != RESULTS.resolve(), "Use a separate directory for new predictions")
        new_files, reproduced = score(directory)
        for name, content in new_files.items():
            (directory/name).write_text(render_csv(content), encoding="utf8", newline="\n")
        print("Reproduced minus published macro-F1 in percentage points")
        for model in MODELS:
            print(model, {b: round(reproduced[model, b]-baseline[model, b], 6) for b in BUDGETS})
        print("Matching Figure 2 after rounding:", table(baseline) == table(reproduced))


if __name__ == "__main__":
    main()
