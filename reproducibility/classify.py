"""Fit each CPU ridge classifier twice and export clip predictions in a separate directory."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "4"

import numpy as np

from protocol import (BUDGETS, CLIPS, MODELS, RESULTS, SEEDS, SITES, WORK, RGB_SHA,
                      count, digest as file_digest, require, splits)

ALPHA = 1.0


def unit(x, center):
    z = np.asarray(x, dtype=np.float64) - center
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def fit(x, truth, classes, alpha=ALPHA):
    """Minimize squared error summed over clips + alpha times the squared Frobenius norm."""
    x = np.asarray(x, dtype=np.float64)
    center = x.mean(0)
    z = unit(x, center)
    y = np.eye(classes, dtype=np.float64)[truth]
    z_mean, prior = z.mean(0), y.mean(0)
    z -= z_mean
    y -= prior
    dual = len(z) < z.shape[1]
    gram = z @ z.T if dual else z.T @ z
    gram.flat[::len(gram)+1] += alpha
    w = z.T @ np.linalg.solve(gram, y) if dual else np.linalg.solve(gram, z.T @ y)
    bias = prior - z_mean @ w
    residual = z @ w - y
    objective = np.square(residual).sum() + alpha*np.square(w).sum()
    require(np.isfinite(objective), "Nonfinite classifier")
    return center, w, bias, float(objective)


def predict(state, x):
    center, w, bias, _ = state
    logits = unit(x, center) @ w + bias
    require(np.isfinite(logits).all(), "Invalid logits")
    return logits.argmax(axis=1)


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def paired(x, y, train, test, classes):
    first = fit(x[train], y[train], classes)
    pred = predict(first, x[test])
    again = fit(x[train], y[train], classes)
    require(first[-1] == again[-1] and digest(first[:3]) == digest(again[:3])
            and np.array_equal(pred, predict(again, x[test])), "CPU repeat differed")
    return pred, first[-1], digest(first[:3])


def run(name, features, output, rows, labels, tests, draws):
    path = features / f"{name}.npy"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    require(meta["name"] == name and file_digest(path) == meta["sha256"], "Feature file changed")
    if "inputs" in meta:
        # Archived study cache, verified against the exact published vectors.
        with (RESULTS/"compute.csv").open(encoding="utf8") as f:
            expected = {r["model"]: r["vectors_sha256"] for r in csv.DictReader(f)}
        require(meta["sha256"] == expected[name], "Unexpected archive")
    else:
        require(meta["rgb"] == RGB_SHA and meta["repeat"]["passed"], "Unverified input features")
    x = np.load(path, allow_pickle=False)
    require(x.dtype == np.float32 and x.shape == (CLIPS, 1024 if name in {"vjepa-l", "vjepa2-l"} else 768)
            and np.isfinite(x).all(), "Invalid clip vectors")
    y = np.array([labels.index(r["behavior"]) for r in rows])
    records = []
    target = output/"predictions"/f"{name}.csv.gz"
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f, gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as z, \
            io.TextIOWrapper(z, encoding="utf8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["clip_id", "draw", *["pred_"+b for b in BUDGETS]])
        for group in SITES:
            test = np.asarray(tests[group])
            for seed in SEEDS:
                predictions = []
                for b in BUDGETS:
                    n = count(group, b)
                    train = np.array(draws[group, seed][:n])
                    pred, loss, state = paired(x, y, train, test, len(labels))
                    predictions.append(pred)
                    records.append(dict(group=group, draw=seed, budget=b, loss=loss, weights=state))
                w.writerows([i, seed, *[labels[a[j]] for a in predictions]] for j, i in enumerate(test))
    tmp.replace(target)
    (output/f"{name}-checks.json").write_text(json.dumps(records, indent=2), encoding="utf8")
    print(f"{name} passed {len(records)} exact repeat checks", flush=True)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--features", type=Path, default=WORK/"features")
    cmd.add_argument("--output", type=Path, default=WORK/"results")
    cmd.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = cmd.parse_args()
    require(args.output.resolve() != RESULTS.resolve(), "Use a separate output directory")
    (args.output/"predictions").mkdir(parents=True, exist_ok=True)
    data = splits()
    for name in args.models:
        run(name, args.features, args.output, *data)


if __name__ == "__main__":
    main()
