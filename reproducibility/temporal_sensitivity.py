"""Fixed-classifier tests on held-out ChickenAct videos. No weight updates on altered views."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import classify  # fixes BLAS threads before numpy
import numpy as np
from check_results import metrics
from protocol import (
    CLIPS,
    MODELS,
    RESULTS,
    RGB_SHA,
    RGB_SHAPE,
    SEEDS,
    SITES,
    SIZES,
    WORK,
    digest,
    require,
    splits,
)

NAMES = ("videomaev2-b", "vjepa21-b", "vjepa-l")
VIEWS = ("repeated", "shuffled", "grayscale")
STILL = 7  # zero-based eighth of sixteen original samples
CLOCK = time.perf_counter


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def log(out, step, **info):
    event = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), step=step, **info)
    write_json(out / "status.json", event)
    print(json.dumps(event, allow_nan=False), flush=True)


def save_array(path, data):
    tmp = path.with_suffix(".partial.npy")
    np.save(tmp, data, allow_pickle=False)
    tmp.replace(path)


def write_rows(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    tmp.replace(path)


def npy_frames(path):
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        raw.dtype == np.uint8 and raw.shape == (CLIPS, *RGB_SHAPE) and raw.flags.c_contiguous,
        "Invalid cached RGB frames",
    )
    return raw


def original_predictions(name, labels):
    ref = np.full((len(SEEDS), CLIPS), -1, dtype=np.int16)
    with gzip.open(RESULTS / "predictions" / (name + ".csv.gz"), "rt", encoding="utf8") as fh:
        for row in csv.DictReader(fh):
            k, i = SEEDS.index(int(row["draw"])), int(row["clip_id"])
            require(0 <= i < CLIPS and ref[k, i] == -1, "Invalid or repeated prediction")
            ref[k, i] = labels.index(row["pred_all"])
    require((ref >= 0).all() and (ref == ref[0]).all(), "Full-training predictions differ by order")
    return ref[0]


def prepare(args):
    from download import check_weights
    from download import prepare as sources

    out = args.out
    log(out, "verifying_inputs")
    rows, labels, tests, draws = splits()
    y = np.array([labels.index(r["behavior"]) for r in rows])
    with (RESULTS / "compute.csv").open(encoding="utf8") as f:
        expected = {r["model"]: r["vectors_sha256"] for r in csv.DictReader(f)}
    for key in ("jepa", "vm", "vj"):
        sources(key)
    rng = np.random.default_rng(234)
    order = np.stack([rng.permutation(16) for _ in range(CLIPS)]).astype(np.int64)
    require(
        (np.sort(order, axis=1) == np.arange(16)).all() and (order != np.arange(16)).any(1).all(),
        "Invalid temporal shuffle",
    )
    save_array(out / "shuffle.npy", order)
    meta = {
        "views": VIEWS,
        "clips": CLIPS,
        "sites": SIZES,
        "labels": labels,
        "seed": 234,
        "shuffle_sha": digest(out / "shuffle.npy"),
        "repeat_zero_based": STILL,
        "gray": "round_half_up((299R+587G+114B)/1000) replicated into RGB",
        "fit": "Original full training clips only, first published order. No per-view fitting.",
        "models": {},
    }
    for name in NAMES:
        check_weights(name, args.weights[name])
        path = args.cache / f"{name}.npy"
        require(digest(path) == expected[name], "Published vector digest mismatch for " + name)
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        ref = original_predictions(name, labels)
        states, checks = {}, {}
        for site in SITES:
            ids = np.asarray(tests[site])
            train = np.asarray(draws[site, SEEDS[0]])
            require(
                not np.intersect1d(train, ids).size and len(train) + len(ids) == CLIPS,
                "Training and test split mismatch",
            )
            start = CLOCK()
            a = classify.fit(x[train], y[train], len(labels))
            p = classify.predict(a, x[ids])
            first_s = CLOCK() - start
            start = CLOCK()
            b = classify.fit(x[train], y[train], len(labels))
            q = classify.predict(b, x[ids])
            repeat_s = CLOCK() - start
            h = classify.digest(a[:3])
            require(
                a[-1] == b[-1]
                and h == classify.digest(b[:3])
                and np.array_equal(p, q)
                and np.array_equal(p, ref[ids]),
                f"Classifier or baseline mismatch {name}/{site}",
            )
            old = WORK / "results" / (name + "-checks.json")
            if old.is_file():
                published = next(
                    item
                    for item in json.loads(old.read_text())
                    if item["group"] == site and item["draw"] == SEEDS[0] and item["budget"] == "all"
                )
                require(h == published["weights"] and a[3] == published["loss"], "Archived fit mismatch")
            for field, tensor in zip(("center", "w", "bias"), a):
                states[site + "_" + field] = tensor
            checks[site] = {
                "train": len(train),
                "test": len(ids),
                "fit_and_predict_s": first_s,
                "repeat_s": repeat_s,
                "objective": a[3],
                "weights": h,
                "repeats_exact": True,
                "original_exact": True,
                "all_orders_identical": True,
            }
        folder = out / name
        folder.mkdir(exist_ok=True)
        np.savez(folder / "heads.npz", **states)
        save_array(folder / "original_predictions.npy", ref)
        meta["models"][name] = {
            "input_sha": expected[name],
            "heads_sha": digest(folder / "heads.npz"),
            "predictions_sha": digest(folder / "original_predictions.npy"),
            "checks": checks,
        }
        log(out, "baseline_verified", model=name, clips=CLIPS, heads=len(checks))
    path = args.frames
    frames = npy_frames(path)
    sha = hashlib.sha256()
    start = CLOCK()
    with path.open("rb") as f:
        f.seek(frames.offset)
        while block := f.read(8 * 1024 * 1024):
            sha.update(block)
    require(sha.hexdigest() == RGB_SHA, "RGB fingerprint differs from published video inputs")
    meta.update(
        rgb_sha=RGB_SHA,
        rgb_hash_s=CLOCK() - start,
        rgb_mtime=path.stat().st_mtime_ns,
        rgb_bytes=path.stat().st_size,
    )
    write_json(out / "baseline.json", meta)
    log(out, "cpu_ready", rgb_hash_s=meta["rgb_hash_s"], heads=len(NAMES) * len(SITES))


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "evaluate", "report"])
    parser.add_argument("--cache", type=Path, help="Directory of pooled features (default: .work/features)")
    parser.add_argument(
        "--frames", type=Path, help="Verified rgb.npy (default: .work/rgb.npy or inside a custom cache)"
    )
    parser.add_argument("--weights", type=Path, default=WORK / "weights", help="Benchmark weights directory")
    parser.add_argument("--vitl", type=Path, help="Separate directory containing vitl16.pth.tar")
    parser.add_argument("--out", type=Path, default=WORK / "temporal_sensitivity")
    args = parser.parse_args()
    args.frames = args.frames or (args.cache or WORK) / "rgb.npy"
    args.cache = args.cache or WORK / "features"
    args.weights = {m: (args.vitl if m == "vjepa-l" and args.vitl else args.weights / m) for m in NAMES}
    require(not args.out.resolve().is_relative_to(RESULTS.resolve()), "Use a separate output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def change_view(raw, order, view):
    """Raw input is uint8 B,T,H,W,C. Only the held-out input changes."""
    if view == "original":
        return raw
    if view == "repeated":
        return raw[:, STILL : STILL + 1].expand_as(raw)
    if view == "shuffled":
        import torch

        return raw[torch.arange(len(raw), device=raw.device)[:, None], order]
    if view == "grayscale":
        import torch

        y = raw[..., 0].int() * 299 + raw[..., 1].int() * 587 + raw[..., 2].int() * 114 + 500
        return (y // 1000).to(torch.uint8).unsqueeze(-1).expand_as(raw)
    raise ValueError(view)


def gpu_capacity():
    import subprocess

    command = [
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    data = subprocess.check_output(
        command, text=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )
    return tuple(map(int, data.strip().split(",")))


def wait_for_capacity(out, name):
    start = CLOCK()
    good = 0
    while True:
        free, usage = gpu_capacity()
        # Avoid competing with a training run or filling WDDM shared memory.
        good = good + 1 if free >= 4608 and usage < 65 else 0
        if good >= 3:
            return CLOCK() - start
        log(
            out,
            "waiting_for_capacity",
            model=name,
            free_mib=free,
            utilization_pct=usage,
            waiting_s=round(CLOCK() - start, 1),
        )
        time.sleep(5 if good else 30)


def extract_views(args, name, baseline):
    import extract
    import torch
    from download import check_weights
    from extract import tensor_digest
    from models import build_video

    out = args.out
    folder = out / name
    check_weights(name, args.weights[name])
    require(
        digest(args.cache / (name + ".npy")) == baseline["models"][name]["input_sha"],
        "Original vectors changed",
    )
    ref = np.load(args.cache / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    require(digest(out / "shuffle.npy") == baseline["shuffle_sha"], "Shuffle changed")
    orders = np.load(out / "shuffle.npy", allow_pickle=False)
    path = args.frames
    require(
        path.stat().st_size == baseline["rgb_bytes"] and path.stat().st_mtime_ns == baseline["rgb_mtime"],
        "Cached frames changed since verification",
    )
    raw = npy_frames(path)
    extract.FRAMES = path
    torch.set_num_threads(4)
    torch.manual_seed(234)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 GPU required")
    torch.cuda.reset_peak_memory_stats()
    log(out, "preflight", model=name)
    start = CLOCK()
    model, features, (mean, std), side, batch, version = build_video(name, args.weights[name])
    require(side == 224, "Unexpected input resolution")
    model.eval().requires_grad_(False).cuda()
    mean, std = (torch.tensor(v, device="cuda").view(1, 1, 3, 1, 1) for v in (mean, std))
    order_cuda = torch.from_numpy(orders).cuda()
    weights = tensor_digest(model.state_dict().values())

    def run(x, i, view):
        z = change_view(x, order_cuda[i : i + len(x)], view)
        z = z.permute(0, 1, 4, 2, 3).contiguous().float().div_(255.0).sub_(mean).div_(std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = features(z)
        require(tokens.shape == (len(x), 1568, ref.shape[1]), "Patch tensor layout changed")
        tokens = tokens.to(torch.bfloat16)
        return tokens, tokens.mean(1, dtype=torch.float32)

    pre = {}
    frames = torch.from_numpy(np.array(raw[:batch])).cuda()
    for view in ("original", *VIEWS):
        times, checks = [], []
        for k in range(3):
            require(CLOCK() - start < 300, "Five-minute preflight limit")
            torch.cuda.synchronize()
            mark = CLOCK()
            tokens, z = run(frames, 0, view)
            torch.cuda.synchronize()
            elapsed = CLOCK() - mark
            require(torch.isfinite(z).all().item(), "Nonfinite preflight feature")
            if view == "original":
                require(
                    np.array_equal(z.cpu().numpy(), ref[:batch]),
                    f"{name} original did not reproduce the cached first batch",
                )
            if k:
                times.append(elapsed)
                checks.append(tensor_digest([tokens, z]))
            del tokens, z
        require(checks[0] == checks[1], f"Nonidentical {view} inference repeats")
        pre[view] = {"seconds": times, "sha": checks[0]}
    require(len({info["sha"] for info in pre.values()}) == len(pre), "One or more interventions are identical")
    # Test unaltered real batches covering all four held-out sites.
    _, _, tests, _ = splits()
    pre_sites = {}
    for site in SITES:
        i = (tests[site][0] // batch) * batch
        x = torch.from_numpy(np.array(raw[i : i + batch])).cuda()
        a, z = run(x, i, "original")
        require(np.array_equal(z.cpu().numpy(), ref[i : i + len(x)]), "Reference mismatch for " + site)
        pre_sites[site] = i
        del x, a, z
    require(tensor_digest(model.state_dict().values()) == weights, "Encoder changed during preflight")
    pre_seconds = CLOCK() - start
    require(pre_seconds <= 300, "Exceeded preflight budget")
    profile = {
        "model": name,
        "library": version,
        "batch": batch,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "weights": weights,
        "preflight": pre,
        "original_reference_batches": pre_sites,
        "preflight_s": pre_seconds,
        "preflight_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "clips": CLIPS,
        "decode_s": 0,
        "epoch_gap_s": None,
        "passes": 1,
    }
    write_json(folder / "preflight.json", profile)
    log(out, "passed_preflight", model=name, preflight_s=round(pre_seconds, 2), batch=batch)
    del frames
    torch.cuda.reset_peak_memory_stats()
    vectors = {view: np.empty(ref.shape, dtype=np.float32) for view in VIEWS}
    gpu_s = {view: 0.0 for view in VIEWS}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2 + len(VIEWS))]
    hasher = hashlib.sha256()
    io = wait = copying = hashing = upload = 0.0
    count = 0
    start = CLOCK()
    stream = extract.read_batches(raw.offset, CLIPS, batch)
    try:
        while count < CLIPS:
            mark = CLOCK()
            i, src, read_s = next(stream)
            wait += CLOCK() - mark
            io += read_s
            require(count == i, "Unexpected clip order")
            events[0].record()
            x = torch.from_numpy(src).cuda()
            events[1].record()
            batch_vectors = {}
            for j, view in enumerate(VIEWS):
                tokens, z = run(x, i, view)
                events[2 + j].record()
                if i == 0:
                    require(tensor_digest([tokens, z]) == pre[view]["sha"], "First production batch mismatch")
                batch_vectors[view] = z
                del tokens, z
            mark = CLOCK()
            hasher.update(src)
            hashing += CLOCK() - mark
            events[-1].synchronize()
            upload += events[0].elapsed_time(events[1]) / 1000
            mark = CLOCK()
            for j, view in enumerate(VIEWS):
                gpu_s[view] += events[j + 1].elapsed_time(events[j + 2]) / 1000
                vectors[view][i : i + len(src)] = batch_vectors[view].cpu().numpy()
            count += len(src)
            del x, src, batch_vectors
            copying += CLOCK() - mark
            if count % 512 == 0 or count == CLIPS:
                elapsed = CLOCK() - start
                log(
                    out,
                    "extracting",
                    model=name,
                    done=count,
                    total=CLIPS,
                    elapsed_s=round(elapsed, 2),
                    this_model_remaining_s=round(elapsed * (CLIPS - count) / count, 1),
                    peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                )
    finally:
        stream.close()
    elapsed = CLOCK() - start
    require(hasher.hexdigest() == RGB_SHA, "Source clips differ from published frames")
    require(
        tensor_digest(model.state_dict().values()) == weights
        and not model.training
        and not any(p.requires_grad for p in model.parameters()),
        "Model was modified",
    )
    profile.update(
        seconds=elapsed,
        gpu_s=gpu_s,
        upload_s=upload,
        wait_s=wait,
        reader_worker_s=io,
        hashing_s=hashing,
        output_s=copying,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        frames_sha=RGB_SHA,
        shuffle_sha=baseline["shuffle_sha"],
        repeat_zero_based=STILL,
        features_sha={},
    )
    for view, array in vectors.items():
        require(np.isfinite(array).all(), "Nonfinite features")
        path = folder / (view + ".npy")
        save_array(path, array)
        profile["features_sha"][view] = digest(path)
    write_json(folder / "profile.json", profile)
    log(out, "features_verified", model=name, seconds=round(elapsed, 1))


def classify_views(args, name, baseline, original_only=False):
    folder = args.out / name
    rows, labels, tests, _ = splits()
    y = np.array([labels.index(r["behavior"]) for r in rows])
    original = original_predictions(name, labels)
    model_meta = baseline["models"][name]
    require(
        digest(folder / "heads.npz") == model_meta["heads_sha"]
        and digest(folder / "original_predictions.npy") == model_meta["predictions_sha"],
        "Changed reference",
    )
    require(
        np.array_equal(original, np.load(folder / "original_predictions.npy")), "Changed original predictions"
    )
    require(digest(args.cache / (name + ".npy")) == model_meta["input_sha"], "Changed reference features")
    inputs = {"original": np.load(args.cache / (name + ".npy"), mmap_mode="r", allow_pickle=False)}
    if not original_only:
        meta = json.loads((folder / "profile.json").read_text())
        require(
            meta["frames_sha"] == RGB_SHA
            and meta["shuffle_sha"] == baseline["shuffle_sha"]
            and meta["repeat_zero_based"] == STILL
            and meta["model"] == name,
            "Mismatched view provenance",
        )
        for view in VIEWS:
            path = folder / (view + ".npy")
            require(digest(path) == meta["features_sha"][view], "Changed view features")
            inputs[view] = np.load(path, mmap_mode="r", allow_pickle=False)
    preds = {v: np.full(CLIPS, -1, dtype=np.int16) for v in inputs}
    k = len(labels)
    summary, detail = [], []
    with (RESULTS / "summary.csv").open(encoding="utf8") as f:
        archived = next(r for r in csv.DictReader(f) if r["model"] == name and r["budget"] == "all")
    start = CLOCK()
    with np.load(folder / "heads.npz", allow_pickle=False) as heads:
        for site in SITES:
            ids = np.array(tests[site])
            state = tuple(heads[site + "_" + field] for field in ("center", "w", "bias"))
            chk = model_meta["checks"][site]
            require(classify.digest(state) == chk["weights"], "Classifier parameters changed")
            for view, x in inputs.items():
                p = classify.predict((*state, chk["objective"]), x[ids])
                q = classify.predict((*state, chk["objective"]), x[ids])
                require(np.array_equal(p, q), "Nonidentical predictions")
                preds[view][ids] = p
                cm = np.bincount(y[ids] * k + p, minlength=k * k).reshape(k, k)
                m = metrics(cm.tolist())
                if view == "original":
                    require(
                        np.array_equal(p, original[ids]) and f"{m['macro']:.6f}" == archived[site],
                        "Published reference did not reproduce",
                    )
                    ref = m
                shared = {"model": name, "site": site, "view": view}
                summary.append(
                    dict(
                        **shared,
                        n_train=chk["train"],
                        n_test=len(ids),
                        macro_f1_pct=m["macro"],
                        change_pp=m["macro"] - ref["macro"],
                        accuracy_pct=m["accuracy"],
                        prediction_changed_pct=100 * float(np.mean(original[ids] != p)),
                    )
                )
                for t, label in enumerate(labels):
                    diff = None if m["f1"][t] is None else m["f1"][t] - ref["f1"][t]
                    detail.append(
                        dict(
                            **shared,
                            behavior=label,
                            examples=m["support"][t],
                            f1_pct=m["f1"][t],
                            change_pp=diff,
                            recall_pct=m["recall"][t],
                        )
                    )
            require(classify.digest(state) == chk["weights"], "Classifier changed after evaluation")
    require(all(np.all(p >= 0) for p in preds.values()), "Missing test predictions")
    if original_only:
        return summary, detail
    write_json(folder / "scoring.json", {"inference_and_repeat_s": CLOCK() - start, "exact": True})
    with gzip.open(folder / "predictions.csv.gz", "wt", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "site", "behavior", *inputs])
        w.writerows(
            [i, rows[i]["group"], labels[y[i]], *[labels[p[i]] for p in preds.values()]] for i in range(CLIPS)
        )
    write_rows(folder / "sites.csv", summary)
    write_rows(folder / "behavior.csv", detail)
    return summary, detail


def report(out, names):
    def read_table(file):
        rows = []
        for name in names:
            with (out / name / file).open(encoding="utf8") as f:
                rows.extend(csv.DictReader(f))
        return rows

    sites = read_table("sites.csv")
    behaviors = read_table("behavior.csv")
    write_rows(out / "sites.csv", sites)
    write_rows(out / "behavior.csv", behaviors)
    merged = []
    for name in names:
        for view in ("original", *VIEWS):
            sub = [r for r in sites if r["model"] == name and r["view"] == view]
            require(len(sub) == len(SITES), "Incomplete site scores")
            merged.append(
                dict(
                    model=name,
                    view=view,
                    mean_macro_f1_pct=float(np.mean([float(r["macro_f1_pct"]) for r in sub])),
                    change_pp=float(np.mean([float(r["change_pp"]) for r in sub])),
                    **{r["site"]: float(r["macro_f1_pct"]) for r in sub},
                )
            )
    write_rows(out / "summary.csv", merged)
    md = [
        "# Sensitivity of chicken behavior recognition to changes in video input",
        "",
        "Each classifier used all labeled clips from three sites. We kept it fixed and changed only the clips from the held-out site. Each of the 15,235 clips served as a test example once for each condition and model.",
        "",
        "The repeated video uses sample 8 of 16 throughout. Shuffling uses one fixed permutation per clip shared across encoders. Grayscale preserves order and removes color. These tests measure sensitivity to the changed inputs. Repetition also removes differences in pose and appearance, and shuffling can create unnatural motion.",
        "",
        "## Macro-F1 by held-out site",
        "",
        "The mean gives all four sites equal weight. Changes are relative to the original video in percentage points. Negative values indicate a decline.",
        "",
        "| Model | Video | JARTU | F02 | F03 | F04 | Mean | Change |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in merged:
        scores = " | ".join(f"{row[g]:.2f}%" for g in SITES)
        md.append(
            f"| {MODELS[row['model']]} | {row['view'].capitalize()} | {scores} | {row['mean_macro_f1_pct']:.2f}% | {row['change_pp']:+.2f} |"
        )
    md += [
        "",
        "## Behavior F1",
        "",
        "The [behavior scores](behavior.csv) include the number of examples, F1, recall and changes in F1 for each site. F02 has no feeding examples, so those scores are blank. The [site scores](sites.csv) also give accuracy and the percentage of predictions that changed.",
        "",
        "The original videos and every altered view use the same 12 frozen ridge classifiers when all three models are complete. Each classifier was fitted twice and checked against the published predictions. The full training order uses seed 234. The three published orders gave identical predictions.",
        "",
    ]
    (out / "RESULTS.md").write_text("\n".join(md), encoding="utf8")


def main():
    import gc

    args = options()
    out = args.out
    try:
        if args.phase == "prepare":
            prepare(args)
            return
        baseline = json.loads((out / "baseline.json").read_text())
        require(
            baseline["rgb_sha"] == RGB_SHA
            and baseline["repeat_zero_based"] == STILL
            and baseline["views"] == list(VIEWS),
            "Wrong baseline plan",
        )
        completed = []
        for name in NAMES:
            if not (out / name / "profile.json").exists():
                if args.phase == "report":
                    continue
                queued = wait_for_capacity(out, name)
                log(out, "capacity_ready", model=name, queued_s=round(queued, 1))
                import torch

                with torch.inference_mode():
                    extract_views(args, name, baseline)
                gc.collect()
                torch.cuda.empty_cache()
            classify_views(args, name, baseline)
            completed.append(name)
            report(out, completed)
            log(out, "scored", models=completed)
        log(out, "complete" if len(completed) == len(NAMES) else "partial", models=completed)
    except BaseException as exc:
        log(out, "stopped", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
