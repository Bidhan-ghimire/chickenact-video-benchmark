"""Shared constants and split checks. Only the Python standard library is needed."""
import csv
import hashlib
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / ".work"
RESULTS = HERE / "results"
MODELS = {
    "vjepa-l": "V-JEPA-L",
    "vjepa21-b": "V-JEPA 2.1-B",
    "videomaev2-b": "VideoMAE V2-B",
    "vjepa2-l": "V-JEPA 2-L",
    "videomae-b": "VideoMAE-B",
    "internvideo2-b": "InternVideo2-B",
    "videoprism-b": "VideoPrism-B",
}
TEMPORAL_MODELS = ("vjepa-l", "vjepa21-b", "videomaev2-b")
TEMPORAL_VIEWS = ("original", "shuffled", "repeated", "grayscale")
SITES = ("JARTU", "F02", "F03", "F04")
SIZES = dict(zip(SITES, (6386, 2848, 2922, 3079)))
SEEDS = (234, 235, 236)
BUDGETS = ("150", "600", "2400", "all")
CLIPS = sum(SIZES.values())
RGB_SHAPE = (16, 224, 224, 3)
ARCHIVE_SHA = "1d78350e04ca593b145261843a4000a138a131d888f7d49c5304401714d35f64"
RGB_SHA = "008ef1fbb6836e6a51da99dd5e259886724f74e610a14abcd5ff5546f303374d"
HASHES = {
    "clips.csv": "d1061a6e965456fff2777b40cfd0e925a1e70683fda15c21f647f3e355861278",
    "training_order.csv": "4f96f780438e2886905618cd1397f40544192e2f5a997f129c6581449d7c93d1",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split_rows(filename):
    path = HERE / "splits" / filename
    require(digest(path) == HASHES[filename], f"Changed split file {filename}")
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def splits():
    rows = split_rows("clips.csv")
    require(len(rows) == CLIPS == len({r["file"] for r in rows}) and
            all(i == int(r["clip_id"]) for i, r in enumerate(rows)), "Wrong clip order or count")
    all_ids = sorted(range(CLIPS), key=lambda i: int(rows[i]["source_index"]))
    labels = sorted({r["behavior"] for r in rows})
    require(len(labels) == 15, "Expected 15 behaviors")
    tests, draws = {}, {}
    saved = split_rows("training_order.csv")
    for group in SITES:
        tests[group] = [i for i in all_ids if rows[i]["group"] == group]
        require(len(tests[group]) == SIZES[group], f"Wrong test count for {group}")
        for seed in SEEDS:
            key = f"{group}-{seed}"
            train = [i for i in all_ids if rows[i]["group"] != group]
            random.Random(seed).shuffle(train)
            require(train == [int(r[key]) for r in saved if r[key]] and
                    not set(train).intersection(tests[group]), f"Split mismatch for {key}")
            draws[group, seed] = train
    return rows, labels, tests, draws


def count(group, budget):
    return CLIPS - SIZES[group] if budget == "all" else int(budget)
