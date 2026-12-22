"""Decode one fixed, shared view of each clip, in the published row order."""
import argparse
import hashlib
import io
import shutil
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np

from protocol import ARCHIVE_SHA, CLIPS, RGB_SHA, RGB_SHAPE, WORK, digest, require, splits

FRAMES = WORK/"rgb.npy"


def ordered_map(fn, items, workers):
    if not workers:
        yield from map(fn, items)
        return
    items = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for _ in range(2 * workers):
            item = next(items, None)
            if item is None:
                break
            queue.append(pool.submit(fn, item))
        while queue:
            future = queue.popleft()
            item = next(items, None)
            if item is not None:
                queue.append(pool.submit(fn, item))
            yield future.result()


def chicken_clip(raw):
    """One deterministic 16-frame view. Short clips repeat samples by nearest index."""
    with av.open(io.BytesIO(raw), format="mp4") as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        n = stream.frames
        if n <= 0:
            raise ValueError("ChickenAct clip has no frame count")
        wanted = np.rint(np.linspace(0, n - 1, 16)).astype(int)
        unique = set(wanted)
        views = {}
        for i, frame in enumerate(video.decode(stream)):
            if i in unique:
                views[i] = frame.reformat(width=224, height=224, format="rgb24").to_ndarray()
        if set(views) != unique:
            raise ValueError("Incomplete ChickenAct decode")
        return np.stack([views[i] for i in wanted])


    return np.stack([views[i] for i in wanted])


def open_frames():
    x = np.load(FRAMES, mmap_mode="r", allow_pickle=False)
    require(x.dtype == np.uint8 and x.shape == (CLIPS, *RGB_SHAPE), "Wrong frame layout")
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to the original ChickenAct.zip")
    args = parser.parse_args()
    rows, _, _, _ = splits()
    WORK.mkdir(exist_ok=True)
    if FRAMES.exists():
        require(hashlib.sha256(open_frames()).hexdigest() == RGB_SHA, "Changed cached frames")
        print("Verified frame cache")
        return
    require(digest(args.archive) == ARCHIVE_SHA, "Unexpected archive. Use the specified release.")
    require(shutil.disk_usage(WORK).free >= 38*10**9, "Allow 38 GB for the frame cache")
    temp = FRAMES.with_suffix(".partial.npy")
    cache = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8, shape=(CLIPS, *RGB_SHAPE))
    start = time.perf_counter()
    with zipfile.ZipFile(args.archive) as z:
        def decode(r):
            return chicken_clip(z.read(r["file"]))

        jobs = ordered_map(decode, rows, 4)
        try:
            for i, x in enumerate(jobs):
                cache[i] = x
                if (i + 1) % 1024 == 0:
                    cache.flush()
                    print(f"Decoded {i+1}/{CLIPS}", flush=True)
        finally:
            jobs.close()
    cache.flush()
    del cache
    raw = np.load(temp, mmap_mode="r")
    require(hashlib.sha256(raw).hexdigest() == RGB_SHA, "Decoded RGB hash changed")
    del raw
    temp.replace(FRAMES)
    print(f"Verified {CLIPS} clips in {time.perf_counter()-start:.1f} seconds")


if __name__ == "__main__":
    main()
