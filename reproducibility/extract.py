"""Run one verified inference pass per encoder and store only pooled FP32 descriptors."""
import argparse
import gc
import hashlib
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F

from download import MANIFEST, WEIGHTS, check_weights
from models import build_video
from prepare import FRAMES, open_frames, ordered_map
from protocol import MODELS, WORK, RGB_SHA, RGB_SHAPE, digest, require

CLOCK = time.perf_counter


def tensor_digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def read_batches(offset, total, batch):
    """Read sequential chunks with bounded read-ahead instead of mapping 34 GiB into RAM."""
    frame_bytes = int(np.prod(RGB_SHAPE))

    def read_at(i):
        start = CLOCK()
        n = min(batch, total-i)
        with FRAMES.open("rb") as stream:
            stream.seek(offset+i*frame_bytes)
            a = np.fromfile(stream, dtype=np.uint8, count=n*frame_bytes).reshape(n, *RGB_SHAPE)
        return i, a, CLOCK()-start

    return ordered_map(read_at, range(0, total, batch), 2)


def inference(frames, features, mean, std, size):
    x = torch.from_numpy(frames).cuda().permute(0, 1, 4, 2, 3).contiguous().float().div_(255.)
    if size != 224:
        x = F.interpolate(x.flatten(0, 1), size=(size, size), mode="bilinear",
                          align_corners=False).view(len(frames), 16, 3, size, size)
    x = x.sub_(mean).div_(std)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = features(x)
    require(tokens.ndim == 3 and len(tokens) == len(x), "Invalid patch tensor")
    tokens = tokens.to(torch.bfloat16)
    return tokens, tokens.mean(1, dtype=torch.float32)


def check_repeat(model, run, frame, deadline, repeats=2):
    start = CLOCK()
    before = tensor_digest(model.state_dict().values())
    times, hashes, vectors = [], [], []
    for i in range(1+repeats):
        require(CLOCK() < deadline, "Exceeded preflight limit")
        torch.cuda.synchronize()
        mark = CLOCK()
        tokens, x = run(frame)
        torch.cuda.synchronize()
        elapsed = CLOCK()-mark
        require(torch.isfinite(x).all().item(), "Nonfinite features")
        if i:
            times.append(elapsed)
            hashes.append(tensor_digest([tokens, x]))
            vectors.append(x.cpu().numpy())
        token_shape = list(tokens.shape)[1:]
        del tokens, x
    require(len(set(hashes)) == 1 and before == tensor_digest(model.state_dict().values())
            and np.array_equal(*vectors) and np.any(vectors[0] != vectors[0][:1]),
            "Nonidentical frozen repeats, weight mutation or constant features")
    require(CLOCK() < deadline, "Exceeded preflight limit")
    return vectors[0], dict(passed=True, clips=len(frame), repeat_s=times, weight_digest=before,
                            patch_and_mean_digest=hashes[0], shape=token_shape, check_s=CLOCK()-start)


@torch.inference_mode()
def extract(name, raw):
    dest = WORK/"features"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/f"{name}.npy"
    manifest = path.with_suffix(".json")
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf8"))
        require(meta["name"] == name and meta["rgb"] == RGB_SHA and meta["weights"] == MANIFEST[name]
                and meta["repeat"]["passed"] and digest(path) == meta["sha256"], "Cache mismatch")
        print(name, "already verified", flush=True)
        return
    folder = WEIGHTS / name
    check_weights(name, folder)
    torch.set_num_threads(4)
    torch.manual_seed(234)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    start = CLOCK()
    model, features, (mean, std), size, batch, version = build_video(name, folder)
    model.eval().requires_grad_(False).cuda()
    mean, std = (torch.tensor(v, device="cuda").view(1, 1, 3, 1, 1) for v in (mean, std))
    def run(x):
        return inference(x, features, mean, std, size)

    ref, pre = check_repeat(model, run, np.array(raw[:batch]), start+300)
    pre.update(seconds=CLOCK()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    require(pre["seconds"] <= 300, "Five-minute preflight limit")
    print(name, "verified frozen repeat", pre["shape"], round(pre["seconds"], 2), "s", flush=True)
    torch.cuda.reset_peak_memory_stats()
    output = np.empty((len(raw), ref.shape[1]), dtype=np.float32)
    rgb = hashlib.sha256()
    stream = read_batches(raw.offset, len(raw), batch)
    before, after = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    wait = gpu = reading = hash_s = copy_s = 0.
    start = CLOCK()
    try:
        pos = 0
        while pos < len(raw):
            tick = CLOCK()
            i, frames, seconds = next(stream)
            wait += CLOCK()-tick
            reading += seconds
            require(i == pos, "Nonsequential RGB batch")
            before.record()
            tokens, y = run(frames)
            after.record()
            tick = CLOCK()
            rgb.update(frames)
            hash_s += CLOCK()-tick
            after.synchronize()
            gpu += before.elapsed_time(after)/1000.
            tick = CLOCK()
            output[i:i+len(y)] = y.cpu().numpy()
            if i == 0:
                require(tensor_digest([tokens,y]) == pre["patch_and_mean_digest"]
                        and np.array_equal(output[:batch], ref), "Production differs from preflight")
            pos += len(y)
            del tokens, y
            copy_s += CLOCK()-tick
            if pos % 1024 == 0 or pos == len(raw):
                elapsed = CLOCK()-start
                print(f"{name} {pos}/{len(raw)} clips in {elapsed:.1f}s", flush=True)
    finally:
        stream.close()
    elapsed = CLOCK()-start
    require(rgb.hexdigest() == RGB_SHA and np.isfinite(output).all(), "Changed inputs or invalid outputs")
    require(not model.training and not any(p.requires_grad for p in model.parameters())
            and tensor_digest(model.state_dict().values()) == pre["weight_digest"], "Encoder changed")
    timing = dict(seconds=elapsed, gpu_s=gpu, exposed_wait_s=wait, read_workers_s=reading,
                  rgb_hash_s=hash_s, copy_and_check_s=copy_s, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  batch=batch, clips_per_s=len(raw)/elapsed, passes=1, epoch_gap_s=None)
    temp = path.with_suffix(".partial.npy")
    np.save(temp, output, allow_pickle=False)
    temp.replace(path)
    meta = dict(name=name, weights=MANIFEST[name], rgb=RGB_SHA, repeat=pre, profile=timing,
                size=size, library=version, torch=str(torch.__version__), sha256=digest(path))
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(manifest)
    print(name, timing, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "A BF16-capable GPU is required")
    raw = open_frames()
    for name in args.models:
        extract(name, raw)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
