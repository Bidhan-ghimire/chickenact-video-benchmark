"""Download only pinned model files. Each source and weight file has a known SHA-256."""
import argparse
import hashlib
import json
import time

import requests

from protocol import HERE, WORK, MODELS, digest, require

ROOT = WORK / "sources"
WEIGHTS = WORK / "weights"
MANIFEST = json.loads((HERE/"weights.json").read_text(encoding="utf8"))
META_SHA = MANIFEST["vjepa21-b"]["files"]["encoder.pt"]

def download(url, target, expected=None, size=None):
    if target.exists():
        actual = digest(target)
        if expected is None or actual == expected:
            return actual
        raise ValueError("Existing checkpoint has changed")
    temp = target.with_suffix(target.suffix+".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                check = hashlib.sha256()
                with temp.open("wb") as out:
                    for block in r.iter_content(1024*1024):
                        check.update(block)
                        out.write(block)
            if size is not None and temp.stat().st_size != size:
                raise ValueError("Download length mismatch")
            if expected and check.hexdigest() != expected:
                raise ValueError("Model SHA-256 mismatch")
            temp.replace(target)
            return check.hexdigest()
        except (ValueError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


REPOS = {
    "jepa": "facebookresearch/jepa/51c59d518fc63c08464af6de585f78ac0c7ed4d5/",
    "vj": "facebookresearch/vjepa2/204698b45b3712590f06245fbfba32d3be539812/",
    "iv": "OpenGVLab/InternVideo/3965eef16e2dadd0ea6c8d0cc29c8a3039df52e3/InternVideo2/single_modality/",
    "vm": "OpenGVLab/VideoMAEv2/29eab1e8a588d1b3ec0cdec7b03a86cca491b74b/",
}
FILES = {
    "jepa": {
        "src/models/vision_transformer.py": "3d2dd861d535434c4202c1b488436433fc545d558899a48c392c240b4afe8abf",
        "src/models/utils/patch_embed.py": "8167c7a9a9a15dfff81a0e3b8cdfcbfab6881cc0da396cc130c4729ccba75c11",
        "src/models/utils/modules.py": "b4e2f4259a2255173d1059865691e7e45974d121781601035c44c589a1bf62e7",
        "src/models/utils/pos_embs.py": "3fff7d09a8e99eaaca0c3e436ecc5794dc9e62245fe3e5489e8cd37a23f771a8",
        "src/utils/tensors.py": "774a0f81eea52d2fcc4373818d8aab04e790c14f029e37e415ec0e5f6df2a8cb",
        "src/masks/utils.py": "2297fb30aabdbc635a7b9e9793806cebec62367f032d4b9bd57fbb4e1681a381",
    },
    "iv": {
        "models/internvideo2.py": "206aff90e0ad25c92993191bd58deed91285299b58570f5d02695654816ad355",
        "models/pos_embed.py": "8f7be732699a80d42ac8b77bcbfa9e0a1fa18a35bef4850c2b0e4f1c87e10adf",
    },
    "vm": {
        "models/modeling_finetune.py": "d132c97369f25207e380e78c59294fd00b93d2f6aa0fb5c4ded19eff26a5a3cb",
    },
    "vj": {
        "app/vjepa_2_1/models/vision_transformer.py": "d2932eabeba684d8f558302a13cfd4be70a0170ee5112f5a794652d0a29089b9",
        "app/vjepa_2_1/models/utils/modules.py": "64be6a87bd9f18d385f4e44186db3347d1665e18a1f0511d51d3b305531562e2",
        "app/vjepa_2_1/models/utils/patch_embed.py": "29e11ab97ab3ccdef107d6a7d0d7b374b58e712076cc3561f07b7e603c9b5165",
    },
}


def prepare(key, fetch=False):
    for file, expected in FILES[key].items():
        path = ROOT/key/file
        if fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            download("https://raw.githubusercontent.com/"+REPOS[key]+file, path, expected)
        if digest(path) != expected:
            raise ValueError("Unexpected upstream source for "+file)
        if key == "iv":
            # All three optional fused kernels are disabled on this Windows build.
            target = ROOT/"iv_cpu"/path.name
            src = path.read_bytes()
            code = b"".join(line for line in src.splitlines(keepends=True)
                            if not line.startswith((b"from .flash_attention_class ", b"from flash_attn.")))
            if fetch:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(code)
            if target.read_bytes() != code:
                raise ValueError("Unexpected changes to InternVideo2 reference")
    return REPOS[key]


def check_weights(name, folder, fetch=False):
    spec = MANIFEST[name]
    for file, expected in spec["files"].items():
        path = folder/file
        if fetch:
            folder.mkdir(parents=True, exist_ok=True)
            if "repo" in spec:
                remote = spec["path"] if file == spec["path"].split("/")[-1] else file
                url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{remote}"
            else:
                url = spec["url"]
            download(url, path, expected)
        else:
            require(digest(path) == expected, f"Changed file {name}/{file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--sources-only", action="store_true")
    args = parser.parse_args()
    for key in REPOS:
        print("Verified", prepare(key, fetch=True), flush=True)
    if not args.sources_only:
        for name in args.models:
            print("Downloading", name, flush=True)
            check_weights(name, WEIGHTS/name, fetch=True)


if __name__ == "__main__":
    main()
