# AI USE DISCLAIMER - Edited with Claude Opus 5.5 (Claude Code)
"""COCO val2017: annotations, the fixed shared image-id lists, and image download.

We never download the full 1 GB image zip: the annotation file carries each image's URL, so
we fetch only the ~1,350 images our splits use.

Splits (all drawn from val2017, mutually DISJOINT, frozen as data/coco_<split>_ids.txt):
    eval   (1000) - every accuracy number in the project
    repro  (  50) - ONNX-vs-PyTorch reproduction check ("held-out images")
    calib  ( 300) - Phase 2 static-INT8 calibration. Must never overlap eval, or the
                    quantized model is calibrated on its own test set.
"""

from __future__ import annotations

import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import CACHE_DIR, DATA_DIR

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_MEMBER = "annotations/instances_val2017.json"
COCO_DIR = CACHE_DIR / "coco"
IMG_DIR = COCO_DIR / "val2017"
SPLIT_SIZES = {"eval": 1000, "repro": 50, "calib": 300}


def _download(url: str, dest: Path) -> Path:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def ensure_annotations() -> Path:
    """Path to instances_val2017.json (downloads the 241 MB zip once, keeps only that file)."""
    out = COCO_DIR / "instances_val2017.json"
    if out.exists():
        return out
    zpath = COCO_DIR / "annotations_trainval2017.zip"
    if not zpath.exists():
        print(f"downloading {ANN_URL} (~241 MB) ...")
        _download(ANN_URL, zpath)
    with zipfile.ZipFile(zpath) as z, z.open(ANN_MEMBER) as src:
        out.write_bytes(src.read())
    zpath.unlink()
    return out


def load_coco():
    from pycocotools.coco import COCO

    return COCO(str(ensure_annotations()))


def split_file(name: str) -> Path:
    """data/coco_eval_ids.txt, data/coco_repro_ids.txt, data/coco_calib_ids.txt"""
    return DATA_DIR / f"coco_{name}_ids.txt"


def make_subset(
    coco=None, seed: int = 0, sizes: dict[str, int] = SPLIT_SIZES
) -> dict[str, list[int]]:
    """Create the frozen id lists. Done once for the whole team (already committed); never rerun."""
    existing = [split_file(n) for n in sizes if split_file(n).exists()]
    if existing:
        raise FileExistsError(
            f"{existing} exist -- the splits are frozen."
        )
    coco = coco or load_coco()
    eligible = sorted(
        img_id
        for img_id in coco.getImgIds()
        if any(
            not a["iscrowd"] and a["area"] >= 1
            for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id))
        )
    )
    picked = random.Random(seed).sample(eligible, sum(sizes.values()))
    splits, i = {}, 0
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, n in sizes.items():
        splits[name] = sorted(picked[i : i + n])
        i += n
        split_file(name).write_text("".join(f"{x}\n" for x in splits[name]))
    return splits


def make_extra_split(name: str, n: int, seed: int, coco=None) -> list[int]:
    """Add a new frozen split of ``n`` eligible images disjoint from every existing split.

    Same eligibility rule as make_subset. Used for the 'select' split: a held-out set for
    choosing between Phase 2 variants, so the eval split only gives final numbers.
    """
    path = split_file(name)
    if path.exists():
        raise FileExistsError(f"{path} exists -- splits are frozen")
    used = {
        i
        for f in DATA_DIR.glob("coco_*_ids.txt")
        for i in map(int, f.read_text().split())
    }
    coco = coco or load_coco()
    eligible = sorted(
        img_id
        for img_id in coco.getImgIds()
        if img_id not in used
        and any(
            not a["iscrowd"] and a["area"] >= 1
            for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id))
        )
    )
    picked = sorted(random.Random(seed).sample(eligible, n))
    path.write_text("".join(f"{x}\n" for x in picked))
    return picked


def load_split(name: str) -> list[int]:
    path = split_file(name)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing (it should be committed; see scripts/make_coco_subset.py)"
        )
    return [int(x) for x in path.read_text().split()]


def image_path(coco, img_id: int) -> Path:
    return IMG_DIR / coco.loadImgs(img_id)[0]["file_name"]


def fetch_images(coco, ids: list[int], workers: int = 16) -> list[Path]:
    """Download the listed images (skips ones already cached)."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    todo = [(coco.loadImgs(i)[0]["coco_url"], image_path(coco, i)) for i in ids]
    todo = [(u, p) for u, p in todo if not p.exists()]
    if todo:
        print(f"fetching {len(todo)} COCO images -> {IMG_DIR}")
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda up: _download(*up), todo))
    return [image_path(coco, i) for i in ids]


def instances(coco, img_id: int, min_area: float = 1.0) -> list[dict]:
    """Non-crowd annotations for one image (crowd regions have no single-object mask)."""
    anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=False))
    return [a for a in anns if a["area"] >= min_area]
