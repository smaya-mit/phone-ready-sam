"""Accuracy harness: mIoU vs COCO ground truth, and mask agreement between two runners.

Works with anything exposing ``set_image(image_rgb)`` and
``predict(points=, point_labels=, box=, multimask=) -> HxW bool`` -- i.e. ``OnnxSam``
(any variant) and ``TorchEfficientViTSam``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .coco import fetch_images, image_path, instances
from .metrics import mask_iou, summarize
from .preprocess import load_rgb
from .prompts import LABEL_POSITIVE, bbox_xywh_to_xyxy, center_point_from_mask

PROMPTS = ("box", "point")


def _prompt_kwargs(prompt: str, ann: dict, gt: np.ndarray) -> dict:
    """Simulate the user: derive a box or a single click from one ground-truth object."""
    if prompt == "box":
        return {"box": bbox_xywh_to_xyxy(ann["bbox"])}
    if prompt == "point":
        return {
            "points": center_point_from_mask(gt)[None, :],
            "point_labels": np.array([LABEL_POSITIVE]),
        }
    raise ValueError(prompt)


def _progress(it, total, enabled):
    if not enabled:
        return it
    try:
        from tqdm.auto import tqdm

        return tqdm(it, total=total)
    except ImportError:
        return it


def evaluate(
    runner,
    coco,
    ids: list[int],
    prompts=PROMPTS,
    max_images: int | None = None,
    progress: bool = True,
    records_path: str | Path | None = None,
) -> dict[str, dict]:
    """mIoU of ``runner`` vs. COCO GT. Encodes each image ONCE and runs every prompt type on it.

    Returns {prompt: summary_dict}. Per-instance records are written to ``records_path``
    (JSONL) if given -- keep them: Phase 2 compares INT8 vs FP32 instance-by-instance.
    """
    ids = list(ids)[:max_images] if max_images else list(ids)
    fetch_images(coco, ids)
    records = {p: [] for p in prompts}
    for img_id in _progress(ids, len(ids), progress):
        img = load_rgb(image_path(coco, img_id))
        # The encoder runs once per image...
        runner.set_image(img)
        for ann in instances(coco, img_id):
            gt = coco.annToMask(ann).astype(bool)
            # ...and the decoder once per object per prompt type.
            for p in prompts:
                pred = runner.predict(**_prompt_kwargs(p, ann, gt), multimask=True)
                # One record per object, so mIoU weights objects equally, not images. ann_id
                # is what lets Phase 2 pair the same object across two variants.
                records[p].append(
                    {
                        "image_id": img_id,
                        "ann_id": ann["id"],
                        "area": float(ann["area"]),
                        "prompt": p,
                        "iou": mask_iou(pred, gt),
                    }
                )
    if records_path:
        Path(records_path).parent.mkdir(parents=True, exist_ok=True)
        with open(records_path, "w") as f:
            for p in prompts:
                for r in records[p]:
                    f.write(json.dumps(r) + "\n")
    return {p: summarize(records[p]) for p in prompts}


def agreement(
    runner_a,
    runner_b,
    coco,
    ids: list[int],
    prompts=PROMPTS,
    max_images: int | None = None,
    progress: bool = True,
) -> dict[str, dict]:
    """How identical are two models' masks? (ONNX vs PyTorch in Phase 1; INT8 vs FP32 in Phase 2.)

    Returns per prompt: mean / min / 1st-percentile mask IoU between A and B, and the
    fraction of instances with IoU >= 0.99. GT is used only to generate the prompts.
    """
    ids = list(ids)[:max_images] if max_images else list(ids)
    fetch_images(coco, ids)
    ious = {p: [] for p in prompts}
    for img_id in _progress(ids, len(ids), progress):
        img = load_rgb(image_path(coco, img_id))
        # Each runner does its own preprocessing and encoding, so those get compared too.
        runner_a.set_image(img)
        runner_b.set_image(img)
        for ann in instances(coco, img_id):
            gt = coco.annToMask(ann).astype(bool)
            for p in prompts:
                kw = _prompt_kwargs(p, ann, gt)
                # Model against model: gt made the prompt but plays no part in the score, so
                # two models that are wrong in the same way still agree perfectly.
                ious[p].append(
                    mask_iou(
                        runner_a.predict(**kw, multimask=True),
                        runner_b.predict(**kw, multimask=True),
                    )
                )
    out = {}
    for p, v in ious.items():
        v = np.asarray(v)
        out[p] = {
            "mean_iou": float(v.mean()),
            "min_iou": float(v.min()),
            "p01_iou": float(np.percentile(v, 1)),
            "frac_ge_0.99": float((v >= 0.99).mean()),
            "n_instances": int(v.size),
        }
    return out
