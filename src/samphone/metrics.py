"""Accuracy metrics."""

from __future__ import annotations

import numpy as np

# COCO area buckets (pixels^2), same thresholds EfficientViT-SAM's eval uses.
SMALL_MAX = 32**2
MEDIUM_MAX = 96**2


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection-over-union of two boolean masks, as a fraction in [0, 1].

    ---------------------------------------------------------------------------------------
    Implements mask IoU.

      - Inputs are HxW arrays; treat anything nonzero as True. Shapes must match
        (raise ValueError otherwise -- a silent broadcast here would corrupt every number
        in the project).
      - IoU = |pred AND gt| / |pred OR gt|.
      - Edge case: both masks empty. Decide what this should return and justify it in a
        comment. (The tests expect 1.0: two models that agree there is nothing there agree
        perfectly -- this matters for the ONNX-vs-PyTorch agreement check and for
        Phase 2's "INT8 vs FP32" agreement, not for GT evaluation where gt is never empty.)
      - Return a plain Python float in [0, 1]. (Upstream multiplies by 100; we report
        mIoU in points at summary time, see ``summarize``.)
      - Performance: this is called ~10k times per evaluation. np.count_nonzero on a
        boolean array is much faster than .sum().
    ---------------------------------------------------------------------------------------
    """
    p = np.asarray(pred) != 0  # anything nonzero is "object" (handles 0/255 masks)
    g = np.asarray(gt) != 0
    if p.shape != g.shape:
        # Never broadcast: a silent shape mismatch would corrupt every mIoU.
        raise ValueError(f"mask shapes differ: {p.shape} vs {g.shape}")
    union = np.count_nonzero(p | g)
    if union == 0:
        # Both empty: two models that agree there is nothing there agree perfectly.
        # Matters for agreement() (ONNX vs PyTorch, INT8 vs FP32); GT is never empty.
        return 1.0
    return float(np.count_nonzero(p & g) / union)


def summarize(records: list[dict]) -> dict:
    """Aggregate per-instance records ({"iou": float, "area": float, ...}) into mIoU (points, 0-100)."""

    def _m(rs):
        return float(100.0 * np.mean([r["iou"] for r in rs])) if rs else float("nan")

    small = [r for r in records if r["area"] < SMALL_MAX]
    medium = [r for r in records if SMALL_MAX <= r["area"] < MEDIUM_MAX]
    large = [r for r in records if r["area"] >= MEDIUM_MAX]
    return {
        "miou": _m(records),
        "miou_small": _m(small),
        "miou_medium": _m(medium),
        "miou_large": _m(large),
        "n_instances": len(records),
        "n_images": (
            len({r["image_id"] for r in records})
            if records and "image_id" in records[0]
            else None
        ),
    }
