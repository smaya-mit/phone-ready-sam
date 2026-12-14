# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Rung 4: INT8 static quantization, QDQ format, 3 calibration methods.

What: weights AND activations in INT8. Activation ranges are fixed ahead of time by running
~300 calibration images through the model and recording each tensor's range.
Why: the format phone accelerators consume, and usually the biggest CPU speedup (your Intel
laptop has AVX-512 VNNI INT8 instructions). This is the main result.
Expect: ~4x smaller. Accuracy is the risk; target is at most 1 mIoU point below FP32
(>= 78.31 box, >= 55.34 point on the 1,000 eval images).

Calibration methods (Lab 4 Question 2: how to choose r_min / r_max):
- MinMax:     the full observed range. Simple; outliers stretch the range and waste resolution.
- Entropy:    picks the range that minimizes KL divergence between FP32 and INT8 histograms.
- Percentile: clips to e.g. the 99.999th percentile, ignoring rare outliers.

Notes:
- Calibrate on common.CalibReader() ONLY (data/coco_calib_ids.txt). Never on eval images.
- Suspected sensitive spots in EfficientViT: the ReLU linear attention (big MatMuls, then a
  division), and the first/last layers. The mixed-precision rung checks this.
- From the dynamic rung: seven 1x1 projection convs in stages 3-4 have outlier weights
  (20-160x their channel's typical value), and quantizing the attention MatMuls is very damaging.
  Per-channel weights (which static QDQ does honor) fix the per-tensor problem but not those.
- Only Conv and MatMul are quantized (OP_TYPES), as in the dynamic rung. ORT's static default would
  also put Q/DQ around the ~270 elementwise Add/Mul ops (mostly L0's GELU), adding a rounding
  point at each one.
- Calibration memory and two ORT 1.32 pitfalls (calibrate.py):
  - MinMax only records each tensor's min and max, so it is cheap and runs in one pass. Do NOT
    set CalibMaxIntermediateOutputs: MinMaxCalibrater then DISCARDS each full chunk without using
    it, so only the leftover images (n mod chunk) are calibrated on, or none ("No data is
    collected") when n divides evenly.
  - Entropy / Percentile keep every image's full activations in memory (~1 GB per image for
    L0; measured peak 2.0 GB with slices of 2, 5.2 GB with slices of 5) and ignore
    CalibMaxIntermediateOutputs. We calibrate them in slices of 2 with CalibStridedMinMax
    (despite the name it works for every method; the histograms accumulate across slices), using
    CalibReader's __len__ / set_range. Slices of 5 crashed WSL at 7.8 GB, and slices of 2 are
    also faster (26 s vs 42 s per 10 images).
- Calibration ranges are asymmetric for all three methods (CalibTensorRangeSymmetric=False).
  ORT's Percentile default is symmetric, which would waste half the UINT8 levels on non-negative
  tensors (ReLU / GELU outputs) and make the method comparison unfair.
"""

from __future__ import annotations

import functools
from pathlib import Path

from .common import PREP_ENCODER, build_once

METHOD = "int8_static"
CALIB_METHODS = {
    "int8-static-minmax": "MinMax",
    "int8-static-entropy": "Entropy",
    "int8-static-percentile": "Percentile",
}
VARIANTS = list(CALIB_METHODS)
TIMED = True
GRAPH_OPT = "all"  # time with ORT's QDQ fusion on
SETTINGS = {
    "source": PREP_ENCODER.name,
    "quant_format": "QDQ",
    "per_channel": True,
    "activation_type": "QUInt8",
    "weight_type": "QInt8",
    "calib_split": "calib",
    "op_types_to_quantize": ["Conv", "MatMul"],
    "calib_symmetric": False,
    "histogram_slice": 2,  # images per slice for Entropy / Percentile (~1 GB per image)
}


def build(
    variant: str = "int8-static-entropy",
    force: bool = False,
    n_calib: int | None = None,
) -> Path:
    """Build one calibration method's variant. ``n_calib`` limits calibration images (testing)."""
    calib = CALIB_METHODS[variant]
    return build_once(
        variant,
        functools.partial(_make, calib_method=calib, n_calib=n_calib),
        force=force,
        method=METHOD,
        settings={**SETTINGS, "calibrate_method": calib, "n_calib": n_calib or 300},
    )


def _make(out: Path, calib_method: str, n_calib: int | None = None) -> None:
    """Write a statically quantized (QDQ) copy of the prepped encoder to ``out``."""
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    from .common import CalibReader, prep_encoder

    reader = CalibReader(n=n_calib)  # calib split only
    # Ranges are saved to (or, if present, loaded from) a per-method cache, so other rungs
    # (bias_correction, mixed) reuse them instead of recalibrating (~25 min for Percentile).
    cache = ranges_cache_path(calib_method, len(reader))
    cache.parent.mkdir(parents=True, exist_ok=True)
    extra = {"CalibTensorRangeSymmetric": SETTINGS["calib_symmetric"]}
    if calib_method != "MinMax":
        extra["CalibStridedMinMax"] = _slice_size(
            len(reader), SETTINGS["histogram_slice"]
        )
    quantize_static(
        prep_encoder(),
        out,
        reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=SETTINGS["op_types_to_quantize"],
        per_channel=SETTINGS["per_channel"],
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod[calib_method],
        calibration_cache_path=str(cache),
        extra_options=extra,
    )


def ranges_cache_path(calib_method: str, n_calib: int = 300) -> Path:
    """Where a calibration method's activation ranges (of the plain prepped model) are cached."""
    from .common import CALIB_CACHE

    return CALIB_CACHE.parent / f"ranges_{calib_method.lower()}_{n_calib}.cache"


def ranges_cache(calib_method: str = "Percentile") -> Path:
    """The 300-image range cache for a method, calibrating once if it isn't there yet."""
    import tempfile

    path = ranges_cache_path(calib_method)
    if not path.exists():
        with tempfile.TemporaryDirectory() as d:
            _make(Path(d) / "tmp.onnx", calib_method)
    return path


def _slice_size(n: int, target: int) -> int:
    """Largest slice size <= target that divides n (ORT requires n % slice == 0)."""
    return next(k for k in range(min(target, n), 0, -1) if n % k == 0)
