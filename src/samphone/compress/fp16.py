# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Rung 2: FP16 weights and activations.

What: store and compute in 16-bit floats instead of 32-bit.
Why: halves the file; many phone GPUs/NPUs run FP16 natively.
Expect: ~2x smaller (~59 MB vs 117 MB), accuracy essentially unchanged.
Report size and accuracy ONLY: laptop CPUs have no fast FP16, so it isn't timed.

Notes:
- keep_io_types=True keeps the model's input/output float32, so OnnxSam and the harness work
  unchanged.
- Watch for overflow: values beyond ±65504 become inf. If accuracy collapses, block the
  offending ops (op_block_list / node_block_list) and record which ones.
"""

from __future__ import annotations

from pathlib import Path

import onnx
from onnxruntime.transformers import float16

from .common import BASE_ENCODER, build_once

METHOD = "fp16"
VARIANTS = ["fp16"]
TIMED = False  # size + accuracy only
SETTINGS = {"source": BASE_ENCODER.name, "keep_io_types": True}


def build(variant: str = VARIANTS[0], force: bool = False) -> Path:
    return build_once(variant, _make, force=force, method=METHOD, settings=SETTINGS)


def _make(out: Path) -> None:
    """Write an FP16 copy of BASE_ENCODER to ``out``.

    (phase2-fp16):
      1. m = onnx.load(str(BASE_ENCODER))
      2. m16 = onnxruntime.transformers.float16.convert_float_to_float16(m, keep_io_types=True)
      3. onnx.save(m16, str(out))
    (Already installed with onnxruntime; no new package needed.)
    """

    m = onnx.load(str(BASE_ENCODER))
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, str(out))
