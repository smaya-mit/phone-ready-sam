# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Rung 3: INT8 dynamic quantization, two variants.

What: weights stored as INT8 ahead of time; activation ranges (scale / zero point) computed
on the fly for every input. Needs no calibration data.
Why: the easiest INT8 rung, and the usual first try.
Expect: ~4x smaller. Speed is uncertain: L0 is mostly convolutions, which dynamic mode turns
into ConvInteger. That op is relatively slow on CPU and phone accelerators don't support it, so
this rung may be SLOWER than FP32. If so, that's a finding to explain, not a bug.

Two variants, differing ONLY in whether the attention MatMuls are quantized:
- int8-dynamic          Conv + MatMul. All 69 Convs and the 8 linear-attention MatMuls.
- int8-dynamic-convonly Conv only; the attention MatMuls stay FP32.
L0's MatMuls are all activation x activation (ReLU(K)^T V, then Q (K^T V)), so they hold no
weights: both files are the same size, and any accuracy or speed difference comes from
quantizing attention alone. The op lists are explicit (not ORT's default list, which also
includes Transpose, Gather, ...) so that the two variants differ by MatMul and nothing else.

ORT gotchas found while building this (ORT 1.32):
- quantize_dynamic defaults to MatMulConstBOnly=True: it skips any MatMul whose second input
  isn't a stored weight, i.e. all of L0's attention MatMuls. We pass MatMulConstBOnly=False,
  otherwise both variants come out byte-identical.
- Dynamic Conv (ConvInteger) ignores per_channel=True: quantization/operators/conv.py always
  quantizes its weights per TENSOR (only the static QLinearConv / QDQConv paths do per-channel).
  So every conv gets one weight scale, although L0's filters within a layer differ by up to
  21.6x. On calibration images this alone drops the embedding cosine vs FP32 to ~0.30: the 51
  plain convs break it, the 18 grouped/depthwise convs are fine (0.995).
Activations are per tensor, measured per image (the only option ORT offers).
"""

from __future__ import annotations

import functools
from pathlib import Path

from .common import PREP_ENCODER, build_once, prep_encoder

METHOD = "int8_dynamic"
OP_TYPES = {
    "int8-dynamic": ["Conv", "MatMul"],
    "int8-dynamic-convonly": ["Conv"],
}
VARIANTS = list(OP_TYPES)
TIMED = True
GRAPH_OPT = "all"  # time with ORT's QDQ fusion on
SETTINGS = {
    "source": PREP_ENCODER.name,
    "per_channel": True,  # requested, but ORT's ConvInteger applies it per tensor (see above)
    "weight_type": "QInt8",
    "reduce_range": False,  # this CPU has AVX-512 VNNI; 7-bit weights only matter without it
}


def build(variant: str = VARIANTS[0], force: bool = False) -> Path:
    op_types = OP_TYPES[variant]
    return build_once(
        variant,
        functools.partial(_make, op_types=op_types),
        force=force,
        method=METHOD,
        settings={
            **SETTINGS,
            "op_types_to_quantize": op_types,
            "MatMulConstBOnly": False,
        },
    )


def _make(out: Path, op_types: list[str]) -> None:
    """Write a dynamically quantized copy of the prepped encoder to ``out``."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        prep_encoder(),
        out,
        op_types_to_quantize=op_types,
        per_channel=SETTINGS["per_channel"],
        reduce_range=SETTINGS["reduce_range"],
        weight_type=QuantType.QInt8,
        # Quantize activation x activation MatMuls too (ORT's dynamic default skips them).
        extra_options={"MatMulConstBOnly": False},
    )
