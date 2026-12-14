# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""INT8 weights + FP16 compute, for phone GPUs and Core ML.

What: every conv weight is stored as INT8 (per channel, bias-corrected) and turned into
FP16 by a DequantizeLinear right before its Conv; all activations and math are FP16.
Why: phone GPUs and Apple's Neural Engine compute in FP16, not in 8- or 16-bit integers, so the
INT8-activation variants (and the FP32 layers they keep) don't map onto them. This keeps the
~4x smaller file of the INT8 rungs and FP16's accuracy.
Expect: ~30 MB like the INT8 rungs, accuracy close to FP16 (bias correction fixes the weights).
Report size, accuracy and the mobile check only: laptop CPUs have no fast FP16, so it
isn't timed, same as the fp16 rung.

Steps (``convert``):
1. bias_correction.corrected_encoder(): FP32 model whose conv weights sit exactly on the INT8
   per-channel grid, with corrected biases.
2. mixed.weights_to_int8 on all convs: INT8 initializers + DequantizeLinear (lossless, since the
   weights are on the grid).
3. Opset 17 -> 21: DequantizeLinear can only output FP32 before opset 19.
4. Jack's FP16 conversion (fp16.py, keep_io_types=True): the DequantizeLinear scales and outputs
   become FP16, everything else FP16; the model's input and output stay FP32.
No SmoothQuant: it helps 8-bit activations, and here activations are FP16.
"""

from __future__ import annotations

from pathlib import Path

from .common import build_once

METHOD = "w8_fp16"
VARIANTS = ["w8-fp16-bc"]
TIMED = False  # size + accuracy + mobile only, like fp16
OPSET = 21
SETTINGS = {
    "source": "bias_correction.corrected_encoder() (aware clip + bias correction)",
    "weights": "all Conv weights INT8 per channel + DequantizeLinear (FP16 scale)",
    "compute": "FP16 (onnxruntime.transformers.float16, keep_io_types=True)",
    "opset": OPSET,
}


def build(variant: str = VARIANTS[0], force: bool = False) -> Path:
    return build_once(variant, _make, force=force, method=METHOD, settings=SETTINGS)


def _make(out: Path) -> None:
    import onnx

    from .bias_correction import corrected_encoder

    onnx.save(convert(onnx.load(str(corrected_encoder()))), str(out))


def convert(model):
    """On-grid FP32 model -> INT8-weight, FP16-compute model (steps 2-4 above)."""
    from onnx import version_converter
    from onnxruntime.transformers import float16

    from .mixed import weights_to_int8

    convs = [n.name for n in model.graph.node if n.op_type == "Conv"]
    weights_to_int8(model, convs)
    model = version_converter.convert_version(model, OPSET)
    return float16.convert_float_to_float16(model, keep_io_types=True)
