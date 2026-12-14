# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Rung 4b: INT8 weights with bias correction + activation-aware clipping.

What: the same static QDQ quantization as int8_static (Percentile ranges), but the INT8 weights
are chosen more carefully first, with no retraining:
  1. Activation-aware clipping: for each output channel, try clip levels 1.0 ... 0.3 x max|w| and
     keep the one with the smallest rounding error, weighting each weight's error by E[x^2] of
     the input channel it reads (weights that see big activations matter more; AWQ's idea).
  2. Bias correction: rounding moves each output channel's mean by sum_i,k (w_q - w)[c,i,k] mu_i.
     Subtract that from the conv bias (mu_i = mean of input channel i on calibration images).
Why: 8-bit weights alone dropped embedding cosine to 0.82. The rounding errors are
small per weight but shift each layer's output mean in one direction, and the shifts compound
through 69 convs. Bias correction removes the shift: weights-only cosine 0.82 -> 0.9994.

How it plugs into ORT: we save an FP32 model whose conv weights are ALREADY on ORT's per-channel
INT8 grid (ORT 1.32: symmetric, scale = max|w| / 127, integers in [-127, 127]). ORT then
re-quantizes them losslessly (checked: max relative error ~1e-8), so its own Q/DQ graph carries
our rounding. Convs without a bias input are rounded but not corrected.

Variants (choices made on the repro split):
  w8a16-percentile-aclip-bc  16-bit activations (ORT contrib Q/DQ, opset 21). Meets the accuracy
                             target on eval: 79.31 / 56.74 vs FP32 79.31 / 56.34, 3.82x smaller.
                             SLOWER than FP32 on laptop CPUs (no 16-bit kernels: ~1.6x, rough).
  w8a8-percentile-aclip-bc   8-bit activations, the fast format. Still fails (repro ~67 / 25):
                             the remaining loss is the activations. Starting point for mixed / QAT.

Ranges: the Percentile ranges calibrated on the plain prepped FP32 model (int8_static's cache),
not re-calibrated on the rounded model, matching the evaluated files.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from ..config import CACHE_DIR
from .common import ENCODER_INPUT, PREP_ENCODER, build_once

METHOD = "bias_correction"
ACTIVATION = {
    "w8a16-percentile-aclip-bc": "QUInt16",
    "w8a8-percentile-aclip-bc": "QUInt8",
}
VARIANTS = list(ACTIVATION)
TIMED = True  # report the W8A16 slowdown honestly; W8A8 is the fast one
GRAPH_OPT = "all"  # time with ORT's QDQ fusion on
CLIP_RATIOS = np.linspace(1.0, 0.3, 15)
N_STATS = (
    50  # calibration images for the input statistics (first 50 of the calib split)
)
WORK_DIR = CACHE_DIR / "bias_correction"
SETTINGS = {
    "source": PREP_ENCODER.name,
    "weights": "activation-aware per-channel clip + bias correction, on ORT's INT8 grid",
    "clip_ratios": [float(r) for r in CLIP_RATIOS],
    "stats_images": f"calib[0:{N_STATS}]",
    "quant_format": "QDQ",
    "per_channel": True,
    "weight_type": "QInt8",
    "op_types_to_quantize": ["Conv", "MatMul"],
    "calibrate_method": "Percentile",
    "ranges": "int8_static Percentile cache (300 calib images, ranges of the plain FP32 model)",
    "calib_symmetric": False,
}


def build(variant: str = "w8a16-percentile-aclip-bc", force: bool = False) -> Path:
    act = ACTIVATION[variant]
    return build_once(
        variant,
        functools.partial(_make, activation=act),
        force=force,
        method=METHOD,
        settings={**SETTINGS, "activation_type": act},
    )


def _make(out: Path, activation: str) -> None:
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    from . import int8_static

    cache = int8_static.ranges_cache(
        "Percentile"
    )  # builds it once if missing (~25 min)
    quantize_static(
        str(corrected_encoder()),
        out,
        None,  # ranges come from the cache
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=SETTINGS["op_types_to_quantize"],
        per_channel=True,
        activation_type=QuantType[activation],
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Percentile,
        calibration_cache_path=str(cache),
        extra_options={
            "CalibTensorRangeSymmetric": False,
            "UseQDQContribOps": activation == "QUInt16",
        },
    )


# ---- the FP32 model with on-grid, bias-corrected weights (reused by mixed / QAT) --------------


def corrected_encoder(
    aware: bool = True,
    correct_bias: bool = True,
    force=False,
    source: Path | None = None,
    name: str = "prep",
) -> Path:
    """FP32 copy of an encoder with on-grid INT8 conv weights (+ bias correction).

    ``source`` defaults to the prepped encoder; other rungs (smoothquant) pass their own FP32
    model and a ``name`` for the cache files.
    """
    import onnx

    from .common import prep_encoder

    tag = ("aclip" if aware else "clip") + ("_bc" if correct_bias else "")
    out = WORK_DIR / f"l0_encoder.fp32_{name}_{tag}.onnx"
    if out.exists() and not force:
        return out
    src = source or prep_encoder()
    model = onnx.load(str(src))
    stats = conv_input_stats(source=source, name=name, force=force)
    report = round_weights(model, stats, aware, correct_bias)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    print(
        f"wrote {out}: {report['clipped_channels']} of {report['channels']} channels clipped, "
        f"{report['bias_corrected']} of {report['convs']} convs bias-corrected"
    )
    return out


def conv_input_stats(
    n: int = N_STATS,
    force: bool = False,
    source: Path | None = None,
    name: str = "prep",
) -> dict:
    """{conv node name: (mean[C_in], mean_square[C_in])} of each conv's input on calib images."""
    import onnx
    import onnxruntime as ort

    from .common import calibration_tensors, prep_encoder

    suffix = "" if name == "prep" else f"_{name}"
    path = WORK_DIR / f"conv_input_stats_{n}{suffix}.npz"
    if path.exists() and not force:
        z = np.load(path)
        names = sorted({k.rsplit("|", 1)[0] for k in z.files})
        return {k: (z[k + "|mu"], z[k + "|ms"]) for k in names}

    m = onnx.load(str(source or prep_encoder()))
    convs = [n_ for n_ in m.graph.node if n_.op_type == "Conv"]
    for c in convs:
        m.graph.output.append(
            onnx.helper.make_tensor_value_info(c.input[0], onnx.TensorProto.FLOAT, None)
        )
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        m.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    out_names = [o.name for o in sess.get_outputs()]
    mu = {c.name: 0.0 for c in convs}
    ms = {c.name: 0.0 for c in convs}
    data = calibration_tensors()  # calib split only
    for i in range(n):
        x = np.ascontiguousarray(data[i : i + 1])
        o = dict(zip(out_names, sess.run(None, {ENCODER_INPUT: x})))
        for c in convs:
            a = o[c.input[0]]
            mu[c.name] = mu[c.name] + a.mean(axis=(0, 2, 3)) / n
            ms[c.name] = ms[c.name] + (a**2).mean(axis=(0, 2, 3)) / n
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{k}|mu": v for k, v in mu.items()} | {
        f"{k}|ms": v for k, v in ms.items()
    }
    np.savez(path, **arrays)
    return {k: (mu[k], ms[k]) for k in mu}


def round_weights(model, stats: dict, aware: bool = True, correct_bias: bool = True):
    """Replace every Conv weight in ``model`` (in place) with its on-grid INT8 version."""
    from onnx import numpy_helper

    init = {i.name: i for i in model.graph.initializer}
    report = {"convs": 0, "channels": 0, "clipped_channels": 0, "bias_corrected": 0}
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        group = next((a.i for a in node.attribute if a.name == "group"), 1)
        mu, msq = stats[node.name]
        w = numpy_helper.to_array(init[node.input[1]]).astype(np.float32)
        wq, clipped = round_conv(w, group, msq if aware else None)
        init[node.input[1]].CopyFrom(numpy_helper.from_array(wq, node.input[1]))
        report["convs"] += 1
        report["channels"] += w.shape[0]
        report["clipped_channels"] += int(clipped)
        if correct_bias and len(node.input) > 2 and node.input[2]:
            b = numpy_helper.to_array(init[node.input[2]]).astype(np.float32)
            b = b - bias_shift(w, wq, group, mu)
            init[node.input[2]].CopyFrom(numpy_helper.from_array(b, node.input[2]))
            report["bias_corrected"] += 1
    return report


def quantize_weight(w: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Per-output-channel symmetric INT8 at clip level ``clip`` [C_out]; returns dequantized."""
    s = (clip / 127.0).reshape(-1, *[1] * (w.ndim - 1)).astype(np.float32)
    s[s == 0] = 1.0
    return (np.clip(np.round(w / s), -127, 127) * s).astype(np.float32)


def round_conv(w: np.ndarray, group: int, msq: np.ndarray | None = None):
    """Best clip level per output channel. ``msq`` (E[x^2] per input channel) weights the error.

    Returns (dequantized weights, number of channels clipped below max|w|).
    """
    c_out, cin_per_g = w.shape[0], w.shape[1]
    if msq is None:
        e = np.ones_like(w)
    else:
        cout_per_g = c_out // group
        e = np.empty_like(w)
        for g in range(group):
            chans = msq[g * cin_per_g : (g + 1) * cin_per_g]
            e[g * cout_per_g : (g + 1) * cout_per_g] = chans.reshape(1, -1, 1, 1)
    amax = np.abs(w).reshape(c_out, -1).max(1)
    best, best_err, best_r = None, None, np.ones(c_out)
    for r in CLIP_RATIOS:
        wq = quantize_weight(w, amax * r)
        err = (((wq - w) ** 2) * e).reshape(c_out, -1).sum(1)
        if best is None:
            best, best_err = wq.copy(), err
            continue
        better = err < best_err
        best[better], best_err[better], best_r[better] = wq[better], err[better], r
    return best, (best_r < 1.0).sum()


def bias_shift(w: np.ndarray, wq: np.ndarray, group: int, mu: np.ndarray) -> np.ndarray:
    """Mean output change from rounding: sum_{i,k} (wq - w)[c, i, k] * mu_i, per output channel.

    Assumes each input channel's mean is spatially constant (zero padding at borders is ignored).
    """
    c_out, cin_per_g = w.shape[0], w.shape[1]
    cout_per_g = c_out // group
    d = (wq - w).sum(axis=(2, 3))  # [C_out, C_in / group]
    shift = np.empty(c_out, dtype=np.float32)
    for g in range(group):
        rows = slice(g * cout_per_g, (g + 1) * cout_per_g)
        shift[rows] = d[rows] @ mu[g * cin_per_g : (g + 1) * cin_per_g]
    return shift
