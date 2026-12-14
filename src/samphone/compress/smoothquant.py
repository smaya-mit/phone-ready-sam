# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""OPTIONAL rung: SmoothQuant before INT8, implemented here.

What: some conv inputs have a few channels with much wider ranges than the rest (up to 26x in
L0's worst layers), so one per-tensor INT8 scale leaves the narrow channels only a few levels.
SmoothQuant divides each input channel i by s_i and multiplies the weights that read it by s_i:
the math is unchanged, but the activation's channels become even.
    s_i = max|x_i|^alpha / max|w_:,i|^(1 - alpha)
alpha moves difficulty from activations (alpha=1: activations fully even) to weights.

How it plugs in here:
- The division is a per-channel Mul inserted before each smoothed conv (the conv inputs follow a
  GELU, so it can't be folded into the previous layer). The Mul runs in FP32, before the Q.
- Depthwise convs: each output channel reads one input channel and weights are quantized per
  output channel, so the weight side absorbs s exactly. They use ``dw_alpha`` (default 1.0:
  fully even inputs at no weight cost).
- MatMuls aren't smoothed: both of L0's MatMul inputs are activations. The first conv (reads the
  image) isn't either: its input is already even.
- Then the trunk's pipeline on the smoothed model: on-grid weights + bias correction, a FRESH
  Percentile calibration (smoothing changes the ranges), W8A8 QDQ. ``keep_fp32`` gives mixed
  versions (mixed.py's builder).

Why not ORT's built-in SmoothQuant: quantize_static(extra_options={"SmoothQuant": True})
imports neural_compressor.adaptor, which neural-compressor 3.x removed, and 2.6 downgrades numpy
2.4.6 -> 1.26.4 (breaks the Colab pins) and fails to import.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np

from ..config import CACHE_DIR, RESULTS_DIR
from .common import ENCODER_INPUT, build_once

METHOD = "smoothquant"
# alpha 0.5 (best all-INT8 point agreement). "fold": 1/s folded into GELU / producer
# convs where possible, an inserted Mul elsewhere; "fold_only": unfoldable convs not smoothed.
# The mixed ones keep the same layers in FP32 as mixed's -k32-nr.
_K32_NR = {"k": 32, "max_mac_share": 0.03, "skip_resize_inputs": True}
CHOICES = {
    "w8a8-bc-sq": {"alpha": 0.5, "fold": "fold"},
    "w8a8-bc-sq-fold-mixed-k32-nr": {"alpha": 0.5, "fold": "fold", **_K32_NR},
    "w8a8-bc-sq-foldonly-mixed-k32-nr": {"alpha": 0.5, "fold": "fold_only", **_K32_NR},
    # candidate: fewer FP32 layers (faster), chosen from the agreement curve
    "w8a8-bc-sq-foldonly-mixed-k28-nr": {
        "alpha": 0.5,
        "fold": "fold_only",
        **_K32_NR,
        "k": 28,
    },
    # the headline's layer set, but the 28 sensitive layers get 16-bit activations
    # instead of FP32 (an all-Q/DQ model a phone NPU could run end to end)
    "w8a8-bc-sq-foldonly-a16-k28-nr": {
        "alpha": 0.5,
        "fold": "fold_only",
        **_K32_NR,
        "k": 28,
        "kept_activation": "QUInt16",
    },
    # layers re-ranked by a sensitivity scan on the smoothed model itself
    # (results/mixed_scan_sq.json); k=24 is the smallest k matching the headline's agreement
    "w8a8-bc-sq-foldonly-rescan-k24-nr": {
        "alpha": 0.5,
        "fold": "fold_only",
        **_K32_NR,
        "k": 24,
        "scan": "mixed_scan_sq.json",
    },
    # a layer-type rule instead of the scan. The 24 Conv/MatMul layers of the attention
    # modules (context_module) keep FP32 activations; same base as the headline (V4-attn).
    "w8a8-bc-sq-foldonly-attn24": {
        "alpha": 0.5,
        "fold": "fold_only",
        "layers": "attention",
    },
}
VARIANTS = list(CHOICES)
TIMED = True
GRAPH_OPT = "all"  # time with ORT's QDQ fusion on
OPTIONAL = True
N_ABSMAX = 20  # calibration images for the channel ranges
N_CALIB = 300
WORK_DIR = CACHE_DIR / "smoothquant"


def attention_layers() -> list[str]:
    """The Conv / MatMul nodes inside the attention modules: 24 in L0."""
    import onnx

    from .common import prep_encoder
    from .mixed import OP_TYPES

    m = onnx.load(str(prep_encoder()), load_external_data=False)
    names = [
        n.name
        for n in m.graph.node
        if n.op_type in OP_TYPES and "context_module" in n.name
    ]
    assert len(names) == 24, len(names)
    return names


def setup_check() -> dict:
    """Readiness checks. Our own implementation needs nothing extra, so it is always ready."""
    return {
        "ready": True,
        "implementation": "samphone (own); ORT's built-in path is unusable here",
    }


def build(variant: str = VARIANTS[0], force: bool = False) -> Path:
    from . import mixed

    c = dict(CHOICES[variant])
    sel = {
        k: c.pop(k)
        for k in ("k", "max_mac_share", "skip_resize_inputs", "scan")
        if k in c
    }
    scan = {"path": RESULTS_DIR / sel["scan"]} if "scan" in sel else {}
    keep = (
        mixed.select(**{k: v for k, v in sel.items() if k != "scan"}, **scan)
        if sel
        else []
    )
    if c.pop("layers", None) == "attention":
        keep = attention_layers()
        sel = {"rule": "attention modules (context_module)"}
    return build_once(
        variant,
        functools.partial(_make, keep_fp32=keep, **c),
        force=force,
        method=METHOD,
        settings={
            **c,
            "selection": sel or None,
            "kept_fp32": keep,
            "dw_alpha": 1.0,
            "absmax_images": f"calib[0:{N_ABSMAX}]",
            "then": "on-grid weights + bias correction, fresh Percentile calibration",
            "n_calib": N_CALIB,
        },
    )


def _make(
    out: Path,
    alpha: float,
    keep_fp32: list[str],
    dw_alpha=1.0,
    n_calib=N_CALIB,
    fold: str = "none",
    kept_activation: str = "fp32",
):
    from . import mixed

    src, ranges = prepared(alpha, dw_alpha, n_calib, fold)
    mixed._make(
        out, keep_fp32, source=src, ranges=ranges, kept_activation=kept_activation
    )


def prepared(
    alpha: float, dw_alpha: float = 1.0, n_calib: int = N_CALIB, fold: str = "none"
):
    """(smoothed + bias-corrected FP32 model, its Percentile range cache), built once."""
    from .bias_correction import corrected_encoder

    name = _name(alpha, dw_alpha, fold)
    corrected = corrected_encoder(
        source=smoothed_encoder(alpha, dw_alpha, fold=fold), name=name
    )
    return corrected, calibrate(corrected, name, n_calib)


def _name(alpha, dw_alpha, fold="none"):
    tag = f"sq{alpha:g}_dw{dw_alpha:g}".replace(".", "p")
    return tag if fold == "none" else f"{tag}_{fold}"


# ---- smoothing ----------------------------------------------------------------------------------


def smoothed_encoder(
    alpha: float, dw_alpha: float = 1.0, force: bool = False, fold: str = "none"
) -> Path:
    """FP32 prepped encoder with SmoothQuant applied (mathematically equivalent)."""
    import onnx

    from .common import prep_encoder

    out = WORK_DIR / f"l0_encoder.fp32_{_name(alpha, dw_alpha, fold)}.onnx"
    if out.exists() and not force:
        return out
    model = onnx.load(str(prep_encoder()))
    report = smooth(model, input_absmax(), alpha, dw_alpha, fold)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    print(
        f"wrote {out}: smoothed {report['smoothed']} convs ({report['depthwise']} depthwise), "
        f"{report['folded']} folded, {report['mul']} with an inserted Mul"
    )
    return out


def smooth(
    model, absmax: dict, alpha: float, dw_alpha: float = 1.0, fold: str = "none"
) -> dict:
    """Apply SmoothQuant to the Convs in ``model`` (in place), except those reading a graph input.

    ``absmax``: {conv node name: max |input| per input channel}.
    ``fold`` says where the division by s goes:
      "none"       an inserted per-channel Mul before every smoothed conv;
      "fold"       folded into the producer when it can be (GELU's final ``Mul(0.5, .)``, or a
                   Conv with no activation in between), and only if this conv is the tensor's
                   only consumer; an inserted Mul otherwise;
      "fold_only"  as "fold", but convs that can't be folded aren't smoothed (no extra ops).
    """
    from onnx import helper, numpy_helper

    init = {i.name: i for i in model.graph.initializer}
    graph_inputs = {i.name for i in model.graph.input}
    producer = {o: n for n in model.graph.node for o in n.output}
    n_consumers = {}
    for n in model.graph.node:
        for i in n.input:
            n_consumers[i] = n_consumers.get(i, 0) + 1
    report = {"smoothed": 0, "depthwise": 0, "folded": 0, "mul": 0, "scales": {}}
    new_nodes = {}
    for node in list(model.graph.node):
        if node.op_type != "Conv" or node.input[0] in graph_inputs:
            continue
        target = (
            _fold_target(node, producer, n_consumers, init) if fold != "none" else None
        )
        if target is None and fold == "fold_only":
            continue
        group = next((a.i for a in node.attribute if a.name == "group"), 1)
        w = numpy_helper.to_array(init[node.input[1]]).astype(np.float32)
        depthwise = group > 1 and w.shape[1] == 1
        s = smooth_scales(w, group, absmax[node.name], dw_alpha if depthwise else alpha)
        init[node.input[1]].CopyFrom(
            numpy_helper.from_array(scale_weight(w, group, s), node.input[1])
        )
        inv = (1.0 / s).astype(np.float32)
        k = f"{node.name}_sq"
        if target is None:  # inserted Mul
            model.graph.initializer.append(
                numpy_helper.from_array(inv.reshape(1, -1, 1, 1), k + "_inv")
            )
            new_nodes[node.name] = helper.make_node(
                "Mul", [node.input[0], k + "_inv"], [k + "_out"], name=k + "_Mul"
            )
            node.input[0] = k + "_out"
            report["mul"] += 1
        elif target[0] == "mul_const":  # GELU's final Mul(c, .): c -> c / s per channel
            p, idx = target[1], target[2]
            c = numpy_helper.to_array(init[p.input[idx]]).astype(np.float32)
            new = numpy_helper.from_array(
                (c * inv.reshape(1, -1, 1, 1)).astype(np.float32), k + "_c"
            )
            model.graph.initializer.append(new)
            init[new.name] = new
            p.input[idx] = new.name
            report["folded"] += 1
        else:  # producer Conv: scale its output channels (weights rows and bias) by 1/s
            p = target[1]
            pw = numpy_helper.to_array(init[p.input[1]]).astype(np.float32)
            pw = pw * inv.reshape(-1, *[1] * (pw.ndim - 1))
            init[p.input[1]].CopyFrom(numpy_helper.from_array(pw, p.input[1]))
            if len(p.input) > 2 and p.input[2]:
                pb = numpy_helper.to_array(init[p.input[2]]).astype(np.float32) * inv
                init[p.input[2]].CopyFrom(numpy_helper.from_array(pb, p.input[2]))
            report["folded"] += 1
        report["smoothed"] += 1
        report["depthwise"] += int(depthwise)
        report["scales"][node.name] = float(s.max() / s.min())
    # insert each Mul right before its conv (keeps the graph topologically sorted)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    for n in nodes:
        if n.name in new_nodes:
            model.graph.node.append(new_nodes[n.name])
        model.graph.node.append(n)
    return report


def _fold_target(node, producer, n_consumers, init):
    """Where this conv's 1/s can be folded, or None: ("mul_const", Mul node, const input index)
    or ("conv", Conv node). Only when the conv is the tensor's sole consumer."""
    t = node.input[0]
    p = producer.get(t)
    if p is None or n_consumers.get(t, 0) != 1:
        return None
    if p.op_type == "Mul":
        for idx, name in enumerate(p.input):
            if name in init and int(np.prod(init[name].dims)) == 1:
                return ("mul_const", p, idx)
    if p.op_type == "Conv" and p.input[1] in init:
        return ("conv", p)
    return None


def smooth_scales(
    w: np.ndarray, group: int, amax: np.ndarray, alpha: float
) -> np.ndarray:
    """Per-input-channel s_i = amax_i^alpha / wmax_i^(1-alpha), normalized to geometric mean 1."""
    c_out, cin_per_g = w.shape[0], w.shape[1]
    cout_per_g = c_out // group
    wmax = np.empty(cin_per_g * group, dtype=np.float64)
    for g in range(group):
        rows = np.abs(w[g * cout_per_g : (g + 1) * cout_per_g])
        wmax[g * cin_per_g : (g + 1) * cin_per_g] = rows.max(axis=(0, 2, 3))
    a = np.maximum(amax.astype(np.float64), 1e-5 * amax.max() + 1e-12)
    wm = np.maximum(wmax, 1e-5 * wmax.max() + 1e-12)
    s = a**alpha / wm ** (1 - alpha)
    s = s / np.exp(np.log(s).mean())
    return s.astype(np.float32)


def scale_weight(w: np.ndarray, group: int, s: np.ndarray) -> np.ndarray:
    """W[:, i] *= s_i for global input channel i (handles grouped / depthwise convs)."""
    c_out, cin_per_g = w.shape[0], w.shape[1]
    cout_per_g = c_out // group
    out = w.copy()
    for g in range(group):
        rows = slice(g * cout_per_g, (g + 1) * cout_per_g)
        out[rows] *= s[g * cin_per_g : (g + 1) * cin_per_g].reshape(1, -1, 1, 1)
    return out


def input_absmax(n: int = N_ABSMAX, force: bool = False) -> dict:
    """{conv node name: max |input| per channel} on the first n calibration images."""
    import onnx
    import onnxruntime as ort

    from .common import calibration_tensors, prep_encoder

    path = WORK_DIR / f"conv_input_absmax_{n}.json"
    if path.exists() and not force:
        return {
            k: np.array(v, dtype=np.float32)
            for k, v in json.loads(path.read_text()).items()
        }
    m = onnx.load(str(prep_encoder()))
    convs = [c for c in m.graph.node if c.op_type == "Conv"]
    for t in {c.input[0] for c in convs}:
        m.graph.output.append(
            onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None)
        )
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        m.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    names = [o.name for o in sess.get_outputs()]
    data = calibration_tensors()
    amax = {}
    for i in range(n):
        o = dict(
            zip(
                names,
                sess.run(None, {ENCODER_INPUT: np.ascontiguousarray(data[i : i + 1])}),
            )
        )
        for c in convs:
            a = np.abs(o[c.input[0]]).max(axis=(0, 2, 3))
            amax[c.name] = np.maximum(amax.get(c.name, 0), a)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: v.tolist() for k, v in amax.items()}))
    return amax


# ---- calibration of the smoothed model ---------------------------------------------------------


def calibrate(model: Path, name: str, n_calib: int = N_CALIB) -> Path:
    """Percentile range cache for ``model`` (calib split only), computed once."""
    import tempfile

    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    from .common import CalibReader
    from .int8_static import SETTINGS, _slice_size

    cache = WORK_DIR / f"ranges_percentile_{name}_{n_calib}.cache"
    if cache.exists():
        return cache
    reader = CalibReader(n=n_calib)
    with tempfile.TemporaryDirectory() as d:
        quantize_static(
            str(model),
            str(Path(d) / "tmp.onnx"),
            reader,
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv", "MatMul"],
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.Percentile,
            calibration_cache_path=str(cache),
            extra_options={
                "CalibTensorRangeSymmetric": False,
                "CalibStridedMinMax": _slice_size(
                    len(reader), SETTINGS["histogram_slice"]
                ),
            },
        )
    return cache
