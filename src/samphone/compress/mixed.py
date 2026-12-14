# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Rung 5: sensitivity scan + mixed precision.

What: find the layers whose 8-bit activations hurt most, run those in FP32, keep everything
else INT8. Builds on the bias-corrected W8A8 setup, whose remaining loss is all in the
8-bit activations.

How:
- Source: ``bias_correction.corrected_encoder()``, the FP32 model with on-grid, bias-corrected
  weights, quantized with int8_static's cached Percentile ranges.
- Scan, "leave one in": quantize ONE Conv/MatMul layer's activations (everything else FP32) and
  measure how far the masks move from FP32's. That isolates each layer's damage. An earlier scan used
  "leave one out" (all INT8 but one), where 76 other error sources hide any single fix.
- Curve: keep the k most damaging layers in FP32, for k = 0, 1, 2, 4, ...
- Kept layers still store INT8 weights: their on-grid FP32 weights are swapped for INT8 +
  a weight-only DequantizeLinear (lossless), so the file stays ~4x smaller. What keeping a layer
  costs is speed: its math runs in FP32. ``fp32_mac_share`` tracks how much compute that is.
- Choices use repro images only: mask agreement vs FP32 on ``N_SCAN_IMAGES`` repro
  images, then repro mIoU for the chosen k. Eval only for the final number.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np

from ..config import CACHE_DIR
from .common import BASE_DECODER, BASE_ENCODER, MODEL, build_once

METHOD = "mixed"
# Chosen on the repro split: the 32 most damaging layers, skipping any layer with
# more than 3% of the MACs (the four neck spatial convs, 6.9% each). "-nr" also never keeps a
# conv that feeds a Resize in FP32: the neck's bicubic upsampling is ~30x faster on UINT8 input
# (per-operator profile), and a kept conv leaves its Resize in FP32.
CHOICES = {
    "w8a8-bc-mixed-k32": {"k": 32, "max_mac_share": 0.03},
    "w8a8-bc-mixed-k32-nr": {
        "k": 32,
        "max_mac_share": 0.03,
        "skip_resize_inputs": True,
    },
    # control: k28 without SmoothQuant (does SmoothQuant make k28 work?)
    "w8a8-bc-mixed-k28-nr": {
        "k": 28,
        "max_mac_share": 0.03,
        "skip_resize_inputs": True,
    },
}
VARIANTS = list(CHOICES)
TIMED = True
GRAPH_OPT = "all"  # time with ORT's QDQ fusion on
N_SCAN_IMAGES = 8
WORK_DIR = CACHE_DIR / "mixed"
SCAN_FILE = Path(__file__).resolve().parents[3] / "results" / "mixed_scan.json"
OP_TYPES = ["Conv", "MatMul"]


# ---- building --------------------------------------------------------------------------------


def build(
    variant: str = VARIANTS[0],
    keep_fp32: list[str] | None = None,
    force: bool = False,
) -> Path:
    """Bias-corrected W8A8 with some layers in FP32: ``keep_fp32``, or the variant's CHOICES."""
    choice = CHOICES.get(variant, {})
    if keep_fp32 is None:
        keep_fp32 = select(**choice)
    return build_once(
        variant,
        functools.partial(_make, keep_fp32=keep_fp32),
        force=force,
        method=METHOD,
        settings={
            "source": "bias_correction.corrected_encoder() (aclip + bc)",
            "activation_type": "QUInt8",
            "calibrate_method": "Percentile (int8_static cache)",
            "selection": choice or "explicit list",
            "scan": SCAN_FILE.name,
            "kept_fp32": keep_fp32,
            "kept_weights": "INT8 + weight-only DequantizeLinear",
        },
    )


def _make(
    out: Path,
    keep_fp32: list[str],
    source: Path | None = None,
    ranges: Path | None = None,
    kept_activation: str = "fp32",
) -> None:
    """W8A8 QDQ of ``source`` (default: the bias-corrected encoder); ``keep_fp32`` are the
    sensitive layers.

    ``kept_activation`` says what those layers get:
      "fp32"     excluded from quantization: FP32 math, INT8-stored weights;
      "QUInt16"  quantized like the rest, but their activation inputs are 16-bit. Every
                 layer then runs on Q/DQ, which phone NPUs can run end to end; laptop CPUs have no
                 16-bit kernels, so it isn't faster there.
    ``ranges`` is an existing Percentile range cache (default: int8_static's). smoothquant passes
    its own source and ranges.
    """
    import onnx
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    from . import int8_static
    from .bias_correction import corrected_encoder

    src = str(source or corrected_encoder())
    extra = {"CalibTensorRangeSymmetric": False}
    if kept_activation == "fp32":
        exclude = list(keep_fp32)
    elif kept_activation == "QUInt16":
        exclude = []
        extra["TensorQuantOverrides"] = {
            t: [{"quant_type": QuantType.QUInt16}]
            for t in activation_inputs(
                onnx.load(src, load_external_data=False), keep_fp32
            )
        }
    else:
        raise ValueError(
            f"kept_activation must be 'fp32' or 'QUInt16', got {kept_activation!r}"
        )
    quantize_static(
        src,
        out,
        None,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=OP_TYPES,
        nodes_to_exclude=exclude,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Percentile,
        calibration_cache_path=str(ranges or int8_static.ranges_cache("Percentile")),
        extra_options=extra,
    )
    if exclude:
        model = onnx.load(str(out))
        weights_to_int8(model, exclude)
        onnx.save(model, str(out))


def activation_inputs(model, nodes: list[str]) -> list[str]:
    """The activation tensors around these Conv / MatMul nodes: their non-initializer inputs and
    their outputs. Both must be 16-bit for "QUInt16" kept layers: ORT quantizes outputs too, and
    the sensitivity scan measured each layer with input and output quantized."""
    init = {i.name for i in model.graph.initializer}
    wanted = set(nodes)
    out = []
    for n in model.graph.node:
        if n.name in wanted:
            k = (
                2 if n.op_type == "MatMul" else 1
            )  # MatMul: both inputs; Conv: the data input
            for t in [*n.input[:k], n.output[0]]:
                if t and t not in init and t not in out:
                    out.append(t)
    return out


def weights_to_int8(model, nodes: list[str]) -> int:
    """Store the (on-grid) FP32 weights of these Conv nodes as INT8 + DequantizeLinear, in place.

    Lossless only for weights already on ORT's per-channel grid (bias_correction does that).
    Returns how many weights were converted.
    """
    from onnx import helper, numpy_helper

    init = {i.name: i for i in model.graph.initializer}
    wanted, done = set(nodes), 0
    new_nodes = []
    for node in model.graph.node:
        if node.name in wanted and node.op_type == "Conv" and node.input[1] in init:
            name = node.input[1]
            w = numpy_helper.to_array(init[name]).astype(np.float32)
            s = np.abs(w).reshape(w.shape[0], -1).max(1) / 127.0
            s[s == 0] = 1.0
            q = np.round(w / s.reshape(-1, 1, 1, 1))
            assert np.allclose(
                q * s.reshape(-1, 1, 1, 1), w, rtol=1e-5, atol=1e-7
            ), f"{name} is not on the INT8 grid; weights_to_int8 would change it"
            model.graph.initializer.remove(init[name])
            model.graph.initializer.extend(
                [
                    numpy_helper.from_array(q.astype(np.int8), name + "_w8"),
                    numpy_helper.from_array(s.astype(np.float32), name + "_w8_scale"),
                    numpy_helper.from_array(
                        np.zeros(len(s), np.int8), name + "_w8_zero"
                    ),
                ]
            )
            new_nodes.append(
                helper.make_node(
                    "DequantizeLinear",
                    [name + "_w8", name + "_w8_scale", name + "_w8_zero"],
                    [name + "_w8_dq"],
                    name=name + "_w8_DequantizeLinear",
                    axis=0,
                )
            )
            node.input[1] = name + "_w8_dq"
            done += 1
    # DQ nodes first keeps the graph topologically sorted (their inputs are initializers)
    nodes_now = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes + nodes_now)
    return done


# ---- scanning --------------------------------------------------------------------------------


def candidates() -> list[str]:
    """Every Conv / MatMul node in the prepped encoder, in graph order."""
    import onnx

    from .common import prep_encoder

    m = onnx.load(str(prep_encoder()), load_external_data=False)
    return [n.name for n in m.graph.node if n.op_type in OP_TYPES]


def mac_share() -> dict[str, float]:
    """{node: share of the encoder's Conv + MatMul MACs}, from inferred shapes."""
    import onnx

    from .common import prep_encoder

    m = onnx.load(str(prep_encoder()))
    m = onnx.shape_inference.infer_shapes(m)
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in [*m.graph.value_info, *m.graph.input, *m.graph.output]
    }
    shapes |= {i.name: list(i.dims) for i in m.graph.initializer}
    macs = {}
    for n in m.graph.node:
        if n.op_type == "Conv":
            w, y = shapes[n.input[1]], shapes[n.output[0]]
            macs[n.name] = int(np.prod(w)) * y[2] * y[3]
        elif n.op_type == "MatMul":
            a, b = shapes[n.input[0]], shapes[n.input[1]]
            macs[n.name] = int(np.prod(a)) * b[-1]
    tot = sum(macs.values())
    return {k: v / tot for k, v in macs.items()}


class MaskAgreement:
    """Mean mask IoU vs FP32 on the first ``n_images`` repro images; FP32 masks computed once."""

    def __init__(self, n_images: int = N_SCAN_IMAGES):
        import os

        from .. import coco as C
        from ..accuracy import _prompt_kwargs
        from ..preprocess import load_rgb
        from ..profile import PhoneProfile
        from .common import load_coco

        self._prompt_kwargs = _prompt_kwargs
        self.opts = PhoneProfile(
            threads=os.cpu_count(), graph_optimization="all"
        ).session_options()
        coco = load_coco()
        ids = C.load_split("repro")[:n_images]  # repro only
        self.images = [load_rgb(p) for p in C.fetch_images(coco, ids)]
        self.objects = [
            [(a, coco.annToMask(a).astype(bool)) for a in C.instances(coco, i)]
            for i in ids
        ]
        self.ref = self._masks(BASE_ENCODER)

    def _masks(self, encoder) -> list[dict]:
        from ..sam_onnx import OnnxSam

        sam = OnnxSam(
            MODEL,
            encoder_path=encoder,
            decoder_path=BASE_DECODER,
            session_options=self.opts,
        )
        out = []
        for img, objs in zip(self.images, self.objects):
            sam.set_image(img)
            for ann, gt in objs:
                out.append(
                    {
                        p: sam.predict(
                            **self._prompt_kwargs(p, ann, gt), multimask=True
                        )
                        for p in ("box", "point")
                    }
                )
        return out

    def __call__(self, encoder) -> dict:
        from ..metrics import mask_iou

        got = self._masks(encoder)
        s = {
            p: float(np.mean([mask_iou(g[p], r[p]) for g, r in zip(got, self.ref)]))
            for p in ("box", "point")
        }
        return {**s, "mean": (s["box"] + s["point"]) / 2}

    @property
    def n_objects(self) -> int:
        return len(self.ref)


def sensitivity(
    n_images: int = N_SCAN_IMAGES,
    ks=(0, 1, 2, 4, 6, 8, 12, 16, 24, 32),
    out: Path = SCAN_FILE,
    log=print,
    source: Path | None = None,
    ranges: Path | None = None,
    source_name: str = "w8a8-percentile-aclip-bc",
) -> dict:
    """Leave-one-in scan + keep-top-k curve. Saves to ``out`` as it goes; returns the result."""
    import time

    score = MaskAgreement(n_images)
    cands, share = candidates(), mac_share()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tmp = WORK_DIR / "scan.onnx"
    res = {
        "source": source_name,
        "n_images": n_images,
        "n_objects": score.n_objects,
        "split": "repro",
        "single": {},
        "curve": [],
    }
    log(f"{len(cands)} layers, {score.n_objects} objects on {n_images} repro images")
    for i, name in enumerate(cands):
        t = time.time()
        _make(
            tmp,
            keep_fp32=[c for c in cands if c != name],
            source=source,
            ranges=ranges,
        )
        s = score(tmp)
        res["single"][name] = {**s, "damage": 1 - s["mean"], "mac_share": share[name]}
        out.write_text(json.dumps(res, indent=1))
        log(
            f"single {i + 1}/{len(cands)} damage {1 - s['mean']:.4f}  {_short(name)}  ({time.time() - t:.0f}s)"
        )
    order = sorted(cands, key=lambda n: -res["single"][n]["damage"])
    res["ranking"] = order
    out.write_text(json.dumps(res, indent=1))  # saved even when ks is empty
    for k in ks:
        keep = order[:k]
        _make(tmp, keep_fp32=keep, source=source, ranges=ranges)
        s = score(tmp)
        row = {
            "k": k,
            "size_mb": round(tmp.stat().st_size / 2**20, 2),
            "fp32_mac_share": round(sum(share[n] for n in keep), 4),
            **{a: round(b, 4) for a, b in s.items()},
        }
        res["curve"].append(row)
        out.write_text(json.dumps(res, indent=1))
        log("curve " + json.dumps(row))
    return res


def load_ranking(path: Path = SCAN_FILE) -> list[str]:
    """Most damaging layers first, from a saved scan."""
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run mixed.sensitivity() first")
    return json.loads(path.read_text())["ranking"]


def select(
    k: int,
    max_mac_share: float = 1.0,
    skip_resize_inputs: bool = False,
    path: Path = SCAN_FILE,
) -> list[str]:
    """The k most damaging layers of a saved scan, skipping layers above ``max_mac_share`` and,
    with ``skip_resize_inputs``, convs whose output feeds a Resize."""
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run mixed.sensitivity() first")
    scan = json.loads(path.read_text())
    single = scan["single"]
    skip = resize_feeders() if skip_resize_inputs else set()
    ok = [
        n
        for n in scan["ranking"]
        if single[n]["mac_share"] <= max_mac_share and n not in skip
    ]
    return ok[:k]


def resize_feeders() -> set[str]:
    """Conv / MatMul nodes whose output goes straight into a Resize."""
    import onnx

    from .common import prep_encoder

    m = onnx.load(str(prep_encoder()), load_external_data=False)
    resize_inputs = {n.input[0] for n in m.graph.node if n.op_type == "Resize"}
    return {
        n.name
        for n in m.graph.node
        if n.op_type in OP_TYPES and n.output[0] in resize_inputs
    }


def _short(name: str) -> str:
    return name.replace("/enc/backbone/", "").replace("/enc/", "")
