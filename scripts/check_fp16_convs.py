#!/usr/bin/env python
# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Why do the long convs break in FP16 on a GPU: overflow, or lost precision? (GPU ladder)

FP16's largest value is 65,504 and it keeps about 3 significant digits. A conv adds up K
products per output (K = in-channels / groups x kh x kw, its "reduction"). If the GPU adds them
up in FP16, two things can go wrong as K grows:

- **overflow**: an output, or a running sum partway through, exceeds 65,504 and becomes inf;
- **lost precision**: each FP16 addition rounds, and the rounding errors pile up with K.

This script takes each of the encoder's 69 convs, with its real input captured from the FP32
model on calibration images (never eval), and computes it four ways:

- ``ref``: float64;
- ``store16``: inputs and weights rounded to FP16, summed in FP32, output rounded to FP16
  (what a GPU does if it accumulates in FP32);
- ``acc16_seq``: products summed in FP16, 4 at a time, then a running FP16 sum over K/4
  (a vec4 inner loop accumulating in FP16);
- ``acc16_pair``: products summed in FP16 as a pairwise tree (the most accurate FP16 sum).

For each it reports the relative error ||y - ref|| / ||ref||, how many outputs became inf, the
largest |output| and the largest |running sum| seen in ``acc16_seq``. Overflow shows up as inf
counts and running sums near 65,504; lost precision as an error that grows with K in the
``acc16`` columns but not in ``store16``.

    uv run --group torch scripts/check_fp16_convs.py            # 4 calibration images

Writes ``results/fp16_convs/<session>.json`` and ``.md``. An analysis: nothing goes to results.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from samphone.coco import fetch_images, image_path, load_coco, load_split  # noqa: E402
from samphone.preprocess import load_rgb, preprocess_image  # noqa: E402
from samphone.results import SESSION_ID  # noqa: E402

FP32 = REPO / "models" / "l0_encoder.fp32_static.onnx"
FP16_MAX = 65504.0
LONG_FROM = 1024  # G3b's rule: convs with K >= this run in FP32 (webgpu.FP32_CONV_FROM)
CH = 8  # outputs per chunk when forming the FP16 products (memory)


def capture(model_path: Path, images: list[np.ndarray]):
    """Each conv's attributes, weight and bias, and its FP32 input on every image."""
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    m = onnx.load(str(model_path))
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    convs = []
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
        convs.append(
            {
                "name": n.name,
                "x": n.input[0],
                "w": init[n.input[1]],
                "b": init[n.input[2]] if len(n.input) > 2 and n.input[2] else None,
                "stride": list(a.get("strides", [1, 1])),
                "pad": list(a.get("pads", [0, 0, 0, 0])),
                "dil": list(a.get("dilations", [1, 1])),
                "groups": int(a.get("group", 1)),
            }
        )
    known = {o.name for o in m.graph.output}
    for c in convs:
        if c["x"] not in known:
            m.graph.output.append(onnx.helper.make_empty_tensor_value_info(c["x"]))
            known.add(c["x"])
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        m.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    names = [o.name for o in sess.get_outputs()]
    inp = sess.get_inputs()[0].name
    for c in convs:
        c["inputs"] = []
    for x in images:
        outs = dict(zip(names, sess.run(names, {inp: x})))
        for c in convs:
            c["inputs"].append(outs[c["x"]])
    return convs


def columns(c, x):
    """im2col: (groups, K, L) patches and (groups, out_per_group, K) weights, float64."""
    import torch
    import torch.nn.functional as F

    w, g = c["w"], c["groups"]
    pt, pl, pb, pr = c["pad"]
    xt = torch.from_numpy(x.astype(np.float64))
    xt = F.pad(xt, (pl, pr, pt, pb))
    kh, kw = w.shape[2:]
    cols = F.unfold(
        xt, (kh, kw), dilation=c["dil"], stride=c["stride"]
    )  # 1, C*kh*kw, L
    cin_g = w.shape[1]
    cols = cols.reshape(g, cin_g * kh * kw, -1)
    wm = torch.from_numpy(w.astype(np.float64)).reshape(g, w.shape[0] // g, -1)
    return wm, cols


def f16(t):
    return t.to(__import__("torch").float16)


def compute(c, x, max_l: int = 1024):
    """The four versions of one conv on one input (a sample of output positions if large)."""
    import torch

    wm, cols = columns(c, x)
    g, K, L = cols.shape
    if L > max_l:  # same positions for every mode
        idx = torch.from_numpy(np.random.default_rng(0).choice(L, max_l, replace=False))
        cols = cols[:, :, idx]
    b = c["b"]
    bias = (
        torch.from_numpy(b.astype(np.float64)).reshape(g, -1, 1)
        if b is not None
        else torch.zeros(g, wm.shape[1], 1, dtype=torch.float64)
    )
    ref = wm @ cols + bias
    w16, x16, b16 = f16(wm), f16(cols), f16(bias)
    store16 = f16(w16.double() @ x16.double() + b16.double())
    # products per output: (g, out, K, L) in FP16 -- done in chunks over outputs to bound memory
    seq_out, pair_out, max_run = [], [], 0.0
    pad = (-K) % 4
    for o0 in range(0, wm.shape[1], CH):
        p = w16[:, o0 : o0 + CH, :, None] * x16[:, None, :, :]  # FP16 products
        if pad:
            p = torch.cat(
                [p, torch.zeros(*p.shape[:2], pad, p.shape[3], dtype=p.dtype)], 2
            )
        q = p.reshape(*p.shape[:2], -1, 4, p.shape[3])
        d4 = ((q[:, :, :, 0] + q[:, :, :, 1]) + q[:, :, :, 2]) + q[:, :, :, 3]  # FP16
        s = b16[:, o0 : o0 + CH].expand(-1, -1, d4.shape[3]).clone()
        for k in range(d4.shape[2]):
            s = s + d4[:, :, k]  # FP16 running sum
            m = s.float().abs()
            max_run = max(
                max_run,
                (
                    float(m[torch.isfinite(m)].max())
                    if torch.isfinite(m).any()
                    else float("inf")
                ),
            )
        seq_out.append(s)
        t = p
        while t.shape[2] > 1:  # pairwise tree in FP16
            if t.shape[2] % 2:
                t = torch.cat(
                    [t, torch.zeros(*t.shape[:2], 1, t.shape[3], dtype=t.dtype)], 2
                )
            t = t[:, :, 0::2] + t[:, :, 1::2]
        pair_out.append(t[:, :, 0] + b16[:, o0 : o0 + CH])
    acc16_seq = torch.cat(seq_out, 1)
    acc16_pair = torch.cat(pair_out, 1)
    return (
        ref,
        {"store16": store16, "acc16_seq": acc16_seq, "acc16_pair": acc16_pair},
        max_run,
    )


def rel_err(y, ref):
    import torch

    y = y.double()
    fin = torch.isfinite(y)
    n_inf = int((~fin).sum())
    e = torch.where(fin, y - ref, torch.zeros_like(ref))
    return float(e.norm() / ref.norm()), n_inf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", type=int, default=4, help="calibration images to use")
    ap.add_argument("--fp32", type=Path, default=FP32)
    args = ap.parse_args()

    ids = load_split("calib")[: args.images]
    coco = load_coco()
    fetch_images(coco, ids)
    imgs = [preprocess_image(load_rgb(image_path(coco, i)), 512) for i in ids]
    convs = capture(args.fp32, imgs)
    rows = []
    for c in convs:
        w = c["w"]
        K = w.shape[1] * w.shape[2] * w.shape[3]
        r = {
            "name": c["name"],
            "K": int(K),
            "out": int(w.shape[0]),
            "groups": c["groups"],
            "long": K >= LONG_FROM,
            "max_abs_in": 0.0,
            "max_abs_out": 0.0,
            "max_run": 0.0,
        }
        errs = {k: [] for k in ("store16", "acc16_seq", "acc16_pair")}
        infs = {k: 0 for k in errs}
        for x in c["inputs"]:
            ref, ys, mr = compute(c, x)
            r["max_abs_in"] = max(r["max_abs_in"], float(np.abs(x).max()))
            r["max_abs_out"] = max(r["max_abs_out"], float(ref.abs().max()))
            r["max_run"] = max(r["max_run"], mr)
            for k, y in ys.items():
                e, n = rel_err(y, ref)
                errs[k].append(e)
                infs[k] += n
        for k in errs:
            r[f"err_{k}"] = float(np.mean(errs[k]))
            r[f"inf_{k}"] = infs[k]
        rows.append(r)
        print(
            f"K={K:5d} {'LONG' if r['long'] else '    '} out|max| {r['max_abs_out']:9.1f} "
            f"run|max| {r['max_run']:9.1f}  err store16 {r['err_store16']:.1e} "
            f"seq {r['err_acc16_seq']:.1e} pair {r['err_acc16_pair']:.1e}  "
            f"inf {infs['store16']}/{infs['acc16_seq']}/{infs['acc16_pair']}  {c['name']}",
            flush=True,
        )

    out = REPO / "results" / "fp16_convs"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{SESSION_ID}.json").write_text(
        json.dumps(
            {"session": SESSION_ID, "images": ids, "fp16_max": FP16_MAX, "convs": rows},
            indent=1,
        )
    )

    def agg(sel, key):
        v = [r[key] for r in rows if sel(r)]
        return np.median(v), max(v)

    lines = [
        f"# FP16 in the encoder's convs (session {SESSION_ID}, calibration images {ids})",
        "",
        "Relative error vs float64 (median / max over convs), inf outputs, and the largest value seen.",
        "",
        "| Convs | n | store16 err | acc16_seq err | acc16_pair err | inf (store/seq/pair) | max output | max running sum |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, sel in (
        ("short (K < 1024)", lambda r: not r["long"]),
        ("long (K >= 1024)", lambda r: r["long"]),
    ):
        n = sum(1 for r in rows if sel(r))
        cells = [
            f"{agg(sel, k)[0]:.1e} / {agg(sel, k)[1]:.1e}"
            for k in ("err_store16", "err_acc16_seq", "err_acc16_pair")
        ]
        inf = "/".join(
            str(sum(r[f"inf_{k}"] for r in rows if sel(r)))
            for k in ("store16", "acc16_seq", "acc16_pair")
        )
        lines.append(
            f"| {label} | {n} | {' | '.join(cells)} | {inf} | {agg(sel, 'max_abs_out')[1]:.0f} | {agg(sel, 'max_run')[1]:.0f} |"
        )
    (out / f"{SESSION_ID}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out / SESSION_ID}.json and .md")


if __name__ == "__main__":
    main()
