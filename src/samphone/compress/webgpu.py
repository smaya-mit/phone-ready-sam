# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""The headline for phone GPUs: what V4 becomes on WebGPU (onnxruntime-web).

Why: the headline (V4) was tuned on laptop CPUs. On WebGPU in onnxruntime-web 1.31.1
it runs, but every QuantizeLinear (84 of them) has no GPU kernel and falls back to the CPU,
so each INT8 layer costs a GPU -> CPU -> GPU round trip (encode about 1.45 s on the laptop's
GPU vs about 0.5 s for FP32). The GPU has no INT8 conv kernel either, so INT8 activations
can only be simulated there. Two GPU versions of V4:

- ``headline-webgpu``: V4's precision plan kept, with FP16 where V4 had FP32 (the TA's
  suggestion: attention and the other sensitive layers in floating point, the rest INT8).
  The 49 INT8 layers keep V4's INT8 activation grid: each QuantizeLinear -> DequantizeLinear
  pair becomes the same arithmetic in GPU ops, (clip(floor(x / s + 0.5) + z, 0, 255) - z) * s.
  Same weights, same activation rounding, so its accuracy is what V4 gives on a GPU.
- ``headline-webgpu-noact``: V4's weights (INT8, SmoothQuant folded, bias corrected) with
  every activation in FP16, i.e. no activation rounding. Shows what the rounding costs on a
  GPU, where it buys no speed.

Both then get ``webgpu_ready`` (the 3 bicubic Resizes and the 20 long-reduction convs in
FP32), the same treatment as the demo's GPU copy of w8-fp16-bc, and V4's INT32 conv
biases are stored as floats (``fold_bias_dq``). Weights stay INT8
(DequantizeLinear right before each conv), so the files are about V4's size.
"""

from __future__ import annotations

from pathlib import Path

from .common import build_once, encoder_path

METHOD = "webgpu"
VARIANTS = ["headline-webgpu", "headline-webgpu-noact"]
TIMED = (
    False  # GPU timing happens in the browser (demo/web/bench.html), not benchmark.py
)
OPSET = 21  # DequantizeLinear outputs FP16 only from opset 19
# A conv whose reduction (in-channels / groups x kh x kw) is at least this runs in FP32.
FP32_CONV_FROM = 1024


def _settings(variant: str) -> dict:
    from . import HEADLINE

    return {
        "source": f"{HEADLINE} (V4)",
        "activations": (
            "V4's INT8 grid kept, as GPU ops (Div, Add, Floor, Clip, Sub, Mul)"
            if variant == "headline-webgpu"
            else "FP16 everywhere (activation Q/DQ removed)"
        ),
        "compute": "FP16 (onnxruntime.transformers.float16, keep_io_types=True)",
        "fp32": f"3 bicubic Resizes + convs with reduction >= {FP32_CONV_FROM} (webgpu_ready)",
        "opset": OPSET,
    }


def build(variant: str = VARIANTS[0], force: bool = False) -> Path:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    return build_once(
        variant,
        lambda out: _make(variant, out),
        force=force,
        method=METHOD,
        settings=_settings(variant),
    )


def _make(variant: str, out: Path) -> None:
    import onnx
    from onnx import version_converter
    from onnxruntime.transformers import float16

    from . import HEADLINE

    src = encoder_path(HEADLINE)
    if not src.exists():
        raise SystemExit(f"{src} missing: build the headline first")
    m = onnx.load(str(src))
    n = activation_qdq(m, keep_grid=variant == "headline-webgpu")
    b = fold_bias_dq(m)
    print(f"{variant}: rewrote {n} activation Q/DQ pairs, folded {b} INT32 biases")
    m = version_converter.convert_version(m, OPSET)
    m = float16.convert_float_to_float16(m, keep_io_types=True)
    tmp = out.with_suffix(".fp16.onnx")
    onnx.save(m, str(tmp))
    webgpu_ready(tmp, out)
    tmp.unlink()


def activation_qdq(model, keep_grid: bool) -> int:
    """Replace every activation QuantizeLinear -> DequantizeLinear pair, in place.

    keep_grid=True: the same rounding in plain arithmetic ops, which WebGPU runs.
    keep_grid=False: drop the pair (the activation stays floating point).
    Weight and bias DequantizeLinears (fed by an initializer) are left alone.
    Returns how many pairs were replaced.
    """
    import numpy as np
    from onnx import helper, numpy_helper

    init = {i.name: i for i in model.graph.initializer}
    consumers: dict[str, list] = {}
    for node in model.graph.node:
        for x in node.input:
            consumers.setdefault(x, []).append(node)

    rename, drop, add, count = {}, set(), {}, 0
    for q in model.graph.node:
        if q.op_type != "QuantizeLinear" or q.input[0] in init:
            continue
        dqs = consumers.get(q.output[0], [])
        assert dqs and all(d.op_type == "DequantizeLinear" for d in dqs), q.name
        x, s, z = q.input
        drop.add(q.name)
        drop.update(d.name for d in dqs)
        count += 1
        if not keep_grid:
            for d in dqs:
                rename[d.output[0]] = x
            continue
        zp = numpy_helper.to_array(init[z])
        info = np.iinfo(zp.dtype)
        p = q.name
        consts = {
            f"{p}_zf": zp.astype(np.float32),
            f"{p}_half": np.array(0.5, np.float32),
            f"{p}_lo": np.array(info.min, np.float32),
            f"{p}_hi": np.array(info.max, np.float32),
        }
        model.graph.initializer.extend(
            numpy_helper.from_array(v, k) for k, v in consts.items()
        )
        y = f"{p}_fq"
        add[q.name] = [
            helper.make_node("Div", [x, s], [f"{p}_div"], name=f"{p}_div"),
            # round(v) as floor(v + 0.5): WebGPU has no Round kernel in ORT Web 1.31.1.
            # Differs from ONNX's half-to-even only at exact .5 ties.
            helper.make_node(
                "Add", [f"{p}_div", f"{p}_half"], [f"{p}_up"], name=f"{p}_up"
            ),
            helper.make_node("Floor", [f"{p}_up"], [f"{p}_round"], name=f"{p}_round"),
            helper.make_node(
                "Add", [f"{p}_round", f"{p}_zf"], [f"{p}_q"], name=f"{p}_add"
            ),
            helper.make_node(
                "Clip",
                [f"{p}_q", f"{p}_lo", f"{p}_hi"],
                [f"{p}_clip"],
                name=f"{p}_clip",
            ),
            helper.make_node(
                "Sub", [f"{p}_clip", f"{p}_zf"], [f"{p}_c"], name=f"{p}_sub"
            ),
            helper.make_node("Mul", [f"{p}_c", s], [y], name=f"{p}_mul"),
        ]
        for d in dqs:
            rename[d.output[0]] = y

    # The new ops go where the QuantizeLinear was, so the graph stays in order.
    kept = []
    for node in model.graph.node:
        if node.name not in drop:
            kept.append(node)
        kept += add.get(node.name, [])
    for node in kept:
        for i, x in enumerate(node.input):
            if x in rename:
                node.input[i] = rename[x]
    for o in model.graph.output:
        assert o.name not in rename, "a graph output is a dequantized activation"
    del model.graph.node[:]
    model.graph.node.extend(kept)
    used = {x for n in model.graph.node for x in n.input}
    for i in [i for i in model.graph.initializer if i.name not in used]:
        model.graph.initializer.remove(i)
    return count


def fold_bias_dq(model) -> int:
    """Store INT32-quantized conv biases as FP32 initializers (their exact dequantized value).

    V4's 37 INT8-activation convs keep their bias as INT32 with scale = activation scale x
    weight scale. That scale underflows in FP16 (it is often below 6e-8), and WebGPU's
    DequantizeLinear doesn't take INT32, so the GPU masks come out empty. Biases are a few
    hundred numbers per conv, so storing them as floats costs nothing.
    """
    import numpy as np
    from onnx import numpy_helper

    init = {i.name: i for i in model.graph.initializer}
    folded, keep = {}, []
    for n in model.graph.node:
        if (
            n.op_type == "DequantizeLinear"
            and n.input[0] in init
            and init[n.input[0]].data_type == 6  # INT32
        ):
            q = numpy_helper.to_array(init[n.input[0]]).astype(np.float64)
            scale = numpy_helper.to_array(init[n.input[1]]).astype(np.float64)
            zero = (
                numpy_helper.to_array(init[n.input[2]]).astype(np.float64)
                if len(n.input) > 2 and n.input[2]
                else 0.0
            )
            folded[n.output[0]] = ((q - zero) * scale).astype(np.float32)
        else:
            keep.append(n)
    del model.graph.node[:]
    model.graph.node.extend(keep)
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in folded.items()
    )
    used = {x for n in model.graph.node for x in n.input}
    for i in [i for i in model.graph.initializer if i.name not in used]:
        model.graph.initializer.remove(i)
    return len(folded)


def webgpu_ready(
    src: Path, dst: Path, long_convs: bool = True, conv_from: int = FP32_CONV_FROM
) -> None:
    """Copy an FP16 encoder for onnxruntime-web's WebGPU backend, with two parts in FP32.

    - The 3 bicubic Resizes: the FP16 ResizeBiCubic shader doesn't compile in 1.31.1.
    - Convs with a reduction (in-channels / groups x kh x kw) of FP32_CONV_FROM or more
      (20 of 69). Native ORT on x86 has no FP16 conv and runs them all in FP32, which is
      what the FP16 eval measured. All-FP16 convs on the GPU move the masks (mean IoU 0.84
      against that run on 4 repro images); with the long ones in FP32 they agree (0.99).

    Weights stay INT8 with FP16 dequantization, so the file is the same size.
    long_convs=False: only the Resizes (the GPU ladder's rungs, gpu_ladder.py).
    conv_from: the reduction threshold (gpu_ladder.py sweeps it).
    """
    import onnx
    import onnxruntime
    from onnx import TensorProto, helper

    m = onnx.load(src)
    shapes = {i.name: list(i.dims) for i in m.graph.initializer}
    made_by = {o: n for n in m.graph.node for o in n.output}

    def reduction(conv) -> int:
        w = made_by.get(conv.input[1])  # a DequantizeLinear of an INT8 initializer
        s = shapes[w.input[0] if w is not None else conv.input[1]]
        return s[1] * s[2] * s[3]

    nodes = []
    for n in m.graph.node:
        mode = next((a.s for a in n.attribute if a.name == "mode"), b"")
        if n.op_type == "Resize" and mode == b"cubic":
            fp32_inputs = n.input[:1]
        elif long_convs and n.op_type == "Conv" and reduction(n) >= conv_from:
            fp32_inputs = n.input  # data, weight, bias
        else:
            nodes.append(n)
            continue
        for i, x in enumerate(fp32_inputs):
            if x:
                y = f"{x}_f32_{n.name}"
                nodes.append(helper.make_node("Cast", [x], [y], to=TensorProto.FLOAT))
                n.input[i] = y
        out = n.output[0]
        n.output[0] = out + "_f32"
        nodes += [
            n,
            helper.make_node("Cast", [out + "_f32"], [out], to=TensorProto.FLOAT16),
        ]
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    onnx.save(m, dst)
    # The source isn't topologically sorted (ORT doesn't mind), so check by loading it.
    onnxruntime.InferenceSession(dst, providers=["CPUExecutionProvider"])
