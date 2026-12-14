# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Part 2: the GPU ladder, for onnxruntime-web's WebGPU backend.

Phone GPUs compute in FP16, so the ladder's rungs are about FP16, not INT8 activations:
    G0b w8-fp16-bc-webgpu-all32   INT8 weights, everything computed in FP32: separates the
                                  smaller file (memory) from FP16 math in G4's speedup

    G1  fp16-webgpu               FP32 weights, everything FP16
    G2  w8-fp16-bc-webgpu-all16   INT8 weights (bias-corrected) + everything FP16
    G3a w8-fp16-bc-webgpu-attn32  G2 + the attention modules in FP32
    G3b w8-fp16-bc-webgpu         G2 + the 20 long convs in FP32 (built by
                                  scripts/prepare_web_demo.py, the demo's GPU copy)
        w8-fp16-bc-webgpu-conv{512,2048,4096}  G3b's rule with other thresholds

Every rung keeps the 3 bicubic Resizes in FP32: onnxruntime-web 1.31.1's FP16 bicubic shader
doesn't compile. That's a workaround, not a precision choice.

G3a's FP32 block is every node inside the EfficientViT attention modules (``context_module``
in stages 3-4): the 24 Conv/MatMul layers of the attention modules (QKV, aggregation, the 8 MatMuls,
projections) plus the ops between them (Slice, Pad, ReLU, Reshape, Transpose, the Add and Div
of the linear-attention normalisation). Casting back to FP16 between them would undo it, and
the division is the step most at risk in FP16. The CPU rung (``attn``) can only quantize the
24 Conv/MatMul layers, so the layer budget is the same.
"""

from __future__ import annotations

from pathlib import Path

from .common import build_once

METHOD = "gpu_ladder"
# G3b's rule with other thresholds: convs whose reduction (in-channels / groups x kh x kw) is
# at least N run in FP32. G3b itself (N = 1024, 20 of 69 convs) is w8-fp16-bc-webgpu.
CONV_SWEEP = [512, 2048, 4096]
VARIANTS = [
    "w8-fp16-bc-webgpu-all32",
    "fp16-webgpu",
    "w8-fp16-bc-webgpu-all16",
    "w8-fp16-bc-webgpu-attn32",
    *(f"w8-fp16-bc-webgpu-conv{n}" for n in CONV_SWEEP),
]
TIMED = False  # GPU timing happens on the phone (demo/web/bench.html)
ATTENTION = "context_module"  # node-name marker of the attention modules


def _source(variant: str) -> str:
    return "fp16" if variant == "fp16-webgpu" else "w8-fp16-bc"


def _settings(variant: str) -> dict:
    fp32 = "3 bicubic Resizes (FP16 shader doesn't compile)"
    if variant.endswith("attn32"):
        fp32 += f"; every node in the attention modules ('{ATTENTION}')"
    if variant.endswith("all32"):
        return {"source": "w8-fp16-bc", "compute": "FP32", "fp32": "every compute node"}
    if "-conv" in variant:
        fp32 += f"; convs with reduction >= {_conv_from(variant)} (G3b's rule)"
    return {"source": _source(variant), "compute": "FP16", "fp32": fp32}


def _conv_from(variant: str) -> int | None:
    return int(variant.rsplit("-conv", 1)[1]) if "-conv" in variant else None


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

    from . import fp16, w8_fp16
    from .webgpu import webgpu_ready

    src = (fp16 if _source(variant) == "fp16" else w8_fp16).build()
    m = onnx.load(str(src))
    if variant.endswith("attn32"):
        names = [n.name for n in m.graph.node if ATTENTION in n.name]
        print(f"{variant}: {keep_fp32(m, names)} nodes in FP32")
    if variant.endswith("all32"):  # G0b: only the weights stay INT8
        skip = ("Cast", "Constant", "ConstantOfShape")
        names = [n.name for n in m.graph.node if n.op_type not in skip]
        assert len(set(names)) == len(names) and all(names), "node names must be unique"
        print(f"{variant}: {keep_fp32(m, names)} nodes in FP32")
        onnx.save(
            m, str(out)
        )  # already all FP32: webgpu_ready's Resize fix doesn't apply
        return
    tmp = out.with_suffix(".tmp.onnx")
    onnx.save(m, str(tmp))
    n = _conv_from(variant)
    webgpu_ready(tmp, out, long_convs=n is not None, conv_from=n or 0)
    tmp.unlink()


def keep_fp32(model, names) -> int:
    """Run the named nodes of an FP16 model in FP32, in place; returns how many.

    FP16 inputs coming from outside the block get one Cast to FP32 each; tensors passed
    between block nodes stay FP32 (no FP16 round trip); a block output used outside the block
    gets a Cast back to FP16. Weights stored as FP16 are cast, so they keep their FP16 values.
    """
    import onnx
    from onnx import TensorProto, helper

    block = set(names)
    g = model.graph
    typed = onnx.shape_inference.infer_shapes(model).graph
    dtype = {i.name: i.data_type for i in g.initializer}
    for v in list(typed.value_info) + list(typed.input) + list(typed.output):
        dtype[v.name] = v.type.tensor_type.elem_type
    produced_in_block = {o for n in g.node if n.name in block for o in n.output}
    used_outside = {x for n in g.node if n.name not in block for x in n.input}
    used_outside |= {o.name for o in g.output}

    f16, f32 = TensorProto.FLOAT16, TensorProto.FLOAT
    nodes, cast_in = [], {}
    for n in g.node:
        if n.name not in block:
            nodes.append(n)
            continue
        assert n.op_type not in ("Cast", "Constant", "ConstantOfShape"), n.name
        for i, x in enumerate(n.input):
            if not x or dtype.get(x) != f16:
                continue
            if x in produced_in_block:
                n.input[i] = f"{x}__f32"
            else:
                if x not in cast_in:
                    cast_in[x] = f"{x}__to_f32"
                    nodes.append(helper.make_node("Cast", [x], [cast_in[x]], to=f32))
                n.input[i] = cast_in[x]
        back = []
        for i, y in enumerate(n.output):
            if y and dtype.get(y) == f16:
                n.output[i] = f"{y}__f32"
                if y in used_outside:
                    back.append(helper.make_node("Cast", [f"{y}__f32"], [y], to=f16))
        nodes += [n, *back]
    del g.node[:]
    g.node.extend(nodes)
    # value_info still says FP16 for the renamed tensors' old names only; drop stale entries.
    keep = [v for v in g.value_info if v.name not in produced_in_block]
    del g.value_info[:]
    g.value_info.extend(keep)
    return len(block)
