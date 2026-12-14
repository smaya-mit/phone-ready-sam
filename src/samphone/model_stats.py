"""Hardware-independent model statistics: file size, parameters, MACs, operator mix.

MACs are counted from the ONNX graph itself (Conv / ConvTranspose / MatMul / Gemm and their
quantized forms), so the same function works for FP32, FP16 and INT8 variants in Phase 2.
Element-wise ops (adds, activations, norms) are ignored, as in the usual MAC convention.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

_CONV = {
    "Conv": 1,
    "ConvInteger": 1,
    "QLinearConv": 3,
    "FusedConv": 1,  # com.microsoft ops found in graph-optimized models
    "NhwcFusedConv": 1,
}  # op -> index of the weight input
_MATMUL = {
    "MatMul": 0,
    "MatMulInteger": 0,
    "QLinearMatMul": 0,
    "FusedMatMul": 0,
}  # op -> index of A


def file_size_mb(path: str | Path) -> float:
    """Model size on disk, including every external-data file the model references."""
    import onnx

    path = Path(path)
    model = onnx.load(str(path), load_external_data=False)
    sidecars = {
        entry.value
        for init in model.graph.initializer
        for entry in init.external_data
        if entry.key == "location"
    }
    total = path.stat().st_size
    total += sum((path.parent / name).stat().st_size for name in sidecars)
    return total / 2**20


def _fix_inputs(model, input_shapes: dict[str, list[int]] | None):
    init = {i.name for i in model.graph.initializer}
    for inp in model.graph.input:
        if inp.name in init:
            continue
        dims = inp.type.tensor_type.shape.dim
        given = (input_shapes or {}).get(inp.name)
        for k, d in enumerate(dims):
            if given is not None:
                d.Clear()
                d.dim_value = int(given[k])
            elif not d.HasField("dim_value") or d.dim_value <= 0:
                d.Clear()
                d.dim_value = 1
    return model


def _infer(model):
    try:
        from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

        return SymbolicShapeInference.infer_shapes(model, auto_merge=True)
    except Exception:  # noqa: BLE001 - fall back to ONNX's own inference
        import onnx

        return onnx.shape_inference.infer_shapes(model)


def _shape_table(model) -> dict[str, list[int] | None]:
    table = {}
    for vi in (
        list(model.graph.input)
        + list(model.graph.value_info)
        + list(model.graph.output)
    ):
        dims = vi.type.tensor_type.shape.dim
        shp = [d.dim_value if d.HasField("dim_value") else 0 for d in dims]
        table[vi.name] = shp if shp and all(s > 0 for s in shp) else None
    for init in model.graph.initializer:
        table[init.name] = list(init.dims)
    return table


def _shapes_by_execution(
    model, feed: dict[str, np.ndarray]
) -> dict[str, list[int] | None]:
    """Run the graph once with every Conv/MatMul/Gemm tensor exposed as an output.

    Static shape inference gives up on graphs full of Shape->Gather->Reshape chains (the SAM
    decoders are like this). Executing once on a real input always yields concrete shapes.
    """
    import onnx
    import onnxruntime as ort

    wanted = set()
    for n in model.graph.node:
        if (
            n.op_type in _CONV
            or n.op_type in _MATMUL
            or n.op_type in ("ConvTranspose", "Gemm")
        ):
            wanted.update(i for i in n.input if i)
            wanted.update(o for o in n.output if o)
    existing = {o.name for o in model.graph.output}
    inits = {i.name for i in model.graph.initializer}
    extra = sorted(wanted - existing - inits - {i.name for i in model.graph.input})
    model.graph.output.extend([onnx.ValueInfoProto(name=x) for x in extra])
    so = ort.SessionOptions()
    so.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )  # keep node names intact
    sess = ort.InferenceSession(
        model.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    names = [o.name for o in sess.get_outputs()]
    vals = sess.run(None, feed)
    table = {k: list(v.shape) for k, v in zip(names, vals)}
    table.update({k: list(v.shape) for k, v in feed.items()})
    for init in model.graph.initializer:
        table[init.name] = list(init.dims)
    return table


def count_macs(
    path: str | Path,
    input_shapes: dict[str, list[int]] | None = None,
    feed: dict[str, np.ndarray] | None = None,
) -> dict:
    """Count multiply-accumulates for one forward pass.

    Args:
        input_shapes: concrete shapes for dynamic inputs, e.g. {"point_coords": [1, 2, 2],
            "point_labels": [1, 2]}. Unspecified dynamic dims default to 1.
        feed: a real input dict. If given, shapes come from executing the graph once
            (robust for decoders); otherwise from static shape inference.
    Returns:
        {"macs": int, "gmacs": float, "by_op": {...}, "nodes_skipped": int, "shape_source": str}
    """
    import onnx

    model = onnx.load(str(path))
    if feed is not None:
        shapes, source = _shapes_by_execution(model, feed), "execution"
    else:
        shapes, source = (
            _shape_table(_infer(_fix_inputs(model, input_shapes))),
            "static",
        )
    by_op: Counter = Counter()
    skipped = 0
    for n in model.graph.node:
        out = shapes.get(n.output[0]) if n.output else None
        try:
            if n.op_type in _CONV:
                w = shapes[n.input[_CONV[n.op_type]]]
                macs = int(np.prod(out)) * int(np.prod(w[1:]))
            elif n.op_type == "ConvTranspose":
                x, w = shapes[n.input[0]], shapes[n.input[1]]
                macs = int(np.prod(x)) * int(np.prod(w[1:]))
            elif n.op_type in _MATMUL:
                a = shapes[n.input[_MATMUL[n.op_type]]]
                macs = int(np.prod(out)) * int(a[-1])
            elif n.op_type == "Gemm":
                a = shapes[n.input[0]]
                trans_a = next((at.i for at in n.attribute if at.name == "transA"), 0)
                macs = int(np.prod(out)) * int(a[0] if trans_a else a[1])
            else:
                continue
        except (KeyError, TypeError, IndexError):
            skipped += 1
            continue
        by_op[n.op_type] += macs
    total = int(sum(by_op.values()))
    return {
        "macs": total,
        "gmacs": total / 1e9,
        "by_op": dict(by_op),
        "nodes_skipped": skipped,
        "shape_source": source,
    }


def param_stats(path: str | Path) -> dict:
    """Number of stored weights and their dtype mix (FP32 vs FP16 vs INT8 ... ) ."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    by_dtype: Counter = Counter()
    for init in model.graph.initializer:
        n = int(np.prod(init.dims)) if len(init.dims) else 1
        by_dtype[onnx.TensorProto.DataType.Name(init.data_type).lower()] += n
    return {"params": int(sum(by_dtype.values())), "params_by_dtype": dict(by_dtype)}


def op_histogram(path: str | Path) -> dict[str, int]:
    """Operator counts -- useful for spotting ops that mobile accelerators can't run (Phase 2)."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return dict(Counter(n.op_type for n in model.graph.node).most_common())


def model_stats(
    path: str | Path,
    input_shapes: dict[str, list[int]] | None = None,
    feed: dict[str, np.ndarray] | None = None,
) -> dict:
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    return {
        "file": Path(path).name,
        "size_mb": file_size_mb(path),
        "opset": max(
            (o.version for o in m.opset_import if o.domain in ("", "ai.onnx")),
            default=None,
        ),
        **param_stats(path),
        **count_macs(path, input_shapes, feed),
        "n_nodes": len(m.graph.node),
        "ops": op_histogram(path),
    }
