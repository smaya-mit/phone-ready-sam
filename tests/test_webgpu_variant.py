# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""The WebGPU rewrite of V4 keeps the same numbers as ORT's Q/DQ."""

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from samphone.compress.webgpu import activation_qdq, fold_bias_dq


def _model():
    """x -> Q/DQ (UINT8) -> Conv(w, INT32 bias via DQ) -> y."""
    rng = np.random.default_rng(0)
    w = rng.standard_normal((4, 3, 1, 1)).astype(np.float32)
    bias_q = rng.integers(-5000, 5000, 4).astype(np.int32)
    inits = [
        numpy_helper.from_array(np.array(0.05, np.float32), "s"),
        numpy_helper.from_array(np.array(128, np.uint8), "z"),
        numpy_helper.from_array(w, "w"),
        numpy_helper.from_array(bias_q, "bq"),
        numpy_helper.from_array(np.array(1e-4, np.float32), "bs"),
        numpy_helper.from_array(np.array(0, np.int32), "bz"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s", "z"], ["xq"], name="q"),
        helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["xd"], name="dq"),
        helper.make_node("DequantizeLinear", ["bq", "bs", "bz"], ["b"], name="bdq"),
        helper.make_node("Conv", ["xd", "w", "b"], ["y"], name="conv"),
    ]
    g = helper.make_graph(
        nodes,
        "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
        inits,
    )
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])


def _run(m, x):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(
        m.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )
    return s.run(None, {"x": x})[0]


def test_rewrite_matches_qdq():
    # values spread over and beyond the UINT8 range, avoiding exact .5 ties
    x = np.random.default_rng(1).uniform(-9, 9, (1, 3, 8, 8)).astype(np.float32)
    ref = _run(_model(), x)

    m = _model()
    assert activation_qdq(m, keep_grid=True) == 1
    assert fold_bias_dq(m) == 1
    ops = [n.op_type for n in m.graph.node]
    assert "QuantizeLinear" not in ops and "DequantizeLinear" not in ops
    assert "Round" not in ops  # no WebGPU kernel
    onnx.checker.check_model(m)
    np.testing.assert_allclose(_run(m, x), ref, rtol=1e-5, atol=1e-5)


def test_noact_drops_rounding():
    x = np.random.default_rng(2).uniform(-3, 3, (1, 3, 8, 8)).astype(np.float32)
    m = _model()
    activation_qdq(m, keep_grid=False)
    fold_bias_dq(m)
    w = numpy_helper.to_array(next(i for i in m.graph.initializer if i.name == "w"))
    b = numpy_helper.to_array(next(i for i in m.graph.initializer if i.name == "b"))
    want = np.einsum("oc,nchw->nohw", w[:, :, 0, 0], x) + b.reshape(1, -1, 1, 1)
    np.testing.assert_allclose(_run(m, x), want, rtol=1e-5, atol=1e-5)
