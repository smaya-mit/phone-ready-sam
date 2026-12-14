# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Scaffold checks for the Phase 2 ladder (no model files needed)."""

import numpy as np
import pytest

from samphone import compress as ladder
from samphone.compress import common


def test_every_method_has_the_interface():
    for name, mod in ladder.LADDER.items():
        assert mod.METHOD == name
        assert mod.VARIANTS and all(isinstance(v, str) for v in mod.VARIANTS)
        assert isinstance(mod.TIMED, bool)
        assert callable(mod.build)


def test_variant_names_are_unique_and_map_to_files():
    names = [v for _, v in ladder.variants()]
    assert len(names) == len(set(names))
    p = common.encoder_path("int8-static-entropy")
    assert p.name == "l0_encoder.int8_static_entropy.onnx"
    # Never collide with the FP32 starting files.
    assert common.BASE_ENCODER not in {common.encoder_path(v) for v in names}


def test_fp16_is_not_timed():
    assert ladder.LADDER["fp16"].TIMED is False


def test_final_commands_only_for_built_files(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "encoder_path", lambda v: tmp_path / f"{v}.onnx")
    assert ladder.final_commands() == []
    (tmp_path / "fp16.onnx").touch()
    (tmp_path / "int8-dynamic.onnx").touch()
    cmds = ladder.final_commands(prefix=["py"])
    scripts = [(c[1], c[c.index("--variant") + 1]) for c in cmds]
    assert scripts == [
        ("src/eval_miou.py", "fp16"),  # FP16: accuracy only
        ("src/eval_miou.py", "int8-dynamic"),
        ("src/benchmark.py", "int8-dynamic"),
    ]


def test_build_skips_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "encoder_path", lambda v: tmp_path / f"{v}.onnx")
    (tmp_path / "x.onnx").touch()

    def boom(out):
        raise AssertionError("should not rebuild")

    assert common.build_once("x", boom) == tmp_path / "x.onnx"
    with pytest.raises(Exception):
        common.build_once("x", boom, force=True)


def test_dynamic_variants_differ_only_by_matmul():
    # the convonly variant is an ablation of the attention MatMuls, nothing else.
    from samphone.compress import int8_dynamic

    full = set(int8_dynamic.OP_TYPES["int8-dynamic"])
    conv = set(int8_dynamic.OP_TYPES["int8-dynamic-convonly"])
    assert full - conv == {"MatMul"} and conv < full
    assert int8_dynamic.VARIANTS == list(int8_dynamic.OP_TYPES)


def test_calib_reader_slices(monkeypatch):
    # ORT's CalibStridedMinMax drives the reader through set_range(); each slice must yield
    # exactly its images, then None.
    import numpy as np

    fake = np.arange(10, dtype=np.float32).reshape(10, 1, 1, 1)
    monkeypatch.setattr(
        common, "calibration_tensors", lambda n=None: fake[:n] if n else fake
    )
    r = common.CalibReader()
    assert len(r) == 10
    r.set_range(start_index=5, end_index=10)
    got = []
    while (x := r.get_next()) is not None:
        got.append(float(x[common.ENCODER_INPUT].ravel()[0]))
    assert got == [5, 6, 7, 8, 9]


def test_slice_size_divides():
    from samphone.compress.int8_static import _slice_size

    assert (
        _slice_size(300, 5) == 5 and _slice_size(50, 4) == 2 and _slice_size(7, 5) == 1
    )


def _conv_const(w, b, x_chan, group):
    """Output of a 'valid' conv on an input that is constant x_chan[i] over space."""
    c_out, cin_per_g = w.shape[:2]
    cout_per_g = c_out // group
    y = np.empty(c_out, dtype=np.float64)
    for g in range(group):
        rows = slice(g * cout_per_g, (g + 1) * cout_per_g)
        xs = x_chan[g * cin_per_g : (g + 1) * cin_per_g]
        y[rows] = w[rows].sum(axis=(2, 3)) @ xs + b[rows]
    return y


@pytest.mark.parametrize("group", [1, 2, 8])
def test_bias_correction_removes_mean_shift(group):
    # with the corrected bias, a constant (= mean) input gives the FP32 output again.
    from samphone.compress import bias_correction as bc

    rng = np.random.default_rng(0)
    w = rng.standard_normal((16, 8 // group, 3, 3)).astype(np.float32)
    b = rng.standard_normal(16).astype(np.float32)
    mu = rng.uniform(0, 3, 8).astype(np.float32)
    wq, _ = bc.round_conv(w, group)
    b2 = b - bc.bias_shift(w, wq, group, mu)
    ref = _conv_const(w, b, mu, group)
    assert np.abs(_conv_const(wq, b, mu, group) - ref).max() > 1e-3  # rounding moved it
    np.testing.assert_allclose(_conv_const(wq, b2, mu, group), ref, atol=1e-4)


def test_rounded_weights_are_on_orts_grid():
    # ORT 1.32 re-quantizes per channel with scale = max|w| / 127; our weights must already be
    # exact multiples of that scale, or ORT would round them a second time.
    from samphone.compress import bias_correction as bc

    rng = np.random.default_rng(1)
    w = (rng.standard_normal((32, 4, 3, 3)) ** 3).astype(
        np.float32
    )  # heavy tails: clipping
    msq = rng.uniform(0.1, 10, 4).astype(np.float32)
    for m in (None, msq):
        wq, _ = bc.round_conv(w, 1, m)
        s = np.abs(wq).reshape(32, -1).max(1).reshape(-1, 1, 1, 1) / 127
        k = wq / s
        np.testing.assert_allclose(k, np.round(k), atol=1e-3)
        assert np.abs(k).max() <= 127 + 1e-3


def test_activation_aware_clip_never_worse_than_plain_rounding():
    # An outlier weight that reads a near-silent input channel barely matters, so the
    # activation-weighted search clips it to give the other weights finer steps.
    from samphone.compress import bias_correction as bc

    rng = np.random.default_rng(2)
    w = rng.standard_normal((32, 4, 3, 3)).astype(np.float32)
    w[:, 0, 0, 0] = 40.0
    msq = np.array([1e-6, 1.0, 1.0, 1.0], dtype=np.float32)
    e = np.broadcast_to(msq.reshape(1, -1, 1, 1), w.shape)
    err = lambda q: (((q - w) ** 2) * e).reshape(32, -1).sum(1)  # noqa: E731
    plain = bc.quantize_weight(w, np.abs(w).reshape(32, -1).max(1))
    best, clipped = bc.round_conv(w, 1, msq)
    assert (err(best) <= err(plain) + 1e-9).all() and clipped == 32
    assert bc.round_conv(w, 1)[1] == 0  # unweighted: the outlier's error dominates


def _tiny_conv_model(w):
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, w.shape[1], 6, 6])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    g = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["y"], name="conv")],
        "t",
        [x],
        [y],
        [numpy_helper.from_array(w, "w")],
    )
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])


def test_weights_to_int8_is_lossless_on_grid():
    # layers kept in FP32 still store INT8 weights (+ DequantizeLinear), losslessly.
    import onnxruntime as ort

    from samphone.compress import bias_correction as bc
    from samphone.compress import mixed

    rng = np.random.default_rng(3)
    w, _ = bc.round_conv(rng.standard_normal((8, 4, 3, 3)).astype(np.float32), 1)
    x = rng.standard_normal((1, 4, 6, 6)).astype(np.float32)
    m = _tiny_conv_model(w)
    run = lambda mm: ort.InferenceSession(  # noqa: E731
        mm.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x": x})[0]
    ref = run(m)
    assert mixed.weights_to_int8(m, ["conv"]) == 1
    assert {i.name: i.data_type for i in m.graph.initializer}["w_w8"] == 3  # INT8
    np.testing.assert_allclose(run(m), ref, rtol=1e-5, atol=1e-5)


def test_weights_to_int8_refuses_off_grid_weights():
    from samphone.compress import mixed

    w = np.random.default_rng(4).standard_normal((8, 4, 3, 3)).astype(np.float32)
    with pytest.raises(AssertionError):
        mixed.weights_to_int8(_tiny_conv_model(w), ["conv"])


def test_final_commands_time_quantized_rungs_with_fusion(tmp_path, monkeypatch):
    # QDQ files are slower than FP32 without ORT's fusion, so the final run times them
    # with --graph-opt all. FP32-based rungs keep the protocol default.
    monkeypatch.setattr(ladder, "encoder_path", lambda v: tmp_path / f"{v}.onnx")
    for v in ("int8-static-percentile", "w8a8-bc-mixed-k32", "fp32-graphopt-offline"):
        (tmp_path / f"{v}.onnx").touch()
    bench = {
        c[c.index("--variant") + 1]: c
        for c in ladder.final_commands(prefix=["py"], accuracy=False)
    }
    for v in ("int8-static-percentile", "w8a8-bc-mixed-k32"):
        assert bench[v][-2:] == ["--graph-opt", "all"]
    assert "--graph-opt" not in bench["fp32-graphopt-offline"]


def test_op_profile_sums_kernel_time_per_op_type(tmp_path):
    from onnx import TensorProto, helper, numpy_helper

    from samphone.op_profile import op_times
    from samphone.profile import PhoneProfile

    w = np.random.default_rng(5).standard_normal((4, 3, 3, 3)).astype(np.float32)
    g = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w"], ["c"], name="conv", pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["c"], ["y"], name="relu"),
        ],
        "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(w, "w")],
    )
    path = tmp_path / "tiny.onnx"
    path.write_bytes(
        helper.make_model(
            g, opset_imports=[helper.make_opsetid("", 17)]
        ).SerializeToString()
    )
    r = op_times(path, PhoneProfile(threads=1), runs=3, warmup=1)
    ops = {row["op"]: row for row in r["by_op_type"]}
    assert set(ops) == {"Conv", "Relu"}
    assert all(row["nodes"] == 1 for row in ops.values())
    assert abs(sum(row["share"] for row in ops.values()) - 1) < 0.01
    assert r["integer_share"] == 0 and r["convert_share"] == 0


@pytest.mark.parametrize("group,cin", [(1, 6), (2, 6), (6, 6)])
def test_smoothquant_keeps_the_math(group, cin):
    # dividing the conv input by s and multiplying the weights by s changes nothing.
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from samphone.compress import smoothquant as sq

    rng = np.random.default_rng(6)
    w = rng.standard_normal((6, cin // group, 3, 3)).astype(np.float32)
    g = helper.make_graph(
        [
            helper.make_node("Relu", ["x"], ["r"], name="relu"),
            helper.make_node(
                "Conv", ["r", "w"], ["y"], name="conv", group=group, pads=[1, 1, 1, 1]
            ),
        ],
        "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, cin, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(w, "w")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    x = (
        rng.standard_normal((1, cin, 8, 8))
        * np.arange(1, cin + 1).reshape(1, -1, 1, 1) ** 2
    ).astype(np.float32)
    run = lambda mm: ort.InferenceSession(  # noqa: E731
        mm.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x": x})[0]
    ref = run(m)
    amax = {"conv": np.abs(np.maximum(x, 0)).max(axis=(0, 2, 3))}
    rep = sq.smooth(m, amax, alpha=0.5, dw_alpha=1.0)
    assert rep["smoothed"] == 1 and rep["depthwise"] == int(group == cin)
    np.testing.assert_allclose(run(m), ref, rtol=1e-4, atol=1e-4)


def test_smooth_scales_alpha_one_evens_the_channels():
    from samphone.compress import smoothquant as sq

    amax = np.array([0.5, 2.0, 30.0, 1.0], dtype=np.float32)
    w = np.ones((4, 4, 1, 1), np.float32)
    s = sq.smooth_scales(w, 1, amax, alpha=1.0)
    even = amax / s
    assert np.allclose(even, even[0]) and abs(np.log(s).mean()) < 1e-5


@pytest.mark.parametrize("producer", ["gelu_mul", "conv"])
def test_smoothquant_folding_keeps_the_math(producer):
    # the 1/s can live in GELU's final Mul(0.5, .) or in a producer conv's weights,
    # instead of an extra Mul node.
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from samphone.compress import smoothquant as sq

    rng = np.random.default_rng(7)
    w1 = rng.standard_normal((6, 4, 1, 1)).astype(np.float32)
    w2 = rng.standard_normal((5, 6, 3, 3)).astype(np.float32)
    b1 = rng.standard_normal(6).astype(np.float32)
    inits = [
        numpy_helper.from_array(w1, "w1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(w2, "w2"),
        numpy_helper.from_array(np.array(0.5, np.float32), "half"),
    ]
    if producer == "gelu_mul":
        nodes = [
            helper.make_node("Conv", ["x", "w1", "b1"], ["h"], name="c1"),
            helper.make_node("Tanh", ["h"], ["t"], name="tanh"),
            helper.make_node("Mul", ["h", "t"], ["ht"], name="m1"),
            helper.make_node("Mul", ["half", "ht"], ["g"], name="m2"),
            helper.make_node("Conv", ["g", "w2"], ["y"], name="c2", pads=[1, 1, 1, 1]),
        ]
    else:
        nodes = [
            helper.make_node("Conv", ["x", "w1", "b1"], ["g"], name="c1"),
            helper.make_node("Conv", ["g", "w2"], ["y"], name="c2", pads=[1, 1, 1, 1]),
        ]
    g = helper.make_graph(
        nodes,
        "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    x = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    run = lambda mm: ort.InferenceSession(  # noqa: E731
        mm.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x": x})[0]
    ref = run(m)
    amax = {"c2": rng.uniform(0.1, 20, 6).astype(np.float32)}
    rep = sq.smooth(m, amax, alpha=0.5, fold="fold")
    assert rep["folded"] == 1 and rep["mul"] == 0
    assert len(m.graph.node) == len(nodes)  # no extra node
    np.testing.assert_allclose(run(m), ref, rtol=1e-4, atol=1e-4)


def test_smoothquant_fold_only_skips_unfoldable():
    from onnx import TensorProto, helper, numpy_helper

    from samphone.compress import smoothquant as sq

    w = np.ones((3, 3, 1, 1), np.float32)
    g = helper.make_graph(
        [
            helper.make_node("Relu", ["x"], ["r"], name="relu"),  # not foldable
            helper.make_node("Conv", ["r", "w"], ["y"], name="conv"),
        ],
        "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(w, "w")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    amax = {"conv": np.array([1, 5, 9], np.float32)}
    assert sq.smooth(m, amax, 0.5, fold="fold_only")["smoothed"] == 0
    assert sq.smooth(m, amax, 0.5, fold="fold")["mul"] == 1


def test_paired_comparison_finds_a_known_shift():
    # B is A + 1 point on every object -> diff +1.00 and a tight interval around it.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from compare_variants import paired

    rng = np.random.default_rng(8)
    a = {(i // 5, i, "box"): float(rng.uniform(0.3, 0.9)) for i in range(500)}
    b = {k: v + 0.01 for k, v in a.items()}
    r = paired(a, b, "box", n_boot=500)
    assert r["diff"] == 1.0 and r["ci95"][0] > 0.99 and r["images"] == 100


def test_build_all_skips_unimplemented_and_keeps_going(monkeypatch):
    # --build-all must survive rungs that aren't implemented on a branch (graphopt/fp16
    # before Jack's merge) and report failures instead of stopping.
    import types

    calls = []

    def ok(v, force=False):
        calls.append(v)
        return f"/m/{v}.onnx"

    def todo(v, force=False):
        raise NotImplementedError("TODO")

    def boom(v, force=False):
        raise RuntimeError("bad")

    fake = {
        "a": types.SimpleNamespace(VARIANTS=["a1", "a2"], build=ok),
        "b": types.SimpleNamespace(VARIANTS=["b1"], build=todo),
        "c": types.SimpleNamespace(VARIANTS=["c1"], build=boom),
    }
    monkeypatch.setattr(ladder, "LADDER", fake)
    res = ladder.build_all(log=lambda *a: None)
    assert calls == ["a1", "a2"]
    assert res["b1"].startswith("skipped") and res["c1"].startswith("failed")


def test_headline_is_a_registered_variant():
    assert ladder.HEADLINE in [v for _, v in ladder.variants()]


def test_a16_kept_layers_cover_inputs_and_outputs():
    # 16-bit kept layers need 16-bit inputs AND outputs (ORT quantizes outputs too);
    # weights (initializers) are never overridden.
    from onnx import TensorProto, helper, numpy_helper

    from samphone.compress import mixed

    w = np.ones((2, 2, 1, 1), np.float32)
    g = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w"], ["a"], name="c1"),
            helper.make_node("MatMul", ["a", "b"], ["m"], name="mm"),
            helper.make_node("Conv", ["m", "w"], ["y"], name="c2"),
        ],
        "t",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 2, 2]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 2, 2, 2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(w, "w")],
    )
    m = helper.make_model(g)
    assert mixed.activation_inputs(m, ["mm"]) == ["a", "b", "m"]
    assert mixed.activation_inputs(m, ["c2"]) == ["m", "y"]


def test_rescan_variant_selects_from_its_own_scan(monkeypatch):
    from samphone.compress import mixed, smoothquant as sq

    seen = {}

    def fake_select(k, max_mac_share=1.0, skip_resize_inputs=False, path=None):
        seen.update(k=k, path=path)
        return ["a"]

    monkeypatch.setattr(mixed, "select", fake_select)
    monkeypatch.setattr(sq, "build_once", lambda v, f, **kw: kw["settings"])
    settings = sq.build("w8a8-bc-sq-foldonly-rescan-k24-nr")
    assert seen["k"] == 24 and seen["path"].name == "mixed_scan_sq.json"
    assert settings["kept_fp32"] == ["a"] and "scan" not in settings


def test_w8_fp16_stores_int8_weights_and_computes_in_fp16():
    # INT8 weights, FP16 DequantizeLinear scales, FP32 model input/output.
    import onnxruntime as ort

    from samphone.compress import bias_correction as bc
    from samphone.compress import w8_fp16

    rng = np.random.default_rng(5)
    w, _ = bc.round_conv(rng.standard_normal((8, 4, 3, 3)).astype(np.float32), 1)
    x = rng.standard_normal((1, 4, 6, 6)).astype(np.float32)
    run = lambda mm: ort.InferenceSession(  # noqa: E731
        mm.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x": x})[0]
    ref = run(_tiny_conv_model(w))
    m = w8_fp16.convert(_tiny_conv_model(w))
    types = {i.name: i.data_type for i in m.graph.initializer}
    assert types["w_w8"] == 3 and types["w_w8_scale"] == 10  # INT8, FP16
    assert m.opset_import[0].version == w8_fp16.OPSET
    out = run(m)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, ref, rtol=2e-2, atol=2e-2)  # FP16 rounding only
