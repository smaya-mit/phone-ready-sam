"""Unit tests for the Phase 1 TODOs. Run:  pytest -q tests/test_todos.py

These need no models or data and finish in seconds. Each test name says which TODO it
checks; run one TODO at a time with e.g.  pytest -q tests/test_todos.py -k phase1_1
"""

import time

import numpy as np
import pytest

from samphone.prompts import center_point_from_mask, to_decoder_prompt


# ---------------- to_decoder_prompt ----------------------------------------
def test_phase1_1_single_click_is_scaled_and_padded():
    # 480x640 image, prompt frame 1024 -> scale 1.6 -> resized frame 768x1024
    coords, labels = to_decoder_prompt(
        (480, 640), 1024, points=np.array([[320, 240]]), point_labels=np.array([1])
    )
    assert coords.shape == (1, 2, 2) and labels.shape == (1, 2)
    assert coords.dtype == np.float32 and labels.dtype == np.float32
    np.testing.assert_allclose(coords[0, 0], [512.0, 384.0], atol=1e-4)
    np.testing.assert_allclose(coords[0, 1], [0.0, 0.0])
    np.testing.assert_array_equal(labels[0], [1, -1])


def test_phase1_1_box_becomes_two_corners_without_padding():
    coords, labels = to_decoder_prompt(
        (480, 640), 1024, box=np.array([10, 20, 110, 220])
    )
    assert coords.shape == (1, 2, 2)
    np.testing.assert_allclose(coords[0], [[16, 32], [176, 352]], atol=1e-4)
    np.testing.assert_array_equal(labels[0], [2, 3])


def test_phase1_1_points_then_box_order():
    coords, labels = to_decoder_prompt(
        (1024, 1024),
        1024,
        points=np.array([[5, 6], [7, 8]]),
        point_labels=np.array([1, 0]),
        box=np.array([1, 2, 3, 4]),
    )
    np.testing.assert_array_equal(labels[0], [1, 0, 2, 3])
    np.testing.assert_allclose(coords[0], [[5, 6], [7, 8], [1, 2], [3, 4]])


def test_phase1_1_tall_image_uses_correct_axes():
    # 1000 (h) x 500 (w): long side is HEIGHT -> new size 1024 x 512
    coords, _ = to_decoder_prompt(
        (1000, 500), 1024, points=np.array([[250, 500]]), point_labels=np.array([1])
    )
    np.testing.assert_allclose(coords[0, 0], [256, 512], atol=1e-4)


def test_phase1_1_requires_a_prompt():
    with pytest.raises(ValueError):
        to_decoder_prompt((10, 10), 1024)


# ---------------- center_point_from_mask -----------------------------------
def test_phase1_2_square_center():
    m = np.zeros((11, 21), bool)
    m[2:9, 5:12] = True  # 7x7 square, center at row 5, col 8
    np.testing.assert_array_equal(center_point_from_mask(m), [8, 5])  # (x, y)


def test_phase1_2_point_is_inside_a_ring():
    yy, xx = np.mgrid[:101, :101]
    r = np.hypot(yy - 50, xx - 50)
    ring = (r > 30) & (r < 45)  # centroid (50,50) is OUTSIDE the object
    x, y = center_point_from_mask(ring)
    assert ring[y, x], "the click must land on the object"


def test_phase1_2_image_border_counts_as_boundary():
    m = np.zeros((10, 30), bool)
    m[:, :20] = True  # touches top/bottom/left borders
    x, y = center_point_from_mask(m)
    assert m[y, x]
    assert 4 <= y <= 5 and 4 <= x <= 15


# ---------------- select_mask ----------------------------------------------
def test_phase1_3_select_mask():
    from samphone.sam_onnx import select_mask

    masks = np.zeros((4, 8, 8), np.float32)
    scores = np.array([0.99, 0.2, 0.9, 0.5], np.float32)
    assert (
        select_mask(masks, scores, multimask=True) == 2
    )  # never token 0 in multimask mode
    assert select_mask(masks, scores, multimask=False) == 0
    assert select_mask(masks[:1], scores[:1], multimask=True) == 0
    with pytest.raises(ValueError):
        select_mask(masks[:2], scores[:2], multimask=True)


# ---------------- mask_iou -------------------------------------------------
def test_phase1_4_mask_iou():
    from samphone.metrics import mask_iou

    a = np.zeros((4, 4), bool)
    b = np.zeros((4, 4), bool)
    a[:2] = True  # 8 px
    b[1:3] = True  # 8 px, overlap 4 -> union 12
    assert mask_iou(a, b) == pytest.approx(4 / 12)
    assert isinstance(mask_iou(a, b), float)
    assert mask_iou(a, a) == pytest.approx(1.0)
    assert mask_iou(a, ~a) == pytest.approx(0.0)
    assert mask_iou(np.zeros((3, 3)), np.zeros((3, 3))) == pytest.approx(1.0)
    assert mask_iou(a.astype(np.uint8) * 255, b) == pytest.approx(
        4 / 12
    )  # nonzero == True
    with pytest.raises(ValueError):
        mask_iou(a, np.zeros((4, 5), bool))


# ---------------- make_session_options -------------------------------------
def test_phase1_5_session_options():
    ort = pytest.importorskip("onnxruntime")
    from samphone.profile import PhoneProfile, make_session_options

    so = make_session_options(PhoneProfile(threads=4, graph_optimization="disable"))
    assert so.intra_op_num_threads == 4
    assert so.inter_op_num_threads == 1
    assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert so.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so = make_session_options(PhoneProfile(threads=2, graph_optimization="all"))
    assert so.intra_op_num_threads == 2
    assert so.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert (
        make_session_options(
            PhoneProfile(graph_optimization="basic")
        ).graph_optimization_level
        == ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    )
    with pytest.raises(ValueError):
        make_session_options(PhoneProfile(graph_optimization="turbo"))


# ---------------- time_fn --------------------------------------------------
def test_phase1_6_time_fn():
    from samphone.benchmark import time_fn

    calls = []

    def fn():
        calls.append(1)
        time.sleep(0.002)

    r = time_fn(fn, warmup=3, runs=20)
    assert len(calls) == 23, "warm-up calls must run (untimed) before the timed runs"
    assert r["n"] == 20 and len(r["samples_ms"]) == 20
    for k in (
        "median_ms",
        "mean_ms",
        "std_ms",
        "p10_ms",
        "p90_ms",
        "min_ms",
        "max_ms",
        "iqr_ms",
    ):
        assert isinstance(r[k], float), k
    assert 1.5 < r["median_ms"] < 50, "units must be milliseconds"
    assert r["min_ms"] <= r["p10_ms"] <= r["median_ms"] <= r["p90_ms"] <= r["max_ms"]
