"""Tests for the optional stability-score rule. No models or data needed."""

import numpy as np

from samphone.sam_onnx import stability_score


def test_stability_score_by_hand():
    logits = np.full((2, 4, 4), -5.0, np.float32)
    logits[0, :2, :2] = 3.0  # crisp: 4 px above +1, the same 4 above -1 -> 1.0
    logits[1, :2, :2] = 3.0  # fuzzy: 4 px above +1 ...
    logits[1, 2:, :2] = 0.0  # ... plus 4 px between -1 and +1 -> 4 / 8
    np.testing.assert_allclose(stability_score(logits), [1.0, 0.5])


def test_stability_score_empty_candidate_is_zero():
    assert stability_score(np.full((1, 3, 3), -9.0, np.float32))[0] == 0.0
