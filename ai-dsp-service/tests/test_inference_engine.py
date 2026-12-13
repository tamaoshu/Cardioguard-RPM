from __future__ import annotations

import numpy as np
import pytest

from app.inference_engine import (
    NOISE_CLASS,
    NORMAL_CLASS,
    PATHOLOGY_CLASS,
    _threshold_from_metadata,
    apply_decision_thresholds,
)


@pytest.mark.parametrize(
    ("probs", "expected"),
    [
        ((0.10, 0.15, 0.75), NOISE_CLASS),  # noise override wins
        ((0.30, 0.15, 0.55), PATHOLOGY_CLASS),  # p_arr >= 0.10, noise below 0.70
        ((0.92, 0.05, 0.03), NORMAL_CLASS),
    ],
)
def test_decision_rule_order(probs: tuple[float, float, float], expected: int) -> None:
    got = apply_decision_thresholds(np.array(probs), tau=0.10, noise_threshold=0.70)
    assert got == expected


def test_decision_rule_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        apply_decision_thresholds(np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        apply_decision_thresholds(np.array([np.nan, 0.5, 0.5]))


def test_threshold_from_metadata() -> None:
    meta = {"tau_arrhythmia": "0.1", "tau_noise": "0.7"}
    assert _threshold_from_metadata(meta, "tau_arrhythmia", 0.5) == pytest.approx(0.1)
    assert _threshold_from_metadata(meta, "missing", 0.5) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        _threshold_from_metadata({"tau_noise": "1.5"}, "tau_noise", 0.5)
