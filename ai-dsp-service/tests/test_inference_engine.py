from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from app.inference_engine import (
    DEFAULT_F_HIGH,
    NOISE_CLASS,
    NORMAL_CLASS,
    PATHOLOGY_CLASS,
    CardioInferenceEngine,
    _f_high_from_metadata,
    _threshold_from_metadata,
    apply_decision_thresholds,
)


@pytest.mark.parametrize(
    ("probs", "expected"),
    [
        ((0.10, 0.15, 0.75), NOISE_CLASS),
        ((0.30, 0.15, 0.55), PATHOLOGY_CLASS),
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


def test_f_high_from_metadata() -> None:
    assert _f_high_from_metadata({}) == pytest.approx(DEFAULT_F_HIGH)
    assert _f_high_from_metadata({"f_high": "40"}) == pytest.approx(40.0)
    with pytest.raises(ValueError):
        _f_high_from_metadata({"f_high": "0.5"})
    with pytest.raises(ValueError):
        _f_high_from_metadata({"f_high": "50.0"})


def test_engine_reads_f_high_from_onnx_metadata(tmp_path: Path) -> None:
    # Minimal valid ONNX graph mapping [1, 1, 1000] -> [1, 3]
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 1000])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3])
    weights = helper.make_tensor("w", TensorProto.FLOAT, [1, 3], [0.0, 0.0, 0.0])
    reduce_node = helper.make_node("ReduceMean", ["input"], ["mean"], axes=[1, 2], keepdims=0)
    add_node = helper.make_node("Add", ["mean", "w"], ["logits"])
    graph = helper.make_graph([reduce_node, add_node], "dummy", [x], [y], [weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    prop = model.metadata_props.add()
    prop.key = "f_high"
    prop.value = "40"
    onnx_path = tmp_path / "dummy_f40.onnx"
    onnx.save(model, str(onnx_path))

    engine = CardioInferenceEngine(onnx_path)
    assert engine.f_high == pytest.approx(40.0)
    assert engine.describe()["f_high"] == pytest.approx(40.0)
