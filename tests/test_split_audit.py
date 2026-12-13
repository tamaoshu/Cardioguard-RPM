from __future__ import annotations

import numpy as np

from audit_split import decode_record
from prepare_extended_dataset import DEFAULT_SPLIT_CONFIG, load_split_config
from train import patient_groups_from_record_ids


def _group(source: str, name: str) -> str:
    if source == "NSTDB" and name.startswith(("118e", "119e")):
        return name[:3]
    if source == "MIT-BIH" and name in {"201", "202"}:
        return "201_202"
    return name


def test_special_record_ids_map_to_shared_patient_groups() -> None:
    assert decode_record(118).patient_group == "118"
    assert decode_record(20_011_800).patient_group == "118"
    assert decode_record(20_011_896).patient_group == "118"
    assert decode_record(119).patient_group == "119"
    assert decode_record(20_011_900).patient_group == "119"
    assert decode_record(201).patient_group == "201_202"
    assert decode_record(202).patient_group == "201_202"
    groups = patient_groups_from_record_ids(
        np.asarray([118, 20_011_800, 119, 20_011_996, 201, 202, 304_015])
    )
    assert groups.tolist() == [118, 118, 119, 119, 201, 201, 304_015]


def test_split_v2_has_no_record_or_patient_group_overlap() -> None:
    split = load_split_config(DEFAULT_SPLIT_CONFIG)
    train = split["train"]
    test = split["test"]
    assert isinstance(train, dict)
    assert isinstance(test, dict)

    train_groups = {
        _group(source, name) for source, names in train.items() for name in names
    }
    test_groups = {
        _group(source, name) for source, names in test.items() for name in names
    }
    assert train_groups.isdisjoint(test_groups)


def test_split_v2_excludes_pacemaker_records() -> None:
    split = load_split_config(DEFAULT_SPLIT_CONFIG)
    train = split["train"]
    test = split["test"]
    assert isinstance(train, dict)
    assert isinstance(test, dict)
    all_mit = train["MIT-BIH"] | test["MIT-BIH"]
    assert all_mit.isdisjoint({"102", "104", "107", "217"})
