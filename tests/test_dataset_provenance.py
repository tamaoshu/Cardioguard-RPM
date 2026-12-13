from __future__ import annotations

import numpy as np

import preprocess_data as pp
from prepare_extended_dataset import (
    _sample_noise_segment,
    _window_set,
    mix_noise_onto_normal_windows,
)


def test_segment_and_label_keeps_true_starts_after_ambiguous_windows() -> None:
    n = pp.WINDOW_SAMPLES + 2 * pp.STEP_SAMPLES
    signal = np.sin(np.linspace(0.0, 20.0, n, dtype=np.float64))
    labels = np.zeros(n, dtype=np.int64)

    X, y, starts = pp.segment_and_label_with_starts(signal, labels)

    assert X.shape == (3, pp.WINDOW_SAMPLES)
    assert y.tolist() == [pp.LABEL_NORMAL] * 3
    assert starts.tolist() == [0, pp.STEP_SAMPLES, 2 * pp.STEP_SAMPLES]


def test_noise_sampling_uses_disjoint_time_halves() -> None:
    track = np.arange(10_000, dtype=np.float64)
    tracks = {"bw": track}
    length = pp.WINDOW_SAMPLES
    midpoint = track.size // 2

    for seed in range(20):
        _, train_name, train_start = _sample_noise_segment(
            tracks,
            length,
            np.random.default_rng(seed),
            split_name="train",
        )
        _, test_name, test_start = _sample_noise_segment(
            tracks,
            length,
            np.random.default_rng(seed),
            split_name="test",
        )
        assert train_name == test_name == "bw"
        assert train_start + length <= midpoint
        assert test_start >= midpoint


def test_noise_mix_preserves_ecg_time_and_records_noise_provenance() -> None:
    clean = _window_set(
        np.stack(
            [
                np.linspace(-1.0, 1.0, pp.WINDOW_SAMPLES, dtype=np.float32),
                np.linspace(1.0, -1.0, pp.WINDOW_SAMPLES, dtype=np.float32),
            ]
        ),
        np.asarray([pp.LABEL_NORMAL, pp.LABEL_NORMAL]),
        np.asarray([100, 101]),
        np.asarray([720, 1440]),
        np.asarray([pp.FS_ORIG, pp.FS_ORIG]),
    )
    tracks = {"em": np.sin(np.linspace(0.0, 100.0, 10_000))}

    mixed = mix_noise_onto_normal_windows(
        clean,
        tracks,
        split_name="test",
        fraction=1.0,
        seed=7,
    )

    assert mixed.y.tolist() == [pp.LABEL_NOISE, pp.LABEL_NOISE]
    assert set(zip(mixed.record_ids, mixed.window_starts, mixed.fs)) == {
        (100, 720, pp.FS_ORIG),
        (101, 1440, pp.FS_ORIG),
    }
    assert set(mixed.noise_tracks) == {"em"}
    assert np.all(mixed.noise_starts >= 5_000)
    assert np.all(mixed.noise_fs == pp.FS_TARGET)
