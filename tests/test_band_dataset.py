from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import sosfiltfilt

import preprocess_data as pp
from dsp_filter import design_bandpass_sos
from prepare_extended_dataset import (
    LABEL_REF_F_HIGH,
    SNR_REF_F_HIGH,
    _window_set,
    mix_noise_onto_normal_windows,
)


def _high_freq_power_fraction(X: np.ndarray, *, fs: float = 100.0, cutoff_hz: float = 15.0) -> np.ndarray:
    freqs = np.fft.rfftfreq(X.shape[1], d=1.0 / fs)
    power = np.abs(np.fft.rfft(X.astype(np.float64), axis=1)) ** 2
    total = np.sum(power, axis=1) + 1e-18
    hf = np.sum(power[:, freqs > cutoff_hz], axis=1)
    return hf / total


def test_label_signal_keeps_labels_invariant_across_bands() -> None:
    n = pp.WINDOW_SAMPLES
    pad = pp.BURN_IN_SAMPLES
    t = np.arange(n + 2 * pad, dtype=np.float64) / float(pp.FS_TARGET)
    # 1 Hz ECG-like wave below MV_MAX plus a 25 Hz component that exceeds MV_MAX at 40 Hz only.
    raw = 0.8 * np.sin(2.0 * np.pi * 1.2 * t) + 5.5 * np.sin(2.0 * np.pi * 25.0 * t)
    sos_ref = design_bandpass_sos(fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=LABEL_REF_F_HIGH)
    sos_40 = design_bandpass_sos(fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=40.0)
    sig_ref = sosfiltfilt(sos_ref, raw)[pad : pad + n]
    sig_40 = sosfiltfilt(sos_40, raw)[pad : pad + n]
    labels = np.zeros(n, dtype=np.int64)

    assert not pp.is_invalid_amplitude(sig_ref)
    assert pp.is_invalid_amplitude(sig_40)

    _, y_8, s_8 = pp.segment_and_label_with_starts(sig_ref, labels, label_signal=sig_ref)
    _, y_40, s_40 = pp.segment_and_label_with_starts(sig_40, labels, label_signal=sig_ref)

    assert y_8.tolist() == [pp.LABEL_NORMAL]
    assert y_40.tolist() == y_8.tolist()
    assert s_40.tolist() == s_8.tolist()


def test_filtered_noise_mixing_eliminates_out_of_band_leakage_and_matches_keys() -> None:
    rng = np.random.default_rng(123)
    n_track = 12_000
    t_win = np.arange(pp.WINDOW_SAMPLES, dtype=np.float64) / float(pp.FS_TARGET)
    # Synthetic clean signals with both 2 Hz cardiac band and 25 Hz HF component
    raw_clean = np.stack(
        [
            np.sin(2.0 * np.pi * 2.0 * t_win) + 0.5 * np.sin(2.0 * np.pi * 25.0 * t_win),
            np.cos(2.0 * np.pi * 1.5 * t_win) + 0.4 * np.sin(2.0 * np.pi * 28.0 * t_win),
            np.sin(2.0 * np.pi * 3.0 * t_win) + 0.3 * np.cos(2.0 * np.pi * 22.0 * t_win),
        ],
        axis=0,
    )
    raw_noise = rng.normal(0.0, 1.0, size=n_track)
    tracks_raw = {"em": raw_noise}

    sos_8 = design_bandpass_sos(fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=8.0)
    sos_40 = design_bandpass_sos(fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=SNR_REF_F_HIGH)

    clean_8 = np.stack([sosfiltfilt(sos_8, row) for row in raw_clean], axis=0)
    clean_40 = np.stack([sosfiltfilt(sos_40, row) for row in raw_clean], axis=0)
    tracks_8 = {"em": sosfiltfilt(sos_8, raw_noise)}
    tracks_40 = {"em": sosfiltfilt(sos_40, raw_noise)}

    base_ws = _window_set(
        np.stack([pp.zscore_normalize(r).astype(np.float32) for r in clean_8], axis=0),
        np.asarray([pp.LABEL_NORMAL, pp.LABEL_NORMAL, pp.LABEL_NORMAL]),
        np.asarray([100, 105, 111]),
        np.asarray([720, 1440, 2160]),
        np.asarray([pp.FS_ORIG, pp.FS_ORIG, pp.FS_ORIG]),
    )

    mixed_8 = mix_noise_onto_normal_windows(
        base_ws,
        tracks_raw,
        split_name="test",
        fraction=1.0,
        seed=42,
        clean_target=clean_8,
        clean_ref=clean_40,
        tracks_target=tracks_8,
        tracks_ref=tracks_40,
    )
    mixed_40 = mix_noise_onto_normal_windows(
        base_ws,
        tracks_raw,
        split_name="test",
        fraction=1.0,
        seed=42,
        clean_target=clean_40,
        clean_ref=clean_40,
        tracks_target=tracks_40,
        tracks_ref=tracks_40,
    )

    assert np.array_equal(mixed_8.y, mixed_40.y)
    assert np.array_equal(mixed_8.record_ids, mixed_40.record_ids)
    assert np.array_equal(mixed_8.window_starts, mixed_40.window_starts)
    assert np.array_equal(mixed_8.noise_tracks, mixed_40.noise_tracks)
    assert np.array_equal(mixed_8.noise_starts, mixed_40.noise_starts)
    assert np.array_equal(mixed_8.fs, mixed_40.fs)

    hf_8 = _high_freq_power_fraction(mixed_8.X)
    hf_40 = _high_freq_power_fraction(mixed_40.X)
    assert float(np.median(hf_8)) < 1e-4
    assert float(np.median(hf_40)) > 1e-2


def test_mix_noise_rejects_partial_filtered_kwargs() -> None:
    clean = _window_set(
        np.ones((1, pp.WINDOW_SAMPLES), dtype=np.float32),
        np.asarray([pp.LABEL_NORMAL]),
        np.asarray([100]),
        np.asarray([720]),
        np.asarray([pp.FS_ORIG]),
    )
    tracks = {"bw": np.ones(10_000, dtype=np.float64)}
    with pytest.raises(ValueError):
        mix_noise_onto_normal_windows(
            clean,
            tracks,
            split_name="test",
            fraction=1.0,
            clean_target=np.ones((1, pp.WINDOW_SAMPLES), dtype=np.float64),
        )
