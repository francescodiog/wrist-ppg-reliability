import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import add_memory, build_features, recent_median, top_peaks
from tests.test_baselines import make_window


@pytest.mark.parametrize("hr", [50, 75, 120, 170])
def test_rhythm_features_find_the_known_hr(hr):
    ppg, acc = make_window(hr=hr, steps=95, motion_in_ppg=0, acc_size=0.001)
    row = build_features(ppg, acc).iloc[0]
    assert row["ppg_peak"] == pytest.approx(hr, abs=2)
    assert row["acf_hr"] == pytest.approx(hr, abs=3)


def test_movement_features_find_the_steps():
    ppg, acc = make_window(hr=130, steps=95, motion_in_ppg=1.5, acc_size=0.4)
    row = build_features(ppg, acc).iloc[0]
    assert row["ppg_peak"] == pytest.approx(95, abs=2)
    assert row["acc_bpm_1"] == pytest.approx(95, abs=2)
    assert row["ppg_bpm_2"] == pytest.approx(130, abs=2)
    assert row["difference_peak"] == pytest.approx(130, abs=2)


def test_noise_has_lower_quality_than_a_clean_pulse():
    ppg, acc = make_window(hr=75, steps=95, motion_in_ppg=0, acc_size=0.001)
    noise = np.random.default_rng(config.SEED).normal(size=ppg.shape)
    clean, dirty = build_features(np.vstack([ppg, noise]), np.vstack([acc, acc])).to_numpy()
    names = list(build_features(ppg, acc).columns)
    assert clean[names.index("entropy")] < dirty[names.index("entropy")]
    assert clean[names.index("acf_height")] > dirty[names.index("acf_height")]


def test_peaks_are_sorted_and_missing_ones_are_nan():
    bpm = np.arange(7.0)
    frequency, height = top_peaks(bpm, np.array([[0, 1, 0, 4, 0, 0, 0.0]]), 3)
    np.testing.assert_array_equal(frequency[0], [3, 1, np.nan])
    np.testing.assert_array_equal(height[0], [1, 0.25, np.nan])


def test_flat_signals_do_not_give_infinite_values():
    ppg = np.full((1, config.WINDOW_LENGTH_S * config.PPG_HZ), 3.0)
    acc = np.ones((1, config.WINDOW_LENGTH_S * config.ACC_HZ, 3))
    assert not np.isinf(build_features(ppg, acc).to_numpy()).any()


def test_memory_uses_the_current_and_the_15_previous_windows():
    values = pd.Series(np.arange(40.0))
    assert config.MEMORY_WINDOWS == 16
    assert recent_median(values)[0] == 0
    assert recent_median(values)[30] == np.median(np.arange(15, 31))


def test_memory_never_uses_future_windows():
    rng = np.random.default_rng(config.SEED)
    names = ["ppg_peak", "difference_peak", "acf_hr", "entropy", "log_motion"]
    features = pd.DataFrame(rng.normal(size=(60, 5)), columns=names)
    before = add_memory(features)
    changed = features.copy()
    changed.iloc[31:] = 1000
    pd.testing.assert_frame_equal(add_memory(changed).iloc[:31], before.iloc[:31])