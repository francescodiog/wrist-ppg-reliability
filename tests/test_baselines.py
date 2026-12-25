import numpy as np
import pytest

from src import config
from src.baselines import constant_hr, motion_aware_peak, spectral_peak
from src.preprocessing import clean_windows, motion_level, power_spectrum

SETTINGS = {"motion_threshold": 0.05, "acc_height": 0.5, "ppg_height": 0.3}


def make_window(hr, steps, motion_in_ppg, acc_size, seed=config.SEED):
    rng = np.random.default_rng(seed)
    ppg_time = np.arange(config.WINDOW_LENGTH_S * config.PPG_HZ) / config.PPG_HZ
    acc_time = np.arange(config.WINDOW_LENGTH_S * config.ACC_HZ) / config.ACC_HZ
    ppg = (np.sin(2 * np.pi * hr / 60 * ppg_time)
           + motion_in_ppg * np.sin(2 * np.pi * steps / 60 * ppg_time)
           + rng.normal(0, 0.2, len(ppg_time)))
    acc = rng.normal(0, 0.003, (len(acc_time), 3))
    acc[:, 2] += 1 + acc_size * np.sin(2 * np.pi * steps / 60 * acc_time)
    return ppg[None, :], acc[None, :, :]


def estimate_both(ppg, acc):
    bpm, ppg_power = power_spectrum(clean_windows(ppg, config.PPG_HZ), config.PPG_HZ)
    _, acc_power = power_spectrum(clean_windows(acc, config.ACC_HZ), config.ACC_HZ)
    acc_power = acc_power.sum(axis=2)
    simple = spectral_peak(bpm, ppg_power)[0]
    aware = motion_aware_peak(bpm, ppg_power, acc_power, motion_level(acc), **SETTINGS)[0]
    return simple, aware


def test_constant_gives_the_same_weight_to_each_subject():
    long_recording, short_recording = np.full(1000, 60.0), np.full(10, 100.0)
    assert constant_hr([long_recording, short_recording]) == 80


def test_motion_level_is_zero_when_still():
    still = np.zeros((1, config.WINDOW_LENGTH_S * config.ACC_HZ, 3))
    still[:, :, 2] = 1
    assert motion_level(still)[0] == 0


def test_motion_aware_method_ignores_the_steps():
    ppg, acc = make_window(hr=130, steps=95, motion_in_ppg=1.5, acc_size=0.4)
    simple, aware = estimate_both(ppg, acc)
    assert simple == pytest.approx(95, abs=2)
    assert aware == pytest.approx(130, abs=2)


def test_both_methods_agree_when_the_wrist_is_still():
    ppg, acc = make_window(hr=65, steps=65, motion_in_ppg=0, acc_size=0.001)
    simple, aware = estimate_both(ppg, acc)
    assert simple == aware == pytest.approx(65, abs=2)


def test_same_rhythm_alone_keeps_the_simple_estimate():
    ppg, acc = make_window(hr=105, steps=105, motion_in_ppg=1, acc_size=0.4)
    simple, aware = estimate_both(ppg, acc)
    assert simple == aware == pytest.approx(105, abs=2)


def test_known_weakness_same_rhythm_with_another_peak():
    ppg, acc = make_window(hr=105, steps=105, motion_in_ppg=0, acc_size=0.4)
    time = np.arange(ppg.shape[1]) / config.PPG_HZ
    ppg = ppg + 0.8 * np.sin(2 * np.pi * 160 / 60 * time)
    simple, aware = estimate_both(ppg, acc)
    assert simple == pytest.approx(105, abs=2)
    assert aware == pytest.approx(160, abs=2)