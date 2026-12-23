import numpy as np
import pytest

from src import config
from src.preprocessing import clean_windows, power_spectrum


def make_ppg(hr, seed=config.SEED):
    rng = np.random.default_rng(seed)
    time = np.arange(config.WINDOW_LENGTH_S * config.PPG_HZ) / config.PPG_HZ
    beat = hr / 60
    pulse = np.sin(2 * np.pi * beat * time) + 0.4 * np.sin(4 * np.pi * beat * time)
    drift = 5 * np.sin(2 * np.pi * 0.05 * time)
    noise = rng.normal(0, 0.5, len(time))
    return (pulse + drift + noise)[None, :]


@pytest.mark.parametrize("hr", [45, 60, 75, 90, 120, 150, 180])
def test_spectral_peak_finds_the_known_hr(hr):
    clean = clean_windows(make_ppg(hr), config.PPG_HZ)
    bpm, power = power_spectrum(clean, config.PPG_HZ)
    assert abs(bpm[power[0].argmax()] - hr) <= 2


def test_filter_keeps_the_pulse_and_removes_the_rest():
    time = np.arange(config.WINDOW_LENGTH_S * config.PPG_HZ) / config.PPG_HZ
    pulse = np.sin(2 * np.pi * 1.5 * time)
    fast = np.sin(2 * np.pi * 12 * time)
    clean = clean_windows((pulse + 3 + fast)[None, :], config.PPG_HZ)[0]
    # The first and last second are left out: the filter is less accurate there.
    centre = slice(config.PPG_HZ, -config.PPG_HZ)
    assert np.corrcoef(clean[centre], pulse[centre])[0, 1] > 0.99


def test_scaling():
    clean = clean_windows(make_ppg(75), config.PPG_HZ)
    assert clean.mean() == pytest.approx(0, abs=1e-9)
    assert clean.std() == pytest.approx(1)


def test_windows_do_not_influence_each_other():
    first, second = make_ppg(60), make_ppg(150, seed=1)
    together = clean_windows(np.vstack([first, second]), config.PPG_HZ)
    np.testing.assert_allclose(together[0], clean_windows(first, config.PPG_HZ)[0])


def test_flat_window_gives_zeros():
    flat = np.full((1, config.WINDOW_LENGTH_S * config.PPG_HZ), 7.0)
    assert np.all(clean_windows(flat, config.PPG_HZ) == 0)


def test_ppg_and_accelerometer_share_the_same_frequencies():
    # A movement at 2 Hz (120 per minute) on the first accelerometer axis.
    time = np.arange(config.WINDOW_LENGTH_S * config.ACC_HZ) / config.ACC_HZ
    acc = np.zeros((1, len(time), 3))
    acc[0, :, 0] = np.sin(2 * np.pi * 2 * time)
    acc_bpm, acc_power = power_spectrum(clean_windows(acc, config.ACC_HZ), config.ACC_HZ)
    ppg_bpm, _ = power_spectrum(clean_windows(make_ppg(75), config.PPG_HZ), config.PPG_HZ)
    np.testing.assert_allclose(acc_bpm, ppg_bpm)
    assert abs(acc_bpm[acc_power[0, :, 0].argmax()] - 120) <= 1



def test_strongest_accelerometer_axis_stays_strongest():
    time = np.arange(config.WINDOW_LENGTH_S * config.ACC_HZ) / config.ACC_HZ
    wave = np.sin(2 * np.pi * 2 * time)
    acc = np.stack([wave, 0.1 * wave, 0 * wave], axis=1)[None, :, :]
    spread = clean_windows(acc, config.ACC_HZ)[0].std(axis=0)
    assert spread[0] / spread[1] == pytest.approx(10)
    assert spread[2] == 0