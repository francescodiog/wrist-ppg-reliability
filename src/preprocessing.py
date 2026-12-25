import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import hann

from src import config


def clean_windows(windows, rate):
    sos = butter(config.FILTER_ORDER, config.BAND_HZ, btype="bandpass",
                 fs=rate, output="sos")
    centred = windows - windows.mean(axis=1, keepdims=True)
    filtered = sosfiltfilt(sos, centred, axis=1, padlen=2 * rate)
    filtered = filtered - filtered.mean(axis=1, keepdims=True)
    all_but_window = tuple(range(1, windows.ndim))
    scale = filtered.std(axis=all_but_window, keepdims=True)
    return np.divide(filtered, scale, out=np.zeros_like(filtered), where=scale > 1e-9)


def power_spectrum(windows, rate):

    n_samples = windows.shape[1]
    taper = hann(n_samples, sym=False)
    taper = taper.reshape((1, n_samples) + (1,) * (windows.ndim - 2))
    n_fft = config.SPECTRUM_LENGTH_S * rate
    power = np.abs(np.fft.rfft(windows * taper, n=n_fft, axis=1)) ** 2
    bpm = 60 * np.fft.rfftfreq(n_fft, d=1 / rate)
    in_band = (bpm >= 60 * config.BAND_HZ[0]) & (bpm <= 60 * config.BAND_HZ[1])
    return bpm[in_band], power[:, in_band]
def motion_level(acc_windows):
    return np.linalg.norm(acc_windows, axis=2).std(axis=1)