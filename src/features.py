import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from src import config
from src.baselines import find_local_peaks, spectral_peak
from src.preprocessing import clean_windows, motion_level, power_spectrum

# Features that also get a memory of the previous 30 s.
MEMORY_FEATURES = ["ppg_peak", "difference_peak", "acf_hr", "entropy", "log_motion"]


def share(power):
    total = power.sum(axis=1, keepdims=True)
    return np.divide(power, total, out=np.zeros_like(power), where=total > 0)


def top_peaks(bpm, power, count):
    heights = np.where(find_local_peaks(power, 0), power, 0)
    order = np.argsort(-heights, axis=1)[:, :count]
    height = np.take_along_axis(heights, order, axis=1)
    highest = np.where(height[:, :1] > 0, height[:, :1], 1)
    found = height > 0
    return np.where(found, bpm[order], np.nan), np.where(found, height / highest, np.nan)


def power_near(bpm, power_share, centre):
    near = np.abs(bpm - centre[:, None]) <= config.MOTION_TOLERANCE_BPM
    return np.where(near, power_share, 0).sum(axis=1)


def autocorrelation_hr(ppg):
    n = ppg.shape[1]
    spectrum = np.abs(np.fft.rfft(ppg, n=2 * n, axis=1)) ** 2
    acf = np.fft.irfft(spectrum, axis=1)[:, :n] / (n - np.arange(n))
    acf = np.divide(acf, acf[:, :1], out=np.zeros_like(acf), where=acf[:, :1] > 1e-9)

    low, high = config.HR_RANGE_BPM
    first = int(np.ceil(60 / high * config.PPG_HZ))
    last = int(60 / low * config.PPG_HZ)
    searched = np.where(np.arange(n) < first, 0, acf)[:, : last + 1]
    good = find_local_peaks(searched, 0.85)
    fallback = first + searched[:, first:].argmax(axis=1)
    lag = np.where(good.any(axis=1), good.argmax(axis=1), fallback)
    rows = np.arange(len(acf))
    before, height, after = acf[rows, lag - 1], acf[rows, lag], acf[rows, lag + 1]

    curve = before - 2 * height + after
    move = np.divide(before - after, 2 * curve, out=np.zeros_like(curve),
                     where=curve < -1e-12)
    return 60 * config.PPG_HZ / (lag + np.clip(move, -0.5, 0.5)), height


def build_features(ppg, acc):
    clean_ppg = clean_windows(ppg, config.PPG_HZ)
    bpm, ppg_power = power_spectrum(clean_ppg, config.PPG_HZ)
    _, acc_power = power_spectrum(clean_windows(acc, config.ACC_HZ), config.ACC_HZ)
    ppg_share, acc_share = share(ppg_power), share(acc_power.sum(axis=2))

    low, high = config.HR_RANGE_BPM
    in_range = (bpm >= low) & (bpm <= high)
    peak = spectral_peak(bpm, ppg_share)
    ppg_bpm, ppg_height = top_peaks(bpm, np.where(in_range, ppg_share, 0), 3)
    acc_bpm, acc_height = top_peaks(bpm, acc_share, 2)
    acf_hr, acf_height = autocorrelation_hr(clean_ppg)

    norms = np.linalg.norm(ppg_share, axis=1) * np.linalg.norm(acc_share, axis=1)
    overlap = np.divide((ppg_share * acc_share).sum(axis=1), norms,
                        out=np.zeros(len(norms)), where=norms > 0)
    log_share = np.log(ppg_share, out=np.zeros_like(ppg_share), where=ppg_share > 0)

    # A flat window has no shape: its skewness and kurtosis are set to zero.
    flat = clean_ppg.std(axis=1) == 0
    shape_input = np.where(flat[:, None], np.arange(ppg.shape[1]), clean_ppg)

    return pd.DataFrame({
        # Rhythms of the PPG
        "ppg_peak": peak,
        "ppg_bpm_2": ppg_bpm[:, 1],
        "ppg_bpm_3": ppg_bpm[:, 2],
        "ppg_height_2": ppg_height[:, 1],
        "ppg_height_3": ppg_height[:, 2],
        "difference_peak": spectral_peak(bpm, ppg_share - acc_share),
        "acf_hr": acf_hr,
        # Quality of the PPG
        "acf_height": acf_height,
        "peak_share": power_near(bpm, ppg_share, peak),
        "harmonic_share": power_near(bpm, ppg_share, 2 * peak),
        "entropy": -(ppg_share * log_share).sum(axis=1) / np.log(len(bpm)),
        "skewness": np.where(flat, 0, skew(shape_input, axis=1)),
        "kurtosis": np.where(flat, 0, kurtosis(shape_input, axis=1)),
        "log_ppg_size": np.log10(ppg.std(axis=1) + 1e-3),
        # Movement
        "log_motion": np.log10(motion_level(acc) + 1e-3),
        "acc_bpm_1": acc_bpm[:, 0],
        "acc_bpm_2": acc_bpm[:, 1],
        "acc_height_2": acc_height[:, 1],
        "motion_at_peak": power_near(bpm, acc_share, peak),
        "spectral_overlap": overlap,
    })


def recent_median(values):
    return values.rolling(config.MEMORY_WINDOWS, min_periods=1).median()


def add_memory(features):
    recent = features[MEMORY_FEATURES].rolling(config.MEMORY_WINDOWS, min_periods=1)
    memory = recent.median().add_suffix("_recent")
    peak = recent["ppg_peak"]
    memory["ppg_peak_spread"] = peak.quantile(0.75) - peak.quantile(0.25)
    return features.join(memory)