import numpy as np
from scipy.ndimage import maximum_filter1d

from src import config


def constant_hr(training_hr):
    return np.mean([np.mean(hr) for hr in training_hr])


def find_local_peaks(power, min_height):
    peaks = np.zeros(power.shape, dtype=bool)
    middle = power[:, 1:-1]
    peaks[:, 1:-1] = (middle > power[:, :-2]) & (middle >= power[:, 2:])
    return peaks & (power >= min_height * power.max(axis=1, keepdims=True))


def spectral_peak(bpm, ppg_power):
    low, high = config.HR_RANGE_BPM
    allowed = (bpm >= low) & (bpm <= high)
    return bpm[np.where(allowed, ppg_power, -1).argmax(axis=1)]


def motion_aware_peak(bpm, ppg_power, acc_power, motion,
                      motion_threshold, acc_height, ppg_height):

    estimate = spectral_peak(bpm, ppg_power)

    # Reject every frequency closer to a movement peak than the resolution.
    step = bpm[1] - bpm[0]
    reach = int(config.MOTION_TOLERANCE_BPM / step)
    near_motion = maximum_filter1d(
        find_local_peaks(acc_power, acc_height).astype(np.uint8),
        size=2 * reach + 1, axis=1, mode="constant",
    ).astype(bool)

    low, high = config.HR_RANGE_BPM
    in_range = (bpm >= low) & (bpm <= high)
    in_range_power = np.where(in_range, ppg_power, 0)
    candidates = find_local_peaks(in_range_power, ppg_height) & in_range & ~near_motion

    replace = (motion > motion_threshold) & candidates.any(axis=1)
    best = bpm[np.where(candidates, ppg_power, -1).argmax(axis=1)]
    return np.where(replace, best, estimate)