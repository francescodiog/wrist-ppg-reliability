import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src import config


def cut_windows(signal, rate):
    length = config.WINDOW_LENGTH_S * rate
    shift = config.WINDOW_SHIFT_S * rate
    windows = sliding_window_view(signal, length, axis=0)[::shift]
    # For the accelerometer, put the three axes last: (window, sample, axis).
    return np.moveaxis(windows, -1, 1)


def move_earlier(signal, samples):
    if samples == 0:
        return signal
    return np.concatenate([signal[samples:], np.full(samples, signal[-1])])


def label_windows(activity):
    windows = cut_windows(activity, config.ACTIVITY_HZ)
    codes = np.array(sorted(config.ACTIVITIES))
    counts = np.stack([(windows == code).sum(axis=1) for code in codes], axis=1)
    main = codes[counts.argmax(axis=1)]
    mixed = counts.max(axis=1) < windows.shape[1]
    return main, mixed


def load_windows(subject, ppg_shift=0):
    with np.load(config.PROCESSED_DIR / f"{subject}.npz") as data:
        activity, mixed = label_windows(data["activity"])
        result = {
            "ppg": cut_windows(move_earlier(data["ppg"], ppg_shift), config.PPG_HZ),
            "acc": cut_windows(data["acc"], config.ACC_HZ),
            "hr": data["hr"],
            "activity": activity,
            "mixed": mixed,
        }
    lengths = {name: len(values) for name, values in result.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{subject}: different number of windows {lengths}")
    return result