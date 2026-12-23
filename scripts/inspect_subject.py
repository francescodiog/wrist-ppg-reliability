import sys
import numpy as np
from src import config
from src.dataset import load_subject

def valid_intervals(rpeaks):

    times = rpeaks[1:] / config.ECG_HZ
    intervals = np.diff(rpeaks) / config.ECG_HZ
    valid = (intervals >= 0.3) & (intervals <= 2.0)
    return times[valid], intervals[valid]


def hr_from_rpeaks(rpeaks, n_windows):
    beat_times, intervals = valid_intervals(rpeaks)
    beat_hr = 60 / intervals
    hr = np.full(n_windows, np.nan)
    for i in range(n_windows):
        start = i * config.WINDOW_SHIFT_S
        inside = (beat_times >= start) & (beat_times < start + config.WINDOW_LENGTH_S)
        if inside.any():
            hr[i] = beat_hr[inside].mean()
    return hr


def error_at_lag(computed, reference, lag):
    n = len(reference)
    first = computed[max(0, lag): n + min(0, lag)]
    second = reference[max(0, -lag): n - max(0, lag)]
    return np.nanmean(np.abs(first - second))


def print_durations(data):
    print("\nSignal     samples     rate  duration (s)")
    rows = [
        ("ppg", config.PPG_HZ),
        ("acc", config.ACC_HZ),
        ("ecg", config.ECG_HZ),
        ("activity", config.ACTIVITY_HZ),
    ]
    for name, rate in rows:
        n = len(data[name])
        print(f"{name:<9}{n:>9}{rate:>9}{n / rate:>14.2f}")


def print_label_checks(data):
    hr = data["hr"]
    duration = len(data["ppg"]) / config.PPG_HZ
    expected = int((duration - config.WINDOW_LENGTH_S) // config.WINDOW_SHIFT_S) + 1
    print(f"\nHR labels: {len(hr)} (expected from PPG duration: {expected})")
    print(f"HR range: {hr.min():.1f} to {hr.max():.1f} bpm, mean {hr.mean():.1f}")

    computed = hr_from_rpeaks(data["rpeaks"], len(hr))
    print("\nHR recomputed from R-peaks, mean absolute difference from the labels:")
    for lag in range(-3, 4):
        error = error_at_lag(computed, hr, lag)
        print(f"  shift {lag * config.WINDOW_SHIFT_S:+d} s: {error:.2f} bpm")


def print_values(data):
    names = ["ppg", "acc", "ecg", "hr"]
    missing = sum(int((~np.isfinite(data[name])).sum()) for name in names)
    print(f"\nMissing or infinite values: {missing}")

    magnitude = np.linalg.norm(data["acc"], axis=1)
    print(f"Accelerometer shape: {data['acc'].shape}")
    print(f"Accelerometer magnitude, median: {np.median(magnitude):.2f}")


def print_activities(data):
    activity = data["activity"]
    changes = np.flatnonzero(np.diff(activity)) + 1
    starts = np.r_[0, changes]
    ends = np.r_[changes, len(activity)]
    print("\nActivity       start (min)  length (min)")
    for start, end in zip(starts, ends):
        name = config.ACTIVITIES.get(activity[start], f"unknown {activity[start]}")
        to_minutes = config.ACTIVITY_HZ * 60
        print(f"{name:<13}{start / to_minutes:>12.1f}{(end - start) / to_minutes:>14.1f}")


def main():
    subject = sys.argv[1] if len(sys.argv) > 1 else "S1"
    print(f"Subject {subject}")
    data = load_subject(subject)
    print_durations(data)
    print_label_checks(data)
    print_values(data)
    print_activities(data)


if __name__ == "__main__":
    main()
