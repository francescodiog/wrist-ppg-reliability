import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from scripts.inspect_subject import error_at_lag, hr_from_rpeaks, valid_intervals
from scripts.plot_subject import find_segments, motion_level
from src import config
from src.dataset import load_subject

MOVEMENT_CODES = [2, 3, 4, 7]  # stairs, table soccer, cycling, walking
QUIET_G = 0.02                 # motion level below which the wrist is still
EDGE_S = 40 * 60               # length of the first and last part of the session
MIN_RUN_S = 30                 # shortest still period used for the delay
MIN_CORRELATION = 0.7          # below this the delay is not reliable
GRID_S = 0.05                  # time step of the comparison

def pulse_intervals(ppg, typical_interval):
    band = butter(2, [0.5, 5], btype="bandpass", fs=config.PPG_HZ, output="sos")
    slope = np.gradient(sosfiltfilt(band, ppg))
    rises, _ = find_peaks(slope, height=0.4 * np.percentile(slope, 98),
                          distance=int(0.6 * typical_interval * config.PPG_HZ))
    times = rises[1:] / config.PPG_HZ
    intervals = np.diff(rises) / config.PPG_HZ
    valid = np.abs(intervals / np.median(intervals) - 1) < 0.3
    return times[valid], intervals[valid]

def quiet_runs(motion, first_s, last_s):
    quiet = np.r_[False, motion < QUIET_G, False].astype(int)
    starts = np.flatnonzero(np.diff(quiet) == 1)
    ends = np.flatnonzero(np.diff(quiet) == -1) - 1
    runs = []
    for start, end in zip(starts, ends):
        start_s = max(start * config.WINDOW_SHIFT_S, first_s)
        end_s = min(end * config.WINDOW_SHIFT_S + config.WINDOW_LENGTH_S, last_s)
        if end_s - start_s >= MIN_RUN_S:
            runs.append((start_s, end_s))
    return runs

def wrist_delay(data, motion, first_s, last_s):

    beat_times, beat_intervals = valid_intervals(data["rpeaks"])
    lags = np.arange(-3, 3 + GRID_S / 2, GRID_S)
    products = np.zeros(len(lags))
    ecg_power = np.zeros(len(lags))
    ppg_power = 0.0

    for start, end in quiet_runs(motion, first_s, last_s):
        ppg = data["ppg"][int(start * config.PPG_HZ): int(end * config.PPG_HZ)]
        inside = (beat_times >= start) & (beat_times < end)
        if inside.sum() < 15:
            continue
        times, intervals = pulse_intervals(ppg, np.median(beat_intervals[inside]))
        if len(times) < 15:
            continue
        grid = np.arange(start + times[0], start + times[-1], GRID_S)
        wrist = np.interp(grid, start + times, intervals)
        wrist = wrist - wrist.mean()
        ppg_power += np.sum(wrist ** 2)
        for i, lag in enumerate(lags):
            ecg = np.interp(grid - lag, beat_times, beat_intervals)
            ecg = ecg - ecg.mean()
            products[i] += np.sum(wrist * ecg)
            ecg_power[i] += np.sum(ecg ** 2)

    if ppg_power == 0:
        return np.nan, np.nan
    correlation = products / np.sqrt(ppg_power * ecg_power)
    best = np.argmax(correlation)
    if correlation[best] < MIN_CORRELATION:
        return np.nan, correlation[best]
    return lags[best], correlation[best]


def check_labels(data):
    computed = hr_from_rpeaks(data["rpeaks"], len(data["hr"]))
    errors = {lag: error_at_lag(computed, data["hr"], lag) for lag in range(-3, 4)}
    difference = np.abs(computed - data["hr"])
    times, _ = valid_intervals(data["rpeaks"])
    return {
        "bad_intervals": len(data["rpeaks"]) - 1 - len(times),
        "label_error": errors[0],
        "label_error_median": np.nanmedian(difference),
        "over_5bpm_pct": 100 * np.nanmean(difference > 5),
        "best_shift_s": min(errors, key=errors.get) * config.WINDOW_SHIFT_S,
    }


def check_subject(subject, data):

    duration = len(data["ppg"]) / config.PPG_HZ
    durations = [len(data["acc"]) / config.ACC_HZ, len(data["ecg"]) / config.ECG_HZ,
                 len(data["activity"]) / config.ACTIVITY_HZ]
    expected = int((duration - config.WINDOW_LENGTH_S) // config.WINDOW_SHIFT_S) + 1
    n_missing = sum(int((~np.isfinite(data[name])).sum()) for name in ["ppg", "acc", "hr"])

    segments = find_segments(data["activity"])
    first_movement = min(start for code, start, _ in segments if code in MOVEMENT_CODES)
    first_10_min = data["activity"][: 10 * 60 * config.ACTIVITY_HZ]

    motion = motion_level(np.linalg.norm(data["acc"], axis=1))
    delay_start, corr_start = wrist_delay(data, motion, 0, EDGE_S)
    delay_end, corr_end = wrist_delay(data, motion, duration - EDGE_S, duration)

    return {
        "subject": subject,
        "minutes": duration / 60,
        "max_gap_s": max(abs(value - duration) for value in durations),
        "windows": len(data["hr"]),
        "extra_windows": len(data["hr"]) - expected,
        "missing": n_missing,
        "hr_min": data["hr"].min(),
        "hr_mean": data["hr"].mean(),
        "hr_max": data["hr"].max(),
        **check_labels(data),
        "first_movement_min": first_movement / 60,
        "sitting_in_first_10_min": 10 * np.mean(first_10_min == 1),
        "delay_start_s": delay_start,
        "corr_start": corr_start,
        "delay_end_s": delay_end,
        "corr_end": corr_end,
    }


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject in config.SUBJECTS:
        print(f"Checking {subject}...", flush=True)
        data = load_subject(subject)
        rows.append(check_subject(subject, data))
        np.savez_compressed(
            config.PROCESSED_DIR / f"{subject}.npz",
            ppg=data["ppg"], acc=data["acc"], hr=data["hr"], activity=data["activity"],
        )
        del data  # free the memory before loading the next subject

    table = pd.DataFrame(rows).round(2)
    table.to_csv(config.TABLE_DIR / "dataset_checks.csv", index=False)
    names = list(table.columns)
    for columns in (names[:9], names[:1] + names[9:14], names[:1] + names[14:]):
        print()
        print(table[columns].to_string(index=False))
    print(f"\nTotal windows: {table['windows'].sum()}")


if __name__ == "__main__":
    main()