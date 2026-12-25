from itertools import product

import numpy as np
import pandas as pd

from src import config
from src.baselines import constant_hr, motion_aware_peak, spectral_peak
from src.evaluation import activity_mae, bootstrap_ci, choose_setting, subject_mae
from src.preprocessing import clean_windows, motion_level, power_spectrum
from src.windows import load_windows

METHODS = ["constant", "ppg_peak", "motion_aware"]
SETTINGS = list(product(config.MOTION_THRESHOLDS_G, config.ACC_PEAK_HEIGHTS,
                        config.PPG_PEAK_HEIGHTS))


def estimate_subject(subject, ppg_shift=0):
    windows = load_windows(subject, ppg_shift)
    bpm, ppg_power = power_spectrum(
        clean_windows(windows["ppg"], config.PPG_HZ), config.PPG_HZ)
    _, acc_power = power_spectrum(
        clean_windows(windows["acc"], config.ACC_HZ), config.ACC_HZ)
    acc_power = acc_power.sum(axis=2)
    motion = motion_level(windows["acc"])

    table = pd.DataFrame({
        "subject": subject,
        "window": np.arange(len(windows["hr"])),
        "activity": windows["activity"],
        "mixed": windows["mixed"],
        "motion": motion,
        "hr": windows["hr"],
        "ppg_peak": spectral_peak(bpm, ppg_power),
    })
    all_settings = np.stack([
        motion_aware_peak(bpm, ppg_power, acc_power, motion, *setting)
        for setting in SETTINGS
    ])
    return table, all_settings


def print_summary(by_subject):
    print("\nMean over subjects")
    for method in METHODS:
        low, high = bootstrap_ci(by_subject[method])
        print(f"  {method:<13} MAE {by_subject[method].mean():6.2f} bpm  "
              f"(SD {by_subject[method].std():5.2f}, 95% CI {low:.2f} to {high:.2f})")

    print("\nDifference from motion_aware (positive: motion_aware is better)")
    for method in ["constant", "ppg_peak"]:
        difference = by_subject[method] - by_subject["motion_aware"]
        low, high = bootstrap_ci(difference)
        print(f"  {method:<13} {difference.mean():6.2f} bpm  (95% CI {low:.2f} to {high:.2f}), "
              f"better in {(difference > 0).sum()} of {len(difference)} subjects")


def main():
    tables, estimates = [], []
    for subject in config.SUBJECTS:
        print(f"Estimating {subject}...", flush=True)
        table, all_settings = estimate_subject(subject)
        tables.append(table)
        estimates.append(all_settings)

    setting_mae = np.array([
        np.abs(all_settings - table["hr"].to_numpy()).mean(axis=1)
        for table, all_settings in zip(tables, estimates)
    ])

    chosen = []
    for test, table in enumerate(tables):
        training_hr = [other["hr"] for i, other in enumerate(tables) if i != test]
        best = choose_setting(setting_mae, test)
        table["constant"] = constant_hr(training_hr)
        table["motion_aware"] = estimates[test][best]
        chosen.append(SETTINGS[best])

    results = pd.concat(tables, ignore_index=True)
    by_subject = subject_mae(results, METHODS)
    by_activity = activity_mae(results, METHODS)
    by_activity.index = by_activity.index.map(config.ACTIVITIES)
    settings = pd.DataFrame(chosen, index=by_subject.index,
                            columns=["motion_threshold", "acc_height", "ppg_height"])

    config.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.PREDICTION_DIR / "baselines.csv", index=False)
    by_subject.join(settings).round(2).to_csv(config.TABLE_DIR / "baselines_by_subject.csv")
    by_activity.round(2).to_csv(config.TABLE_DIR / "baselines_by_activity.csv")

    print("\nMAE by subject (bpm), with the settings chosen for motion_aware")
    print(by_subject.join(settings).round(2).to_string())
    print("\nMAE by activity (bpm)")
    print(by_activity.round(2).to_string())
    print_summary(by_subject)


if __name__ == "__main__":
    main()