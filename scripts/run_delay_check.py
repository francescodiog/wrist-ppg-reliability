import time

import numpy as np
import pandas as pd

from scripts.run_baselines import SETTINGS, estimate_subject
from src import config
from src.evaluation import activity_mae, bootstrap_ci, choose_setting, subject_mae
from src.features import add_memory, build_features, recent_median
from src.model import evaluate_fold
from src.windows import load_windows

METHODS = ["c_memory", "c_memory_moved", "model_2", "model_2_moved"]


def shift_without(delays, test_subject):
    return int(round(delays.drop(test_subject).median() * config.PPG_HZ))


def prepare(shift):
    tables, estimates = [], []
    for subject in config.SUBJECTS:
        windows = load_windows(subject, shift)
        features = add_memory(build_features(windows["ppg"], windows["acc"]))
        features.insert(0, "subject", subject)
        features.insert(1, "window", np.arange(len(features)))
        features.insert(2, "activity", windows["activity"])
        features.insert(3, "hr", windows["hr"])
        # The last window has no real signal at its end after the move.
        tables.append(features.iloc[:-1])
        estimates.append(estimate_subject(subject, shift)[1][:, :-1])
    return pd.concat(tables, ignore_index=True), estimates


def baseline_with_memory(table, estimates, test):
    hr = [group.to_numpy() for _, group in table.groupby("subject", sort=False)["hr"]]
    mae = np.array([np.abs(values - truth).mean(axis=1)
                    for values, truth in zip(estimates, hr)])
    chosen = estimates[test][choose_setting(mae, test)]
    return recent_median(pd.Series(chosen)).to_numpy()


def print_gain(label, gain):
    low, high = bootstrap_ci(gain)
    print(f"  {label:<44} {gain.mean():6.2f} bpm  (95% CI {low:.2f} to {high:.2f}), "
          f"better in {(gain > 0).sum()} of {len(gain)} subjects")


def main():
    checks = pd.read_csv(config.TABLE_DIR / "dataset_checks.csv", index_col="subject")
    shifts = {subject: shift_without(checks["delay_start_s"], subject)
              for subject in config.SUBJECTS}
    print("Shift in seconds:", {s: round(n / config.PPG_HZ, 2) for s, n in shifts.items()})

    prepared = {}
    for shift in sorted(set(shifts.values())):
        print(f"Features with a shift of {shift / config.PPG_HZ:.2f} s...", flush=True)
        prepared[shift] = prepare(shift)

    original = pd.read_csv(config.PREDICTION_DIR / "models.csv")
    is_last = original["window"] == original.groupby("subject")["window"].transform("max")
    results = original.loc[~is_last, ["subject", "window", "activity", "hr",
                                      "c_memory", "model_2"]].reset_index(drop=True)

    start = time.time()
    for test, subject in enumerate(config.SUBJECTS):
        table, estimates = prepared[shifts[subject]]
        rows = results["subject"] == subject
        results.loc[rows, "c_memory_moved"] = baseline_with_memory(table, estimates, test)
        values, (target, _) = evaluate_fold(table, subject, memory=True)
        results.loc[rows, "model_2_moved"] = values[target]
        print(f"{subject} done, {(time.time() - start) / 60:.1f} min", flush=True)

    by_subject = subject_mae(results, METHODS)
    by_activity = activity_mae(results, METHODS)
    by_activity.index = by_activity.index.map(config.ACTIVITIES)
    results.to_csv(config.PREDICTION_DIR / "delay_check.csv", index=False)
    by_subject.round(2).to_csv(config.TABLE_DIR / "delay_check_by_subject.csv")
    by_activity.round(2).to_csv(config.TABLE_DIR / "delay_check_by_activity.csv")

    print("\nMAE by subject (bpm)")
    print(by_subject.round(2).to_string())
    print("\nMAE by activity (bpm)")
    print(by_activity.round(2).to_string())
    print("\nMean over subjects")
    print(by_subject.mean().round(2).to_string())
    print("\nReduction of the error")
    print_gain("Moving the PPG, model 2",
               by_subject["model_2"] - by_subject["model_2_moved"])
    print_gain("Moving the PPG, (c) with memory",
               by_subject["c_memory"] - by_subject["c_memory_moved"])
    print_gain("MAIN comparison, original timing",
               by_subject["c_memory"] - by_subject["model_2"])
    print_gain("MAIN comparison, PPG moved",
               by_subject["c_memory_moved"] - by_subject["model_2_moved"])


if __name__ == "__main__":
    main()