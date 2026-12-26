import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.evaluation import (activity_mae, bootstrap_ci, personal_offset, subject_mae,
                            windows_between)

CONDITIONS = ["none", "R2", "R5", "R10", "M5"]
COMPARISONS = [  # (label, reference, condition)
    ("MAIN: R5 against no calibration", "none", "R5"),
    ("MAIN: M5 against R5", "R5", "M5"),
    ("R2 against no calibration", "none", "R2"),
    ("R10 against no calibration", "none", "R10"),
    ("M5 against no calibration", "none", "M5"),
]


def first_time(activity, codes):
    return np.flatnonzero(np.isin(activity, codes))[0] / config.ACTIVITY_HZ


def recalibrate(data, activity):
    rest = first_time(activity, [1])
    movement = first_time(activity, config.MOVEMENT_CODES)

    def inside(start, minutes):
        return windows_between(data["window"], start, start + 60 * minutes)

    calibration = {
        "R2": inside(rest, 2), "R5": inside(rest, 5), "R10": inside(rest, 10),
        "M5": inside(rest, 3) | inside(movement, 2),
    }
    start = max(rest + 600, movement + 120) + config.GAP_S
    later = windows_between(data["window"], start, np.inf)

    offsets = {name: personal_offset(data["hr"], data["model_2"], use)
               for name, use in calibration.items()}
    offsets["ideal"] = personal_offset(data["hr"], data["model_2"], later)

    result = data.loc[later, ["subject", "activity", "hr"]].copy()
    result["none"] = data.loc[later, "model_2"]
    for name, offset in offsets.items():
        result[name] = result["none"] + offset
    sitting = 100 * (data.loc[calibration["R10"], "activity"] == 1).mean()
    return result, {**offsets, "sitting_in_R10_pct": sitting}


def main():
    models = pd.read_csv(config.PREDICTION_DIR / "models.csv")
    results, offsets = [], {}
    for subject in config.SUBJECTS:
        with np.load(config.PROCESSED_DIR / f"{subject}.npz") as file:
            activity = file["activity"]
        result, offsets[subject] = recalibrate(models[models["subject"] == subject], activity)
        results.append(result)
    results = pd.concat(results, ignore_index=True)
    offsets = pd.DataFrame(offsets).T

    methods = CONDITIONS + ["ideal"]
    by_subject = subject_mae(results, methods)
    by_activity = activity_mae(results, methods)
    by_activity.index = by_activity.index.map(config.ACTIVITIES)
    by_subject.join(offsets.add_prefix("offset_")).round(2).to_csv(
        config.TABLE_DIR / "recalibration_by_subject.csv", index_label="subject")
    by_activity.round(2).to_csv(config.TABLE_DIR / "recalibration_by_activity.csv")

    print("Offset added to the estimates (bpm)")
    print(offsets.round(1).to_string())
    print("\nMAE by subject, on the same later windows (bpm)")
    print(by_subject.round(2).to_string())
    print("\nMAE by activity (bpm)")
    print(by_activity.round(2).to_string())
    print("\nMean over subjects (bpm)")
    print(by_subject.mean().round(2).to_string())

    print("\nReduction of the error (positive: the first condition is better)")
    for label, reference, condition in COMPARISONS:
        gain = by_subject[reference] - by_subject[condition]
        low, high = bootstrap_ci(gain)
        worse = ", ".join(gain.index[gain < 0]) or "none"
        print(f"  {label:<33}{gain.mean():6.2f}  (95% CI {low:.2f} to {high:.2f})  "
              f"worse: {(gain < 0).sum()} ({worse})")

    figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    rows = np.arange(len(by_subject))
    axis.hlines(rows, by_subject[["none", "R5", "M5"]].min(axis=1),
                by_subject[["none", "R5", "M5"]].max(axis=1), color="#dddddd", linewidth=2)
    for name, label, colour, marker in [
            ("none", "No calibration", "#555555", "o"),
            ("R5", "5 min at rest", "#2a78d6", "s"),
            ("M5", "3 min at rest + 2 min moving", "#d9622b", "^")]:
        axis.scatter(by_subject[name], rows, label=label, color=colour, marker=marker,
                     s=55, zorder=3)
    axis.set_yticks(rows, by_subject.index)
    axis.invert_yaxis()
    axis.set(xlabel="MAE on the later windows (bpm)", xlim=(0, None))
    axis.set_title("Effect of a personal offset on model 2", loc="left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(config.FIGURE_DIR / "recalibration.png", dpi=150)


if __name__ == "__main__":
    main()