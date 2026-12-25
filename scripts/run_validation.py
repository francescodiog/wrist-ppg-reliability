import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from src import config
from src.agreement import limits_of_agreement, slope_with_ci
from src.evaluation import bootstrap_ci

METHODS = ["c", "c_memory", "model_1", "model_2"]
MAIN_METHOD = "model_2"
BLUE = "#2a78d6"


def window_errors(results, method):
    error = results[method] - results["hr"]
    return pd.DataFrame({
        "mae": error.abs(),
        "bias": error,
        "within_5": 100.0 * (error.abs() <= 5),
        "within_10": 100.0 * (error.abs() <= 10),
    })


def with_ci(value, interval):
    return f"{value:.1f} ({interval[0]:.1f} to {interval[1]:.1f})"


def summarize_method(results, method):
    errors = window_errors(results, method)
    by_subject = errors.groupby(results["subject"], sort=False).mean()
    limits, intervals = limits_of_agreement(errors["bias"], results["subject"])
    row = {name: with_ci(by_subject[name].mean(), bootstrap_ci(by_subject[name]))
           for name in ["mae", "within_5", "within_10"]}
    for name, value, interval in zip(["bias", "lower_limit", "upper_limit"],
                                     limits, intervals):
        row[name] = with_ci(value, interval)
    return row


def plot_agreement(results, by_subject, path):
    error = results[MAIN_METHOD] - results["hr"]
    average = (results[MAIN_METHOD] + results["hr"]) / 2
    (bias, low, high), _ = limits_of_agreement(error, results["subject"])

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    cells = left.hexbin(average, error, gridsize=60, cmap="Blues", norm=LogNorm(),
                        mincnt=1, linewidths=0.1)
    figure.colorbar(cells, ax=left, label="Windows (log scale)")
    for value, name in [(low, "lower limit"), (bias, "bias"), (high, "upper limit")]:
        left.axhline(value, color="black", linewidth=1.2,
                     linestyle="-" if name == "bias" else "--")
        left.annotate(f"{name} {value:+.1f}", (1, value), xycoords=("axes fraction", "data"),
                      xytext=(-4, 3), textcoords="offset points", ha="right", fontsize=9)
    left.set_xlabel("Mean of wrist and ECG (bpm)")
    left.set_ylabel("Wrist - ECG (bpm)")
    left.set_title("Agreement over all windows", loc="left", fontsize=11)

    right.axhline(0, color="#888888", linewidth=1)
    right.scatter(by_subject["mean_hr"], by_subject["bias"], color=BLUE, s=45, zorder=3)
    for i, (subject, row) in enumerate(by_subject.sort_values("mean_hr").iterrows()):
        side, align = (8, "left") if i % 2 == 0 else (-8, "right")
        right.annotate(subject, (row["mean_hr"], row["bias"]), xytext=(side, 0),
                       textcoords="offset points", ha=align, va="center", fontsize=9)
    right.set_xlabel("Mean ECG heart rate of the subject (bpm)")
    right.set_ylabel("Mean of wrist - ECG (bpm)")
    right.set_title("Bias of each subject", loc="left", fontsize=11)

    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Model 2 on subjects left out of the training", x=0.01, ha="left")
    figure.savefig(path, dpi=150)


def main():
    results = pd.read_csv(config.PREDICTION_DIR / "models.csv")
    summary = pd.DataFrame({method: summarize_method(results, method)
                            for method in METHODS}).T

    errors = window_errors(results, MAIN_METHOD)
    by_subject = errors.groupby(results["subject"], sort=False).mean()
    by_subject.insert(0, "mean_hr", results.groupby("subject", sort=False)["hr"].mean())
    by_both = errors.groupby([results["activity"], results["subject"]]).mean()
    by_activity = by_both.groupby("activity").mean()
    by_activity.index = by_activity.index.map(config.ACTIVITIES)

    summary.to_csv(config.TABLE_DIR / "validation_methods.csv", index_label="method")
    by_subject.round(2).to_csv(config.TABLE_DIR / "validation_by_subject.csv")
    by_activity.round(2).to_csv(config.TABLE_DIR / "validation_by_activity.csv")

    print("Mean over subjects, with 95% CI")
    print(summary[["mae", "within_5", "within_10"]].to_string())
    print("\nBland-Altman for repeated measures (bpm), with 95% CI")
    print(summary[["bias", "lower_limit", "upper_limit"]].to_string())
    print(f"\n{MAIN_METHOD} by subject")
    print(by_subject.round(1).to_string())
    print(f"\n{MAIN_METHOD} by activity")
    print(by_activity.round(1).to_string())

    slope, (low, high) = slope_with_ci(by_subject["mean_hr"], by_subject["bias"])
    print("\nChange of the subject bias for 10 bpm more of mean HR: "
          f"{10 * slope:.2f} bpm (95% CI {10 * low:.2f} to {10 * high:.2f})")

    path = config.FIGURE_DIR / "agreement_model_2.png"
    plot_agreement(results, by_subject, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()