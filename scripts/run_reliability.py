import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.evaluation import bootstrap_ci, mae_at_coverage
from src.model import predict_error

COVERAGES = np.arange(10, 101, 5) / 100
STYLES = {  # label, colour, line
    "random": ("Random rejection", "#888888", ":"),
    "motion": ("Movement only", "#333333", "--"),
    "model": ("Reliability model", "#2a78d6", "-"),
    "perfect": ("Perfect ranking (needs ECG)", "#bbbbbb", "-"),
}


def show(label, values):
    low, high = bootstrap_ci(values)
    print(f"  {label:<36}{np.mean(values):7.2f}  (95% CI {low:.2f} to {high:.2f})")


def main():
    table = pd.read_pickle(config.FEATURE_FILE)
    results = pd.read_csv(config.PREDICTION_DIR / "models.csv")
    settings = pd.read_csv(config.TABLE_DIR / "models_by_subject.csv", index_col="subject")
    results["error"] = (results["model_2"] - results["hr"]).abs()

    curves, rows = [], []
    for subject in config.SUBJECTS:
        use = results["subject"] == subject
        chosen = settings.loc[subject]
        predicted, threshold = predict_error(
            table, subject, results.loc[use, "model_2"].to_numpy(),
            chosen["model_2_target"], int(chosen["model_2_leaves"]))
        results.loc[use, "predicted_error"] = predicted

        error = results.loc[use, "error"].to_numpy()
        scores = {"motion": results.loc[use, "motion"], "model": predicted, "perfect": error}
        curve = pd.DataFrame({name: [mae_at_coverage(error, score, c) for c in COVERAGES]
                              for name, score in scores.items()}, index=COVERAGES)
        curve["random"] = error.mean()  # rejecting at random does not change the mean
        curves.append(curve)

        order = np.argsort(np.argsort(predicted, kind="stable"))
        results.loc[use, "kept"] = order < round(config.MAIN_COVERAGE * len(error))
        accepted = predicted <= threshold
        rows.append({"subject": subject,
                     **curve.loc[config.MAIN_COVERAGE, list(STYLES)],
                     "threshold_coverage": 100 * accepted.mean(),
                     "threshold_mae": error[accepted].mean() if accepted.any() else np.nan})
        print(f"{subject} done", flush=True)

    by_subject = pd.DataFrame(rows).set_index("subject")
    mean_curve = sum(curves) / len(curves)
    kept = results.assign(kept=100 * results["kept"].astype(float))
    kept = kept.groupby(["activity", "subject"])["kept"].mean().groupby("activity").mean()
    kept.index = kept.index.map(config.ACTIVITIES)

    by_subject.round(2).to_csv(config.TABLE_DIR / "reliability_by_subject.csv")
    mean_curve.round(3).to_csv(config.TABLE_DIR / "reliability_curve.csv",
                               index_label="coverage")
    results.to_csv(config.PREDICTION_DIR / "reliability.csv", index=False)

    print("\nMAE of each subject when 80% of the windows are kept (bpm)")
    print(by_subject.round(2).to_string())
    print("\nWindows kept in each activity (%)")
    print(kept.round(1).to_string())
    print("\nMean over subjects, 80% of the windows kept (bpm)")
    for name, (label, _, _) in STYLES.items():
        show(label, by_subject[name])
    print("\nReduction of the error with the reliability model (bpm)")
    show("against random rejection", by_subject["random"] - by_subject["model"])
    show("against movement only", by_subject["motion"] - by_subject["model"])
    better = (by_subject["model"] < by_subject["motion"]).sum()
    print(f"  Better than movement only in {better} of {len(by_subject)} subjects")

    figure, axis = plt.subplots(figsize=(8, 5.5), layout="constrained")
    for name, (label, colour, line) in STYLES.items():
        axis.plot(100 * COVERAGES, mean_curve[name], label=label, color=colour,
                  linestyle=line, linewidth=2)
    axis.set(xlabel="Windows kept (%)", ylabel="MAE of the windows kept (bpm)",
             xlim=(10, 100), ylim=(0, None))
    axis.set_title("Error of model 2 after rejecting unreliable windows", loc="left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(config.FIGURE_DIR / "reliability_curve.png", dpi=150)


if __name__ == "__main__":
    main()