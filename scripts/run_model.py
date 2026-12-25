import time

import pandas as pd

from src import config
from src.evaluation import activity_mae, bootstrap_ci, subject_mae
from src.features import recent_median
from src.model import evaluate_fold

METHODS = ["c", "c_memory", "model_1", "model_2"]
VERSIONS = [f"model_{number}_{target}" for number in (1, 2)
            for target in config.MODEL_TARGETS]
COMPARISONS = [  # (label, method, better if lower than)
    ("MAIN: model 2 against (c) with memory", "model_2", "c_memory"),
    ("Effect of the model, without memory", "model_1", "c"),
    ("Effect of the memory on (c)", "c_memory", "c"),
    ("Effect of the memory on the model", "model_2", "model_1"),
]


def load_results(table):
    baselines = pd.read_csv(config.PREDICTION_DIR / "baselines.csv")
    same_rows = (baselines["subject"].equals(table["subject"].astype(baselines["subject"].dtype))
                 and (baselines["window"] == table["window"]).all())
    if not same_rows:
        raise ValueError("Baselines and features have different windows")
    results = baselines[["subject", "window", "activity", "mixed", "motion", "hr"]].copy()
    results["c"] = baselines["motion_aware"]
    results["c_memory"] = results.groupby("subject", sort=False)["c"].transform(recent_median)
    return results


def print_summary(by_subject):
    print("\nMean over subjects")
    for method in METHODS + VERSIONS:
        low, high = bootstrap_ci(by_subject[method])
        print(f"  {method:<19} MAE {by_subject[method].mean():6.2f} bpm  "
              f"(SD {by_subject[method].std():5.2f}, 95% CI {low:.2f} to {high:.2f})")

    print("\nReduction of the error (positive: the first method is better)")
    for label, method, reference in COMPARISONS:
        gain = by_subject[reference] - by_subject[method]
        low, high = bootstrap_ci(gain)
        print(f"  {label:<39} {gain.mean():6.2f} bpm  (95% CI {low:.2f} to {high:.2f}), "
              f"better in {(gain > 0).sum()} of {len(gain)} subjects")


def main():
    table = pd.read_pickle(config.FEATURE_FILE)
    results = load_results(table)
    chosen = []
    start = time.time()

    for subject in config.SUBJECTS:
        rows = table["subject"] == subject
        row = {"subject": subject}
        for number, memory in [(1, False), (2, True)]:
            estimates, (target, leaves) = evaluate_fold(table, subject, memory)
            for name, values in estimates.items():
                results.loc[rows, f"model_{number}_{name}"] = values
            results.loc[rows, f"model_{number}"] = estimates[target]
            row[f"model_{number}_target"] = target
            row[f"model_{number}_leaves"] = leaves
        chosen.append(row)
        print(f"{subject} done, {(time.time() - start) / 60:.1f} min", flush=True)

    by_subject = subject_mae(results, METHODS + VERSIONS)
    by_activity = activity_mae(results, METHODS)
    by_activity.index = by_activity.index.map(config.ACTIVITIES)
    settings = pd.DataFrame(chosen).set_index("subject")

    results.to_csv(config.PREDICTION_DIR / "models.csv", index=False)
    by_subject.join(settings).round(2).to_csv(config.TABLE_DIR / "models_by_subject.csv")
    by_activity.round(2).to_csv(config.TABLE_DIR / "models_by_activity.csv")

    print("\nMAE by subject (bpm)")
    print(by_subject[METHODS].round(2).to_string())
    print("\nChoices of the inner loop")
    print(settings.to_string())
    print("\nMAE by activity (bpm)")
    print(by_activity.round(2).to_string())
    print_summary(by_subject)


if __name__ == "__main__":
    main()