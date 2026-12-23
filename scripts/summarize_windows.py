"""Count the windows of each activity over all subjects."""

import numpy as np
import pandas as pd

from src import config
from src.windows import load_windows


def main():
    activity, mixed, hr = [], [], []
    for subject in config.SUBJECTS:
        windows = load_windows(subject)
        activity.append(windows["activity"])
        mixed.append(windows["mixed"])
        hr.append(windows["hr"])

    table = pd.DataFrame({
        "activity": np.concatenate(activity),
        "mixed": np.concatenate(mixed),
        "hr": np.concatenate(hr),
    })
    summary = table.groupby("activity").agg(
        windows=("hr", "size"), mixed=("mixed", "sum"), mean_hr=("hr", "mean"),
    )
    summary.index = summary.index.map(config.ACTIVITIES)
    summary["percent"] = 100 * summary["windows"] / len(table)
    summary = summary.round(1)

    summary.to_csv(config.TABLE_DIR / "windows_by_activity.csv")
    print(summary.to_string())
    print(f"\nTotal: {len(table)} windows, {table['mixed'].sum()} mixed "
          f"({100 * table['mixed'].mean():.1f}%)")


if __name__ == "__main__":
    main()