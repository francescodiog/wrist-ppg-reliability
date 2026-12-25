import numpy as np
import pandas as pd

from src import config
from src.features import add_memory, build_features
from src.windows import load_windows


def main():
    tables = []
    for subject in config.SUBJECTS:
        print(f"Features of {subject}...", flush=True)
        windows = load_windows(subject)
        features = add_memory(build_features(windows["ppg"], windows["acc"]))
        features.insert(0, "subject", subject)
        features.insert(1, "window", np.arange(len(features)))
        features.insert(2, "activity", windows["activity"])
        features.insert(3, "hr", windows["hr"])
        tables.append(features)

    table = pd.concat(tables, ignore_index=True)
    table.to_pickle(config.FEATURE_FILE)

    features = table.drop(columns=["subject", "window", "activity", "hr"])
    print(f"\nWindows: {len(table)}, features: {features.shape[1]}")
    print(f"Infinite values: {int(np.isinf(features.to_numpy()).sum())}")
    print("\nMissing values and median")
    print(pd.DataFrame({"missing": features.isna().sum(),
                        "median": features.median().round(2)}).to_string())


if __name__ == "__main__":
    main()