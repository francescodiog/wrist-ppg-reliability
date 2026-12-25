"""Gradient boosting for HR"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from src import config
from src.features import MEMORY_FEATURES

NOT_FEATURES = ["subject", "window", "activity", "hr"]
MEMORY_COLUMNS = [f"{name}_recent" for name in MEMORY_FEATURES] + ["ppg_peak_spread"]


def feature_names(table, memory):
    names = [name for name in table.columns if name not in NOT_FEATURES]
    return names if memory else [name for name in names if name not in MEMORY_COLUMNS]


def subject_weights(subjects):
    counts = subjects.map(subjects.value_counts())
    return (len(subjects) / subjects.nunique() / counts).to_numpy()


def fit_model(table, features, target, leaves):
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=config.MODEL_TREES,
        learning_rate=config.LEARNING_RATE,
        max_leaf_nodes=leaves,
        min_samples_leaf=config.MIN_WINDOWS_PER_LEAF,
        early_stopping=False,
        random_state=config.SEED,
    )
    goal = table["hr"] - table["ppg_peak"] if target == "correction" else table["hr"]
    return model.fit(table[features], goal, sample_weight=subject_weights(table["subject"]))


def predict_hr(model, table, features, target):
    prediction = model.predict(table[features])
    return prediction + table["ppg_peak"].to_numpy() if target == "correction" else prediction


def inner_errors(training, features):
    table = training[training["window"] % config.INNER_WINDOW_STEP == 0]
    folds = list(GroupKFold(config.INNER_GROUPS).split(table, groups=table["subject"]))
    errors = {}
    for target in config.MODEL_TARGETS:
        for leaves in config.MODEL_LEAVES:
            prediction = np.empty(len(table))
            for fit_rows, check_rows in folds:
                model = fit_model(table.iloc[fit_rows], features, target, leaves)
                prediction[check_rows] = predict_hr(
                    model, table.iloc[check_rows], features, target)
            error = (table["hr"] - prediction).abs()
            errors[target, leaves] = error.groupby(table["subject"]).mean().mean()
    return errors


def evaluate_fold(table, test_subject, memory):
    training = table[table["subject"] != test_subject]
    test = table[table["subject"] == test_subject]
    features = feature_names(table, memory)
    errors = inner_errors(training, features)

    estimates = {}
    for target in config.MODEL_TARGETS:
        leaves = min(config.MODEL_LEAVES, key=lambda value: errors[target, value])
        model = fit_model(training, features, target, leaves)
        estimates[target] = predict_hr(model, test, features, target)
    return estimates, min(errors, key=errors.get)