import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import add_memory
from src.model import evaluate_fold, feature_names, predict_error, subject_weights

def make_table(n_subjects=6, n_windows=400):
    rng = np.random.default_rng(config.SEED)
    tables = []
    for number in range(n_subjects):
        hr = rng.uniform(60, 150, n_windows)
        features = pd.DataFrame({
            "ppg_peak": hr - 10,
            "difference_peak": rng.uniform(40, 200, n_windows),
            "acf_hr": rng.uniform(40, 200, n_windows),
            "entropy": rng.uniform(0, 1, n_windows),
            "log_motion": rng.uniform(-3, 0, n_windows),
        })
        features = add_memory(features)
        features.insert(0, "subject", f"S{number + 1}")
        features.insert(1, "window", np.arange(n_windows))
        features.insert(2, "activity", 1)
        features.insert(3, "hr", hr)
        tables.append(features)
    return pd.concat(tables, ignore_index=True)


def test_labels_are_never_features():
    names = feature_names(make_table(), memory=True)
    assert not {"subject", "window", "activity", "hr"} & set(names)


def test_model_without_memory_has_no_memory_features():
    table = make_table()
    assert len(feature_names(table, memory=True)) == 11
    assert feature_names(table, memory=False) == [
        "ppg_peak", "difference_peak", "acf_hr", "entropy", "log_motion"]


def test_each_subject_has_the_same_total_weight():
    subjects = pd.Series(["S1"] * 30 + ["S2"] * 10)
    weights = subject_weights(subjects)
    assert weights[:30].sum() == pytest.approx(weights[30:].sum())


def test_model_learns_a_simple_correction():
    table = make_table()
    estimates, chosen = evaluate_fold(table, "S1", memory=False)
    truth = table.loc[table["subject"] == "S1", "hr"]
    assert np.abs(estimates["correction"] - truth).mean() < 1
    assert chosen[0] == "correction"


def test_hr_of_the_test_subject_changes_nothing():
    table = make_table()
    before, chosen_before = evaluate_fold(table, "S1", memory=True)
    table.loc[table["subject"] == "S1", "hr"] = 999
    after, chosen_after = evaluate_fold(table, "S1", memory=True)
    assert chosen_before == chosen_after
    for target in config.MODEL_TARGETS:
        np.testing.assert_array_equal(before[target], after[target])



def test_error_prediction_never_uses_the_ecg_of_the_test_subject():
    table = make_table()
    estimate = table.loc[table["subject"] == "S1", "ppg_peak"].to_numpy()
    before = predict_error(table, "S1", estimate, "absolute", 7)
    table.loc[table["subject"] == "S1", "hr"] = 999
    after = predict_error(table, "S1", estimate, "absolute", 7)
    np.testing.assert_array_equal(before[0], after[0])
    assert before[1] == after[1]