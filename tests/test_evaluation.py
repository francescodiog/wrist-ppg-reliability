import numpy as np
import pandas as pd
import pytest

from src.evaluation import (activity_mae, bootstrap_ci, choose_setting,
                            mae_at_coverage, personal_offset, subject_mae,
                            windows_between)

def make_table():
    return pd.DataFrame({
        "subject": ["S1", "S1", "S1", "S2"],
        "activity": [1, 1, 2, 1],
        "hr": [60.0, 70.0, 80.0, 100.0],
        "method": [62.0, 68.0, 82.0, 90.0],
    })


def test_each_subject_has_the_same_weight():
    mae = subject_mae(make_table(), ["method"])["method"]
    assert mae.to_dict() == {"S1": 2, "S2": 10}
    assert mae.mean() == 6


def test_activity_error_is_averaged_over_subjects():
    result = activity_mae(make_table(), ["method"])
    assert result.loc[1, "method"] == 6
    assert result["subjects"].to_dict() == {1: 2, 2: 1}


def test_confidence_interval_contains_the_mean():
    values = [2, 4, 6, 8, 10]
    low, high = bootstrap_ci(values)
    assert 2 <= low < 6 < high <= 10
    np.testing.assert_array_equal(bootstrap_ci(values), [low, high])


def test_test_subject_does_not_affect_the_chosen_setting():
    mae = np.array([[5.0, 9.0], [5.0, 8.0], [5.0, 7.0]])
    before = choose_setting(mae, test_subject=2)
    mae[2] = [1000.0, 0.0]  
    assert choose_setting(mae, test_subject=2) == before == 0


def test_bootstrap_of_equal_values():
    assert bootstrap_ci([3, 3, 3]) == pytest.approx([3, 3])


def test_error_after_rejecting_the_worst_windows():
    error = [1, 2, 3, 10]
    assert mae_at_coverage(error, score=[0, 1, 2, 9], coverage=0.75) == 2
    assert mae_at_coverage(error, score=[9, 2, 1, 0], coverage=0.75) == 5
    assert mae_at_coverage(error, score=[9, 2, 1, 0], coverage=1) == 4


def test_calibration_uses_only_windows_inside_the_period():
    # Windows start every 2 s and last 8 s: only those at 10 and 12 s fit in 10-20 s.
    assert np.flatnonzero(windows_between(np.arange(20), 10, 20)).tolist() == [5, 6]


def test_offset_ignores_windows_outside_the_calibration():
    hr = np.array([60, 60, 60, 200])
    use = np.array([True, True, True, False])
    assert personal_offset(hr, np.array([65, 66, 64, 0]), use) == -5