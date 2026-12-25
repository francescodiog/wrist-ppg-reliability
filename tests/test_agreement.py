import numpy as np
import pandas as pd
import pytest

from src import config
from src.agreement import limits_of_agreement, slope_with_ci


def simulate(bias, between, within, n_subjects=400, n_windows=50):
    rng = np.random.default_rng(config.SEED)
    subject = np.repeat(np.arange(n_subjects), n_windows)
    personal = rng.normal(bias, between, n_subjects)
    difference = personal[subject] + rng.normal(0, within, len(subject))
    return pd.Series(difference), pd.Series(subject)


def test_limits_include_both_parts_of_the_spread():
    (bias, low, high), _ = limits_of_agreement(*simulate(2, between=3, within=4))
    assert bias == pytest.approx(2, abs=0.4)
    assert (high - low) / 2 == pytest.approx(1.96 * 5, rel=0.05)


def test_limits_without_differences_between_subjects():
    (_, low, high), _ = limits_of_agreement(*simulate(0, between=0, within=4))
    assert (high - low) / 2 == pytest.approx(1.96 * 4, rel=0.05)


def test_confidence_intervals_contain_the_values():
    values, intervals = limits_of_agreement(*simulate(1, 3, 4, n_subjects=15))
    assert np.all((intervals[:, 0] < values) & (values < intervals[:, 1]))


def test_slope():
    x = np.linspace(60, 130, 15)
    slope, (low, high) = slope_with_ci(x, 30 - 0.3 * x)
    assert slope == pytest.approx(-0.3)
    assert low == pytest.approx(-0.3) and high == pytest.approx(-0.3)