import numpy as np

from src import config


def subject_mae(table, methods):
    errors = table[methods].sub(table["hr"], axis=0).abs()
    return errors.groupby(table["subject"], sort=False).mean()


def activity_mae(table, methods):
    errors = table[methods].sub(table["hr"], axis=0).abs()
    by_both = errors.groupby([table["activity"], table["subject"]]).mean()
    result = by_both.groupby("activity").mean()
    result.insert(0, "subjects", by_both.groupby("activity").size())
    return result


def bootstrap_ci(subject_values):
    values = np.asarray(subject_values, dtype=float)
    rng = np.random.default_rng(config.SEED)
    drawn = rng.integers(0, len(values), size=(config.BOOTSTRAP_SAMPLES, len(values)))
    return np.percentile(values[drawn].mean(axis=1), [2.5, 97.5])


def choose_setting(mae, test_subject):
    training = np.delete(mae, test_subject, axis=0)
    return int(training.mean(axis=0).argmin())



def mae_at_coverage(error, score, coverage):
    error = np.asarray(error)
    kept = np.argsort(score, kind="stable")[: max(1, round(coverage * len(error)))]
    return error[kept].mean()


def windows_between(window, start_s, end_s):
    start = np.asarray(window) * config.WINDOW_SHIFT_S
    return (start >= start_s) & (start + config.WINDOW_LENGTH_S <= end_s)


def personal_offset(hr, estimate, use):
    return np.median((np.asarray(hr) - np.asarray(estimate))[use])