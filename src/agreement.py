import numpy as np

from src import config


def limits_from_summaries(count, mean, variance):

    n_subjects = count.shape[-1]
    total = count.sum(axis=-1)
    grand_mean = (count * mean).sum(axis=-1) / total
    within = ((count - 1) * variance).sum(axis=-1) / (total - n_subjects)
    squares = (count * (mean - grand_mean[..., None]) ** 2).sum(axis=-1)
    between_square = squares / (n_subjects - 1)
    size = (total - (count ** 2).sum(axis=-1) / total) / (n_subjects - 1)
    between = np.maximum((between_square - within) / size, 0)

    bias = mean.mean(axis=-1)  # same weight for each subject
    spread = 1.96 * np.sqrt(between + within)
    return np.stack([bias, bias - spread, bias + spread], axis=-1)


def limits_of_agreement(difference, subject):
    groups = difference.groupby(subject)
    count = groups.size().to_numpy(dtype=float)
    mean, variance = groups.mean().to_numpy(), groups.var().to_numpy()
    values = limits_from_summaries(count, mean, variance)

    rng = np.random.default_rng(config.SEED)
    drawn = rng.integers(0, len(count), size=(config.BOOTSTRAP_SAMPLES, len(count)))
    repeated = limits_from_summaries(count[drawn], mean[drawn], variance[drawn])
    return values, np.percentile(repeated, [2.5, 97.5], axis=0).T


def slope_with_ci(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    def slope(a, b):
        a = a - a.mean(axis=-1, keepdims=True)
        return (a * b).sum(axis=-1) / (a ** 2).sum(axis=-1)

    rng = np.random.default_rng(config.SEED)
    drawn = rng.integers(0, len(x), size=(config.BOOTSTRAP_SAMPLES, len(x)))
    return slope(x, y), np.percentile(slope(x[drawn], y[drawn]), [2.5, 97.5])