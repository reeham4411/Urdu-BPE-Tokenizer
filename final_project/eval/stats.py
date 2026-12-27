"""Bootstrap intervals and a paired test, with a fixed seed so results repeat exactly."""
import random


def bootstrap_mean_ci(values, samples=10000, seed=417, level=0.95):
    """(mean, low, high) of a list of numbers, by resampling the items."""
    values = [float(v) for v in values]
    n = len(values)
    if not n:
        return None, None, None
    mean = sum(values) / n
    if n == 1:
        return round(mean, 4), round(mean, 4), round(mean, 4)
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    lo = means[int((1 - level) / 2 * samples)]
    hi = means[min(int((1 + level) / 2 * samples), samples - 1)]
    return round(mean, 4), round(lo, 4), round(hi, 4)


def paired_bootstrap(a, b, samples=10000, seed=417, level=0.95):
    """Mean difference a - b over paired items, its 95% interval, and a two-sided bootstrap p-value.

    The p-value is the share of resampled mean differences on the other side of zero, doubled
    (a percentile bootstrap test of "no difference"), capped at 1.
    """
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    if not n:
        return {"n": 0, "mean_diff": None, "lo": None, "hi": None, "p": None}
    mean = sum(diffs) / n
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    lo = means[int((1 - level) / 2 * samples)]
    hi = means[min(int((1 + level) / 2 * samples), samples - 1)]
    if all(d == 0 for d in diffs):
        p = 1.0
    else:
        below = sum(m <= 0 for m in means) / samples
        above = sum(m >= 0 for m in means) / samples
        p = min(1.0, 2 * min(below, above))
    return {"n": n, "mean_diff": round(mean, 4), "lo": round(lo, 4), "hi": round(hi, 4), "p": round(p, 4)}


def sign_test(wins, losses):
    """Two-sided exact sign test p-value, ties excluded."""
    from math import comb

    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, p), 4)
