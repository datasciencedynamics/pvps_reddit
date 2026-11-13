"""
core/stats.py

Small statistics helpers shared by the labeling and modeling scripts.
"""

import numpy as np
from sklearn.metrics import cohen_kappa_score


def kappa_ci(a, b, n_boot: int = 2000, seed: int = 42):
    """Cohen's kappa with a percentile bootstrap 95% CI.

    Resamples post indices with replacement, recomputes kappa each time,
    and takes the 2.5th and 97.5th percentiles.
    """
    a, b = np.asarray(a), np.asarray(b)
    k = cohen_kappa_score(a, b)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) < 2:
            continue
        boots.append(cohen_kappa_score(a[i], b[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return k, lo, hi


def wilson(p_hat: float, n: int, z: float = 1.96):
    """Wilson score interval for a proportion; better than Wald near 0 or 1."""
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half
