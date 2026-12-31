"""
core/stats.py

Statistics helpers shared by the labeling and modeling scripts.

The calculations come from epitext (https://pypi.org/project/epitext/), which
was built from this project. These wrappers keep the old function names and
return values, so the scripts that import them do not change.
"""

import numpy as np
import epitext


def kappa_ci(a, b, n_boot: int = 2000, seed: int = 42):
    """Cohen's kappa with a percentile bootstrap 95% CI.

    Returns (kappa, ci_low, ci_high), the same as before the switch to epitext.
    """
    r = epitext.kappa(a, b, n_boot=n_boot, seed=seed)
    return r.value, r.ci_low, r.ci_high


def wilson(p_hat: float, n: int, z: float = 1.96):
    """Wilson score interval for a proportion; better than Wald near 0 or 1.

    epitext.prevalence takes the 0/1 labels, so rebuild them from the rate
    and the count. Only the default 95% interval (z = 1.96) is supported.
    """
    if z != 1.96:
        raise ValueError("epitext gives 95% intervals only (z = 1.96)")
    positives = int(round(p_hat * n))
    labels = np.r_[np.ones(positives), np.zeros(n - positives)]
    r = epitext.prevalence(labels)
    return r.ci_low, r.ci_high
