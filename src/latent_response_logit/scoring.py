"""Held-out evaluation: paired log-score gain, swap-weighted and equal-operator.

Swap-weighted gain, cluster SE and the cluster bootstrap are the frozen engine's functions
(engine.gain, engine.cluster_se, engine.boot_lo). The equal-operator gain follows the
paper's definition: the mean over operators of each operator's mean per-swap gain, with a
95% interval that resamples operators.
"""
from __future__ import annotations

import numpy as np

from . import engine as M


def paired_loglik(D, fit_a, fit_b, idx):
    """Per-swap held-out log-score difference (model a minus model b) on rows idx."""
    return M.row_loglik(D, fit_a, idx) - M.row_loglik(D, fit_b, idx)


def by_cluster(diff, cluster):
    """Per-cluster sums of diff and counts (cluster: dense integer ids)."""
    cluster = np.asarray(cluster)
    n = int(cluster.max()) + 1
    return np.bincount(cluster, diff, n), np.bincount(cluster, minlength=n).astype(float)


def swap_weighted(diff):
    return float(np.mean(diff))


def equal_operator(diff, operator, n_boot=2000, level=0.95, seed=0):
    """Equal-operator gain and its operator-bootstrap interval.

    Returns (gain, (lo, hi), n_operators)."""
    s, c = by_cluster(diff, operator)
    keep = c > 0
    means = s[keep] / c[keep]
    est = float(means.mean())
    rng = np.random.default_rng(seed)
    boots = np.array([means[rng.integers(0, len(means), len(means))].mean() for _ in range(n_boot)])
    a = (1 - level) / 2
    return est, (float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))), int(keep.sum())
