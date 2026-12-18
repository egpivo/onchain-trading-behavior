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
    diff, cluster = np.asarray(diff, float), np.asarray(cluster)
    if diff.ndim != 1 or cluster.shape != diff.shape:
        raise ValueError(f"diff and cluster ids must be 1-D of equal length, got {diff.shape} and {cluster.shape}")
    if len(diff) == 0:
        raise ValueError("no swaps to score")
    if not np.issubdtype(cluster.dtype, np.integer) or cluster.min() < 0:
        raise ValueError("cluster ids must be non-negative integers")
    if not np.isfinite(diff).all():
        raise ValueError("diff contains non-finite values")
    n = int(cluster.max()) + 1
    return np.bincount(cluster, diff, n), np.bincount(cluster, minlength=n).astype(float)


def swap_weighted(diff):
    diff = np.asarray(diff, float)
    if diff.size == 0 or not np.isfinite(diff).all():
        raise ValueError("diff must be non-empty and finite")
    return float(np.mean(diff))


def equal_operator(diff, operator, n_boot=2000, level=0.95, seed=0):
    """Equal-operator gain and its operator-bootstrap interval.

    Returns (gain, (lo, hi), n_operators)."""
    if isinstance(n_boot, bool) or int(n_boot) != n_boot or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot}")
    if not 0 < level < 1:
        raise ValueError(f"level must lie in (0, 1), got {level}")
    s, c = by_cluster(diff, operator)
    keep = c > 0
    means = s[keep] / c[keep]
    est = float(means.mean())
    rng = np.random.default_rng(seed)
    boots = np.array([means[rng.integers(0, len(means), len(means))].mean() for _ in range(n_boot)])
    a = (1 - level) / 2
    return est, (float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))), int(keep.sum())
