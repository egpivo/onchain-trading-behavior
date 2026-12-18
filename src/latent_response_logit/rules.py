"""Observable grouping baseline: the gap-closing rule.

Same structure as the class model (shared response + address intercept + group slopes on
within-address centred states), but each address's group is fixed by an observable rule
instead of learned. Adapted from the frozen V1 baseline script (V1 research code @8ec82dc);
the objective and gradient are unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import engine as M

MIN_LARGE_GAP_SWAPS = 20
MIN_CLOSING_SHARE = 0.80
LARGE_GAP = 1.0


def closes_gap(direction, gap_bp):
    """A swap is gap-closing if it buys ETH (direction=1) when the pool price is below the
    exchange price (gap_bp < 0), or sells ETH when it is above (gap_bp > 0)."""
    direction = np.asarray(direction); gap_bp = np.asarray(gap_bp, float)
    return np.where(direction == 1, gap_bp < 0, gap_bp > 0)


def gap_closing_groups(origin, closes, scaled_gap, n_origins,
                       min_n=MIN_LARGE_GAP_SWAPS, min_share=MIN_CLOSING_SHARE, large_gap=LARGE_GAP):
    """Group 1 = addresses with >= min_n swaps at |scaled gap| >= large_gap, of which >= min_share closed
    the gap; group 0 = other addresses with fitting rows; -1 = addresses with no fitting rows."""
    if isinstance(n_origins, bool) or int(n_origins) != n_origins or n_origins < 1:
        raise ValueError(f"n_origins must be a positive integer, got {n_origins}")
    if isinstance(min_n, bool) or int(min_n) != min_n or min_n < 1:
        raise ValueError(f"min_n must be a positive integer, got {min_n}")
    if not (np.isfinite(min_share) and 0 < min_share <= 1):
        raise ValueError(f"min_share must lie in (0, 1], got {min_share}")
    if not (np.isfinite(large_gap) and large_gap > 0):
        raise ValueError(f"large_gap must be finite and > 0, got {large_gap}")
    origin = np.asarray(origin); closes = np.asarray(closes, float); scaled_gap = np.asarray(scaled_gap, float)
    if not (origin.ndim == closes.ndim == scaled_gap.ndim == 1) or not (len(origin) == len(closes) == len(scaled_gap)):
        raise ValueError("origin, closes and scaled_gap must be 1-D and of equal length")
    if not np.issubdtype(origin.dtype, np.integer) or (len(origin) and (origin.min() < 0 or origin.max() >= n_origins)):
        raise ValueError(f"origin must be integers in 0..{n_origins - 1}")
    if not np.isin(closes, (0.0, 1.0)).all():
        raise ValueError("closes must be 0/1")
    if not np.isfinite(scaled_gap).all():
        raise ValueError("scaled_gap must be finite")
    big = np.abs(scaled_gap) >= large_gap
    g = np.full(n_origins, -1)
    g[np.unique(origin)] = 0
    n = np.bincount(origin[big], minlength=n_origins)
    k = np.bincount(origin[big], closes[big], minlength=n_origins)
    share = np.divide(k, n, out=np.zeros(n_origins), where=n > 0)
    g[(n >= min_n) & (share >= min_share)] = 1
    return g


def check_groups(groups, n_o, fit_origins):
    """Validate a fixed grouping: one integer label per address in -1..K-1, every group 0..K-1
    non-empty, and no fitting row on an address labelled -1. Returns (groups, K)."""
    groups = np.asarray(groups); fit_origins = np.asarray(fit_origins)
    if fit_origins.ndim != 1 or not (np.issubdtype(fit_origins.dtype, np.integer) or fit_origins.size == 0):
        raise ValueError("fit_origins must be a 1-D integer array")
    if fit_origins.size and (fit_origins.min() < 0 or fit_origins.max() >= n_o):
        raise ValueError(f"fit_origins must lie in 0..{n_o - 1}")
    fit_origins = fit_origins.astype(np.int64)
    if groups.ndim != 1 or len(groups) != n_o:
        raise ValueError(f"groups must be 1-D with one entry per address ({n_o}), got shape {groups.shape}")
    if not np.issubdtype(groups.dtype, np.integer):
        raise ValueError("groups must be integer-valued")
    if groups.min() < -1:
        raise ValueError("group labels must be >= -1 (-1 = address without fitting rows)")
    if groups.max() < 0:
        raise ValueError("no address has a group")
    K = int(groups.max()) + 1
    empty = np.flatnonzero(np.bincount(groups[groups >= 0], minlength=K) == 0)
    if len(empty):
        raise ValueError(f"empty groups: {empty.tolist()}; labels must be 0..K-1 with every group used")
    bad = np.unique(fit_origins[groups[fit_origins] < 0])
    if len(bad):
        raise ValueError(f"{len(bad)} addresses with fitting rows have group -1")
    return groups, K


class FixedGroupProblem(M.Problem):
    """Class-model structure with each address's group fixed (one-hot) instead of latent."""

    def __init__(self, D, idx, groups, K, **kw):
        super().__init__(D, idx, "b1", K=K, **kw)
        groups, K_seen = check_groups(groups, D.n_o, self.o)
        if K_seen != K:
            raise ValueError(f"K={K} does not match the {K_seen} groups in the labels")
        self.K = K
        self.sizes[3] = K * self.d * self.C1
        self.sizes[4] = 0
        self.gk = np.maximum(np.asarray(groups), 0)[self.o]

    def fg(self, th):
        gam, alp, bet, g, _ = self.unpack(th); base = self.base(gam, alp, bet)
        eta = base + np.einsum("nd,ndc->nc", self.Xc, g[self.gk])
        ll, P = M._rowll(eta, self.y); G = self.Y1 - P
        pen = 0.5 * (self.lam_a * (alp ** 2).sum() + self.lam_b * (bet ** 2).sum() + self.lam_d * (g ** 2).sum())
        gg = np.stack([-(self.Xc[self.gk == k].T @ G[self.gk == k]) for k in range(self.K)]) + self.lam_d * g
        galp = -np.stack([np.bincount(self.o, G[:, c], self.n_o) for c in range(self.C1)], 1) + self.lam_a * alp
        gbet = (-(self.X.T @ G) + self.lam_b * bet) if self.pb else bet
        return -ll.sum() + pen, np.concatenate([-G.sum(0), galp.ravel(), gbet.ravel(), gg.ravel()])


def fit_fixed_groups(D, idx, groups, lam_a=1.0, lam_b=1e-3, lam_d=1.0, init=None):
    """Fit the fixed-group model; returns a fit dict usable with engine.row_loglik.
    Addresses without a group (-1) are predicted with the group shares as weights."""
    groups, K = check_groups(groups, D.n_o, D.o[np.asarray(idx)])
    shares = np.bincount(groups[groups >= 0], minlength=K) / (groups >= 0).sum()
    pr = FixedGroupProblem(D, idx, groups, K, lam_a=lam_a, lam_b=lam_b, lam_d=lam_d)
    th0 = pr.x0(init, seed=0)[:sum(pr.sizes)]
    res = minimize(pr.fg, th0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=M.MAXITER, maxcor=M.MAXCOR, ftol=M.FTOL, gtol=M.GTOL))
    gam, alp, bet, g, _ = pr.unpack(res.x)
    r = np.tile(shares, (D.n_o, 1)); seen = groups >= 0; r[seen] = np.eye(K)[groups[seen]]
    return dict(kind="b1", K=K, gam=gam, alp=alp, bet=bet, sbar=pr.sbar, g=g, gbar=np.zeros_like(g[0]), r=r,
                converged=bool(res.success), obj=float(res.fun))
