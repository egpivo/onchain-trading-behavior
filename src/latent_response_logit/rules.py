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
    origin = np.asarray(origin); closes = np.asarray(closes, float); big = np.abs(np.asarray(scaled_gap, float)) >= large_gap
    g = np.full(n_origins, -1)
    g[np.unique(origin)] = 0
    n = np.bincount(origin[big], minlength=n_origins)
    k = np.bincount(origin[big], closes[big], minlength=n_origins)
    share = np.divide(k, n, out=np.zeros(n_origins), where=n > 0)
    g[(n >= min_n) & (share >= min_share)] = 1
    return g


class FixedGroupProblem(M.Problem):
    """Class-model structure with each address's group fixed (one-hot) instead of latent."""

    def __init__(self, D, idx, groups, K, **kw):
        super().__init__(D, idx, "b1", K=K, **kw)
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
    groups = np.asarray(groups); K = int(groups.max()) + 1
    shares = np.bincount(groups[groups >= 0], minlength=K) / (groups >= 0).sum()
    pr = FixedGroupProblem(D, idx, groups, K, lam_a=lam_a, lam_b=lam_b, lam_d=lam_d)
    th0 = pr.x0(init, seed=0)[:sum(pr.sizes)]
    res = minimize(pr.fg, th0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=M.MAXITER, maxcor=M.MAXCOR, ftol=M.FTOL, gtol=M.GTOL))
    gam, alp, bet, g, _ = pr.unpack(res.x)
    r = np.tile(shares, (D.n_o, 1)); seen = groups >= 0; r[seen] = np.eye(K)[groups[seen]]
    return dict(kind="b1", K=K, gam=gam, alp=alp, bet=bet, sbar=pr.sbar, g=g, gbar=np.zeros_like(g[0]), r=r,
                converged=bool(res.success), obj=float(res.fun))
