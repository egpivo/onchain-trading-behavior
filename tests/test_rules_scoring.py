import numpy as np
import pytest

from latent_response_logit import engine as M, rules, scoring


def test_closes_gap_sign_convention():
    assert rules.closes_gap([1, 1, 0, 0], [-5, 5, 5, -5]).tolist() == [True, False, True, False]


def test_gap_closing_groups_thresholds():
    origin = np.repeat([0, 1, 2], 25)
    closes = np.r_[np.ones(25), np.r_[np.ones(19), np.zeros(6)], np.ones(25)]
    gap = np.r_[np.full(25, 2.0), np.full(25, 2.0), np.r_[np.full(19, 2.0), np.full(6, 0.1)]]
    g = rules.gap_closing_groups(origin, closes, gap, n_origins=4)
    # 0: 25/25 closing -> 1; 1: 19/25 = 0.76 < 0.80 -> 0; 2: only 19 large-gap swaps -> 0; 3: no rows -> -1
    assert g.tolist() == [1, 0, 0, -1]


def test_fixed_group_fit_gradient_and_prediction(world):
    D, z, _ = world
    idx = np.flatnonzero(D.win == 0)
    pr = rules.FixedGroupProblem(D, idx, z, 2, lam_a=1.0, lam_b=1e-3, lam_d=1.0)
    th = np.random.default_rng(0).normal(0, 0.1, sum(pr.sizes))
    _, g = pr.fg(th)
    e = np.zeros_like(th); j = len(th) - 1; e[j] = 1e-6
    num = (pr.fg(th + e)[0] - pr.fg(th - e)[0]) / 2e-6
    assert num == pytest.approx(g[j], rel=1e-4, abs=1e-6)
    F = rules.fit_fixed_groups(D, idx, z)
    assert F["converged"]
    test = np.flatnonzero(D.win == 2)
    b0 = M.fit(D, idx, "b0")
    # the true grouping must improve on the shared response
    assert scoring.swap_weighted(scoring.paired_loglik(D, F, b0, test)) > 0.02


def test_equal_operator_matches_definition():
    diff = np.array([1.0, 1.0, 1.0, -1.0, 0.0])
    op = np.array([0, 0, 0, 1, 2])
    est, (lo, hi), n = scoring.equal_operator(diff, op, n_boot=500)
    assert est == pytest.approx((1.0 - 1.0 + 0.0) / 3)
    assert n == 3 and lo <= est <= hi
    assert scoring.swap_weighted(diff) == pytest.approx(0.4)
