import numpy as np
import pytest

from latent_response_logit import engine as M

from conftest import make_world


def test_binary_feature_gets_linear_basis():
    rng = np.random.default_rng(0)
    S = np.column_stack([rng.normal(0, 1, 500), rng.integers(0, 2, 500)])
    tf = M.Transform(S, ["x", "WKND"])
    assert tf.basis(S).shape[1] == 4 + 1
    assert tf.basis(S, plus=True).shape[1] == 8 + 1


@pytest.mark.parametrize("kind,K", [("int", 1), ("b0", 1), ("b0p", 1), ("b1", 3)])
def test_analytic_gradient(kind, K):
    D, _, _ = make_world(n_o=12, T=30, C=3, d=2)
    idx = np.flatnonzero(D.win == 0)
    pr = M.Problem(D, idx, kind, K, 0.7, 1e-3, 0.4)
    th = np.random.default_rng(1).normal(0, 0.3, sum(pr.sizes))
    _, g = pr.fg(th)
    num = np.array([(pr.fg(th + e)[0] - pr.fg(th - e)[0]) / 2e-6 for e in np.eye(len(th)) * 1e-6])
    assert np.max(np.abs(num - g)) / (1 + np.max(np.abs(g))) < 1e-5


def test_class_model_beats_shared_response_out_of_sample(world):
    D, z, _ = world
    fit_idx, test_idx = np.flatnonzero(D.win == 0), np.flatnonzero(D.win == 2)
    b0 = M.fit(D, fit_idx, "b0")
    b1 = M.fit(D, fit_idx, "b1", K=2, init=(b0["gam"], b0["alp"], b0["bet"]))
    assert b1["converged"]
    gain = M.gain(*M.per_origin(D, test_idx, M.row_loglik(D, b1, test_idx), M.row_loglik(D, b0, test_idx)))
    assert gain > 0.02
    # recovered classes match the true ones up to label switching
    agree = (b1["r"].argmax(1) == z).mean()
    assert max(agree, 1 - agree) > 0.9


def test_class_probabilities_are_distributions(world):
    D, _, _ = world
    b1 = M.fit(D, np.flatnonzero(D.win == 0), "b1", K=2)
    assert np.allclose(b1["r"].sum(1), 1.0)
    assert np.isclose(b1["pi"].sum(), 1.0)
    # reported slopes are re-centred: sum_k pi_k g_k = 0
    assert np.allclose(np.einsum("k,kdc->dc", b1["pi"], b1["g"]), 0.0, atol=1e-10)


def test_recentering_leaves_predictions_unchanged(world):
    D, _, _ = world
    idx = np.flatnonzero(D.win == 0)
    b1 = M.fit(D, idx, "b1", K=2)
    pr = M.Problem(D, idx, "b1", 2, b1["lam_a"], b1["lam_b"], b1["lam_d"])
    raw = b1["g"] + b1["gbar"][None]
    Xc = pr.Xc
    base = b1["gam"][None] + b1["alp"][pr.o] + D.Xb[idx] @ b1["bet"]
    direct = np.stack([M._rowll(base + Xc @ raw[k], pr.y)[0] for k in range(2)], 1)
    mix = np.log((np.exp(direct) * b1["r"][pr.o]).sum(1))
    assert np.allclose(mix, M.row_loglik(D, b1, idx))


def test_cluster_se_and_bootstrap(world):
    rng = np.random.default_rng(0)
    s, c = rng.normal(1.0, 1.0, 200), np.full(200, 10.0)
    assert M.gain(s, c) == pytest.approx(s.sum() / 2000)
    assert M.cluster_se(s, c) > 0
    lo, boots = M.boot_lo(s, c, 200, 0.05, 0)
    assert lo < M.gain(s, c) and len(boots) == 200
