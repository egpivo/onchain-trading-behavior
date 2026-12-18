import numpy as np
import pytest

from latent_response_logit import engine as M


def make_world(n_o=150, T=120, C=2, K=2, slope=1.5, seed=0, d=3):
    """Synthetic panel: K latent classes with opposite slopes on the first state variable."""
    rng = np.random.default_rng(seed); o = np.repeat(np.arange(n_o), T); n = len(o)
    S = rng.normal(0, 1, (n, d)) + rng.normal(0, 0.5, (n_o, d))[o]
    tr = M.Transform(S, [f"x{j}" for j in range(d)])
    alpha = rng.normal(0, 0.8, (n_o, C - 1)); beta = rng.normal(0, 0.5, (d, C - 1)); z = rng.integers(0, K, n_o)
    G = np.zeros((K, d, C - 1)); G[0, 0, :] = slope; G[1, 0, :] = -slope
    Zs = tr.zlin(S); sb = np.stack([np.bincount(o, Zs[:, j], n_o) / T for j in range(d)], 1)
    eta = alpha[o] + Zs @ beta * 0.5 + np.einsum("nd,ndc->nc", Zs - sb[o], G[z[o]])
    P = np.exp(np.column_stack([np.zeros(n), eta])); P /= P.sum(1, keepdims=True)
    y = (P.cumsum(1) > rng.random(n)[:, None]).argmax(1)
    t = np.arange(T)
    win = np.tile(np.where(t < 0.6 * T, 0, np.where(t < 0.8 * T, 1, 2)), n_o)
    D = M.Design(y, o, tr.basis(S), tr.basis(S, plus=True), Zs, win, np.ones(n, bool), C)
    return D, z, S


@pytest.fixture(scope="session")
def world():
    return make_world()
