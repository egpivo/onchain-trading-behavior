import numpy as np

from latent_response_logit import selection as S


def row(**kw):
    K = kw.get("K", 2)  # per-class diagnostics have exactly K entries
    base = dict(K=K, lam_d=0.3, delta_val=0.05, se_val=0.01, n_converged=6, min_mass=0.2, map_origins=[100] * K,
                eff_rows=[50_000] * K, cos=0.95, ari=0.9, discrim=0.9)
    base.update(kw)
    return base


def test_bonferroni_level():
    assert S.ALPHA_ONE_SIDED == 0.05 / 3


def test_admissible_and_failures():
    assert S.admissible(row()) == (True, [])
    ok, fails = S.admissible(row(min_mass=0.01, cos=0.5))
    assert not ok and fails == ["mass", "stab_cos"]


def test_select_spec_prefers_smallest_k_in_band_then_larger_lambda():
    rows = [row(K=2, lam_d=0.3, delta_val=0.050), row(K=2, lam_d=3.0, delta_val=0.045),
            row(K=3, lam_d=0.3, delta_val=0.055), row(K=4, delta_val=0.10, min_mass=0.0)]
    pick = S.select_spec(rows)
    assert (pick["K"], pick["lam_d"]) == (2, 3.0)
    assert S.select_spec([row(delta_val=-1)]) is None


def test_match_classes_and_ari():
    ga = np.array([[1.0, 0.0], [0.0, 1.0]])
    perm, cs = S.match_classes(ga, ga[::-1])
    assert perm == (1, 0) and np.allclose(cs, 1.0)
    assert S.ari([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0
    assert S.ari([0, 1, 0, 1], [0, 0, 1, 1]) < 0.0 + 1e-9
