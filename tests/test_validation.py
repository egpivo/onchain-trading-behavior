"""Regression tests for input validation and edge cases (no change to valid-input behavior)."""
import numpy as np
import pytest

from latent_response_logit import engine as M, rules, scoring, selection as S, validation as V


# ---------------------------------------------------------------- A. Transform / Design
def test_transform_matches_engine_on_valid_input(world):
    _, _, St = world
    a, b = V.transform(St, ["x0", "x1", "x2"]), M.Transform(St, ["x0", "x1", "x2"])
    assert np.array_equal(a.basis(St), b.basis(St)) and np.array_equal(a.zlin(St), b.zlin(St))


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_transform_rejects_inf(bad):
    x = np.random.default_rng(0).normal(size=(50, 2)); x[3, 1] = bad
    with pytest.raises(ValueError, match="infinite"):
        V.transform(x, ["a", "b"])


def test_transform_rejects_any_nan_in_training():
    x = np.random.default_rng(0).normal(size=(50, 2))
    x[5, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        V.transform(x, ["a", "b"])
    x[:, 1] = np.nan
    with pytest.raises(ValueError, match="all-NaN"):
        V.transform(x, ["a", "b"])


def test_engine_transform_would_propagate_a_single_nan():
    # documents why training NaN is rejected: one NaN contaminates the basis centring
    x = np.random.default_rng(0).normal(size=(50, 2)); x[5, 0] = np.nan
    tr = M.Transform(x, ["a", "b"])
    assert np.isnan(tr.basis(np.zeros((1, 2)))).any()


def test_transform_rejects_dimension_mismatch():
    x = np.zeros((10, 3))
    with pytest.raises(ValueError, match="columns"):
        V.transform(x, ["a", "b"])
    with pytest.raises(ValueError, match="2-D"):
        V.transform(np.zeros(10), ["a"])
    with pytest.raises(ValueError, match="unique"):
        V.transform(np.zeros((10, 2)), ["a", "a"])


def test_state_matrix_rejects_missing_values(world):
    _, _, St = world
    tr = V.transform(St, ["x0", "x1", "x2"])
    x = St[:5].copy(); x[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        V.state_matrix(tr, x)
    with pytest.raises(ValueError, match="columns"):
        V.state_matrix(tr, St[:5, :2])


def _design_args(n=6):
    X = np.zeros((n, 2))
    return dict(y=np.zeros(n, int), o=np.arange(n) % 3, Xb=X, Xp=X, Z=X, win=np.zeros(n, int), cap=np.ones(n, bool), C=2)


def test_design_valid_and_invalid():
    assert V.design(**_design_args()).n_o == 3
    assert V.design(**{**_design_args(), "C": 2}).C == 2
    assert V.design(**{**_design_args(), "C": np.int64(2)}).C == 2
    for change, msg in [(dict(y=np.array([0, 1, 2, 0, 0, 0])), "y must lie"),
                        (dict(o=np.array([0, -1, 0, 0, 0, 0])), "non-negative"),
                        (dict(o=np.zeros(5, int)), "shape"),
                        (dict(o=np.zeros(6)), "integer"),
                        (dict(Z=np.zeros((5, 2))), "rows"),
                        (dict(Xb=np.full((6, 2), np.nan)), "NaN"),
                        (dict(C=1), "C must"), (dict(C=2.5), "C must"), (dict(C=True), "C must"),
                        (dict(C=np.nan), "C must"), (dict(C="2"), "C must")]:
        with pytest.raises(ValueError, match=msg):
            V.design(**{**_design_args(), **change})


# ---------------------------------------------------------------- B. fixed groups
def test_gap_closing_groups_rejects_bad_inputs():
    with pytest.raises(ValueError, match="equal length"):
        rules.gap_closing_groups([0, 1], [1], [2.0, 2.0], n_origins=2)
    with pytest.raises(ValueError, match="origin"):
        rules.gap_closing_groups([0, 5], [1, 0], [2.0, 2.0], n_origins=2)
    with pytest.raises(ValueError, match="0/1"):
        rules.gap_closing_groups([0, 1], [1, 2], [2.0, 2.0], n_origins=2)
    with pytest.raises(ValueError, match="finite"):
        rules.gap_closing_groups([0, 1], [1, 0], [np.nan, 2.0], n_origins=2)


def test_check_groups_rejections():
    fit = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="empty groups"):
        rules.check_groups(np.array([0, 0, 2, -1]), 4, fit)
    with pytest.raises(ValueError, match="group -1"):
        rules.check_groups(np.array([0, 1, -1, -1]), 4, fit)
    with pytest.raises(ValueError, match=">= -1"):
        rules.check_groups(np.array([0, 1, -2, 0]), 4, fit)
    with pytest.raises(ValueError, match="no address"):
        rules.check_groups(np.array([-1, -1, -1, -1]), 4, np.array([], int))
    with pytest.raises(ValueError, match="one entry per address"):
        rules.check_groups(np.array([0, 1]), 4, fit)
    with pytest.raises(ValueError, match="integer"):
        rules.check_groups(np.array([0.0, 1.0, 0.0, 1.0]), 4, fit)


@pytest.mark.parametrize("fit,msg", [(np.array([0, 4]), "0..3"), (np.array([-1, 0]), "0..3"),
                                     (np.array([0.0, 1.0]), "integer"), (np.array([[0, 1]]), "1-D")])
def test_check_groups_validates_fit_origins(fit, msg):
    with pytest.raises(ValueError, match=msg):
        rules.check_groups(np.array([0, 1, 0, 1]), 4, fit)


@pytest.mark.parametrize("kw,msg", [(dict(n_origins=0), "n_origins"), (dict(n_origins=2.5), "n_origins"),
                                    (dict(min_n=0), "min_n"), (dict(min_n=True), "min_n"),
                                    (dict(min_share=0.0), "min_share"), (dict(min_share=1.2), "min_share"),
                                    (dict(min_share=np.nan), "min_share"), (dict(large_gap=0.0), "large_gap"),
                                    (dict(large_gap=np.inf), "large_gap")])
def test_gap_closing_groups_validates_parameters(kw, msg):
    args = dict(origin=[0, 1], closes=[1, 0], scaled_gap=[2.0, 2.0], n_origins=2)
    with pytest.raises(ValueError, match=msg):
        rules.gap_closing_groups(**{**args, **kw})


def test_fixed_group_rejects_fitting_rows_in_group_minus_one(world):
    D, z, _ = world
    idx = np.flatnonzero(D.win == 0)
    g = z.copy(); g[0] = -1
    with pytest.raises(ValueError, match="group -1"):
        rules.fit_fixed_groups(D, idx, g)
    with pytest.raises(ValueError, match="does not match"):
        rules.FixedGroupProblem(D, idx, z, 3)


def test_unseen_address_predicted_with_group_shares(world):
    D, z, _ = world
    unseen = 0
    idx = np.flatnonzero((D.win == 0) & (D.o != unseen))
    g = z.copy(); g[unseen] = -1
    F = rules.fit_fixed_groups(D, idx, g)
    shares = np.bincount(g[g >= 0], minlength=2) / (g >= 0).sum()
    assert np.allclose(F["r"][unseen], shares)
    test = np.flatnonzero((D.win == 2) & (D.o == unseen))
    assert np.isfinite(M.row_loglik(D, F, test)).all()


# ---------------------------------------------------------------- C. selection
def test_ari_edge_cases():
    with pytest.raises(ValueError, match="empty"):
        S.ari([], [])
    with pytest.raises(ValueError, match="equal length"):
        S.ari([0, 1], [0])
    assert S.ari([3], [7]) == 1.0


def test_match_classes_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="equal shape"):
        S.match_classes(np.zeros((2, 3)), np.zeros((3, 3)))


def _fit(K=2, n_o=4, obj=1.0, d=2):
    r = np.eye(K)[np.arange(n_o) % K]
    return dict(converged=True, obj=obj, K=K, g=np.arange(K * d, dtype=float) + 1, r=r, cnt=np.ones(n_o))


def test_stability_rejects_invalid_comparisons():
    with pytest.raises(ValueError, match="different K"):
        S.stability([_fit(K=2, obj=1.0), _fit(K=3, obj=2.0)])
    with pytest.raises(ValueError, match="size"):
        S.stability([_fit(obj=1.0), dict(_fit(obj=2.0), g=np.ones(5))])
    with pytest.raises(ValueError, match="membership"):
        S.stability([_fit(obj=1.0), _fit(n_o=6, obj=2.0)])
    with pytest.raises(ValueError, match="no address"):
        S.stability([dict(_fit(obj=1.0), cnt=np.zeros(4)), _fit(obj=2.0)])
    cos, a, _ = S.stability([_fit(obj=1.0), _fit(obj=2.0)])
    assert cos == pytest.approx(1.0) and a == 1.0


def _row(**kw):
    base = dict(K=2, lam_d=0.3, delta_val=0.05, se_val=0.01, n_converged=6, min_mass=0.2, map_origins=[100, 100],
                eff_rows=[50_000, 50_000], cos=0.95, ari=0.9, discrim=0.9)
    return {**base, **kw}


@pytest.mark.parametrize("change,msg", [(dict(cos=np.nan), "non-finite"), (dict(delta_val=np.inf), "non-finite"),
                                        (dict(map_origins=[]), "exactly K"), (dict(eff_rows=[1, 2, 3]), "exactly K"),
                                        (dict(map_origins=[100, np.nan]), "exactly K"), (dict(K=1), "K must"),
                                        (dict(n_converged=9), "n_converged")])
def test_admissible_rejects_invalid_metrics(change, msg):
    with pytest.raises(ValueError, match=msg):
        S.admissible(_row(**change))


def test_admissible_rejects_missing_metric():
    r = _row(); del r["discrim"]
    with pytest.raises(ValueError, match="missing"):
        S.admissible(r)


def test_select_spec_rejects_invalid_se():
    with pytest.raises(ValueError, match="se_val"):
        S.select_spec([_row(se_val=np.nan)])


# ---------------------------------------------------------------- D. scoring
def test_equal_operator_rejects_invalid_inputs():
    d = np.array([0.1, 0.2])
    with pytest.raises(ValueError, match="no swaps"):
        scoring.equal_operator(np.array([]), np.array([], int))
    with pytest.raises(ValueError, match="non-negative integers"):
        scoring.equal_operator(d, np.array([0, -1]))
    with pytest.raises(ValueError, match="non-negative integers"):
        scoring.equal_operator(d, np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="equal length"):
        scoring.equal_operator(d, np.array([0]))
    with pytest.raises(ValueError, match="non-finite"):
        scoring.equal_operator(np.array([np.nan, 0.1]), np.array([0, 1]))
    for nb in (0, 2.5, True):
        with pytest.raises(ValueError, match="n_boot"):
            scoring.equal_operator(d, np.array([0, 1]), n_boot=nb)
    for lv in (0, 1, 1.5):
        with pytest.raises(ValueError, match="level"):
            scoring.equal_operator(d, np.array([0, 1]), level=lv)
    with pytest.raises(ValueError, match="non-empty"):
        scoring.swap_weighted([])
