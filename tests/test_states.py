"""Frozen V1 state definitions: boundaries, momentum, scaling, missing prices, cells, support, C2.

tests/fixtures/states_golden.json holds outputs of the historical V1 functions
(scripts/parity_historical.py); the port must reproduce them: integer labels, codes and counts
exactly, floats to 1e-12 relative, because np.log / np.exp may differ in the last bit across CPUs.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from latent_response_logit import states as S

GOLD = json.loads((Path(__file__).parent / "fixtures/states_golden.json").read_text())


def _arr(xs):
    return np.array([np.nan if x is None else x for x in xs], float)


# ---------------------------------------------------------------- frozen values
def test_frozen_values_are_the_v1_values():
    assert (S.GAP_NEUTRAL, S.GAP_HI, S.MOM_THR) == (5.0, 20.0, 5.0)
    assert S.VOL_EDGES == (9.97278912181958, 16.67886318202182)
    assert (S.MIN_ORIGIN, S.MIN_CELL, S.K_SHARED, S.MIN_SHARED_CELLS) == (30, 5, 10, 3)
    assert (S.V1["n_perm"], S.V1["top_drop"], S.V1["c2_materiality"], S.V1["c2_seed_base"]) == (199, 5, 0.02, 20261029)


def test_frozen_values_are_read_only():
    with pytest.raises(TypeError):
        S.V1["gap_hi_bp"] = 30.0


# ---------------------------------------------------------------- level boundaries
@pytest.mark.parametrize("g,level", [(-20.0000001, 0), (-20.0, 1), (-19.9999999, 1), (-5.0000001, 1), (-5.0, 2), (-4.9999999, 2), (0.0, 2),
                                     (5.0, 2), (5.0000001, 3), (20.0, 3), (20.0000001, 4), (np.nan, -1), (np.inf, -1), (-np.inf, -1)])
def test_gap_level_boundaries(g, level):
    assert S.gap_level([g])[0] == level


@pytest.mark.parametrize("r,level", [(-5.0000001, 0), (-5.0, 1), (0.0, 1), (5.0, 1), (5.0000001, 2), (np.nan, -1)])
def test_mom_level_boundaries(r, level):
    assert S.mom_level([r])[0] == level


@pytest.mark.parametrize("v,level", [(0.0, 0), (9.97278912181958, 0), (9.9727891218196, 1), (16.67886318202182, 1), (16.679, 2), (np.nan, -1)])
def test_vol_level_right_inclusive(v, level):
    assert S.vol_level([v])[0] == level


def test_levels_match_historical_outputs():
    x = _arr(GOLD["edge_inputs"])
    assert S.gap_level(x).tolist() == GOLD["gap_level"]
    assert S.mom_level(x).tolist() == GOLD["mom_level"]
    assert S.vol_level(np.abs(x)).tolist() == GOLD["vol_level"]


# ---------------------------------------------------------------- reference prices and returns
def test_cex_returns_match_historical_outputs():
    R = GOLD["reference"]; ref = S.Reference(R["es"], R["ec"], R["qs"], R["qc"]); tau = np.array(GOLD["tau"])
    for quote in ("USDC", "USDT"):
        got = S.cex_returns(ref, tau, quote)
        for k, v in GOLD[f"cex_{quote}"].items():
            _eq(got[k], v, f"{quote}.{k}")


def test_asof_is_strictly_before_and_respects_staleness():
    sec, val = np.array([100, 103]), np.array([1.0, 2.0])
    v, age = S.asof(sec, val, [100, 101, 102, 103, 104, 106], 2)
    np.testing.assert_array_equal(v, [np.nan, 1.0, 1.0, np.nan, 2.0, np.nan])   # t=103: last close before 103 is 100, 3 s old
    assert age[0] == 10 ** 9


def _flat_reference(t0=1_000, n=400, px=2000.0, jump=None):
    es = np.arange(t0, t0 + n); ec = np.full(n, px)
    if jump:
        ec[es >= jump[0]] *= jump[1]
    return S.Reference(es, ec, es.copy(), np.ones(n))


def test_r60_is_raw_bp_log_return_of_ethusdt():
    ref = _flat_reference(n=500, jump=(1_350, np.exp(6e-4)))   # +6 bp step at t=1350
    out = S.cex_returns(ref, [1_340, 1_355, 1_400, 1_411], "USDT")
    np.testing.assert_allclose(out["r60"], [0, 6, 6, 0], atol=1e-9)
    np.testing.assert_allclose(out["r12"] + out["rm"], out["r60"], atol=1e-9)
    assert S.mom_level(out["r60"]).tolist() == [1, 2, 2, 1]


def test_rv300_needs_301_seconds_of_history():
    ref = _flat_reference()
    rv = ref.state([1_000, 1_300, 1_301, 1_302])[2]
    assert np.isnan(rv[0]) and np.isnan(rv[1]) and rv[2] == 0 and rv[3] == 0


def test_stale_close_makes_returns_missing():
    es = np.r_[np.arange(1_000, 1_350), np.arange(1_356, 1_400)]; ref = S.Reference(es, np.full(len(es), 2000.0), es, np.ones(len(es)))
    out = S.cex_returns(ref, [1_365], "USDT")              # tau-12 = 1353 falls in the 1350-1355 gap: older than 2 s
    assert np.isnan(out["r12"][0]) and np.isnan(out["rm"][0]) and np.isfinite(out["r60"][0])


def test_usdc_pool_reference_divides_by_usdcusdt():
    es = np.arange(1_000, 1_400); ref = S.Reference(es, np.full(400, 2000.0), es, np.full(400, 1.0002))
    assert S.cex_returns(ref, [1_350], "USDC")["ref"][0] == pytest.approx(2000 / 1.0002)
    assert S.cex_returns(ref, [1_350], "USDT")["ref"][0] == 2000.0
    with pytest.raises(ValueError):
        S.cex_returns(ref, [1_350], "DAI")


# ---------------------------------------------------------------- RS / RM scaling
def test_rs_rm_are_separately_scaled_and_floored():
    cex = {"ref": np.array([2000.0, 2000.0]), "r12": np.array([3.0, 3.0]), "rm": np.array([4.0, 4.0]),
           "r60": np.array([7.0, 7.0]), "rv300": np.array([25.0, 1.0])}
    st = S.scaled_state([2000.0 * np.exp(1e-3)] * 2, cex)
    s12, s48 = 25 * np.sqrt(12 / 300), 25 * np.sqrt(48 / 300)
    assert st["RS"][0] == pytest.approx(3 / s12) and st["RM"][0] == pytest.approx(4 / s48)
    assert st["s12"][1] == 0.5 and st["s48"][1] == 0.5                 # floor at 0.5 bp
    assert st["gap_bp"][0] == pytest.approx(10.0) and st["GAP"][0] == pytest.approx(10.0 / s12)
    np.testing.assert_allclose(S.r60_from_rs_rm(st["RS"], st["RM"], cex["rv300"]), [7.0, 7.0])


def test_momentum_label_uses_raw_r60_not_rs_or_rm():
    # r60 = 4 bp (FLAT) while r12 = 7 bp and RS = 14; a rule on r12, RS or RM would say UP
    cex = {"ref": np.array([2000.0]), "r12": np.array([7.0]), "rm": np.array([-3.0]), "r60": np.array([4.0]), "rv300": np.array([0.1])}
    st = S.scaled_state([2000.0], cex)
    assert S.mom_level(st["r60"])[0] == 1
    assert S.mom_level(st["RS"] * 10)[0] == 2                         # a mis-specified rule on scaled values would say UP


# ---------------------------------------------------------------- coarse state, cells
def test_coarse_state_uses_latest_public_block():
    ref = _flat_reference(t0=1_000, n=400)
    block_ts = np.array([1_300, 1_312, 1_324]); end_px = np.array([2000.0, 2000.0 * np.exp(1e-3), 2000.0 * np.exp(-3e-3)])
    g, _, _ = S.coarse_state(ref, block_ts, end_px, [1_312, 1_324, 1_336, 1_311], "USDT")
    np.testing.assert_allclose(g[:3], [0.0, 10.0, -30.0], atol=1e-9)   # public 12 s after the block time
    assert np.isnan(g[3])                                              # no public block yet: label missing
    assert S.gap_level(g).tolist() == [2, 3, 0, -1]


def test_cell_code_and_completeness():
    code, ok = S.cell_code([4, 2, -1], [2, 1, 0], [0, 2, 1])
    assert code.tolist() == [420, 212, -99] and ok.tolist() == [True, True, False]


# ---------------------------------------------------------------- support, CMI, C2
def test_factorize_first_appearance():
    assert S.factorize(np.array(["b", "a", "b", "c", "a"], object)).tolist() == [0, 1, 0, 2, 1]


def test_support_rules():
    o = np.repeat(np.arange(12), 30); s = np.tile(np.repeat([0, 1, 2], 10), 12)       # 12 origins x 3 cells x 10 rows
    sup = S.support(o, s)
    assert sup["eligible"].all() and sup["supported"].all() and sup["shared_cells"] == 3 and len(sup["comparable"]) == 12
    o2 = np.repeat(np.arange(12), 29); s2 = np.zeros(len(o2), int)                     # 29 rows each: not eligible
    assert not S.support(o2, s2)["eligible"].any()
    e = S.estimable(sup, int(sup["eligible"].sum()))
    assert e["supported_share_of_eligible"] == 1.0 and e["comparable_origins"] == 12 and not e["estimable"]   # < 50 comparable


def test_cmi_zero_when_action_independent_of_origin_and_positive_otherwise():
    s = np.zeros(400, int); o = np.repeat([0, 1], 200)
    assert S.cmi(s, o, np.tile([0, 1], 200)) == pytest.approx(0.0, abs=1e-12)
    assert S.cmi(s, o, np.repeat([0, 1], 200)) == pytest.approx(np.log(2))


def test_c2_status_rule():
    base = dict(support_ok=True, completed=True, obs=1.0, null_q99=0.5, excess_over_H=0.02, obs_drop5=1.0, null_q99_drop5=0.5, excess_over_H_drop5=0.05)
    assert S.c2_status(base) == ("PASS", [])
    assert S.c2_status({**base, "excess_over_H": 0.019}) == ("FAIL", ["primary"])
    assert S.c2_status({**base, "obs_drop5": 0.5}) == ("FAIL", ["drop_top5"])
    assert S.c2_status({**base, "excess_over_H_drop5": 0.019}) == ("FAIL", ["drop_top5"])
    assert S.c2_status({**base, "support_ok": False}) == ("INCONCLUSIVE", ["support"])


def test_c2_uses_test_window_non_solver_complete_cells_only():
    rng = np.random.default_rng(0); n = 6_000
    win = rng.choice([0, 2], n); solver = rng.random(n) < 0.1; g = rng.choice([-1, 2, 3], n); m = rng.choice([0, 1, 2], n); v = rng.choice([0, 1, 2], n)
    origin = rng.integers(0, 60, n).astype(str).astype(object); a = rng.integers(0, 2, n); ts = 1_767_225_600 + rng.integers(0, 86400 * 90, n)
    out = S.c2("DIR", a, np.ones(n, bool), win, solver, g, m, v, origin, ts, n_perm=3)
    assert out["primary"]["tokens"] == int(((win == 2) & ~solver & (g >= 0)).sum())
    assert out["status"]["status"] in ("PASS", "FAIL", "INCONCLUSIVE")


def test_seed_for_is_deterministic():
    assert S.seed_for("DIR", "c2", 0) == S.seed_for("DIR", "c2", 0) != S.seed_for("DIR", "c2", 5)


# ---------------------------------------------------------------- historical outputs (fixture)
def _eq(got, want, msg):
    """Integers and booleans exactly; floats to 1e-12 relative (np.log / np.exp may differ in the last bit across CPUs)."""
    g = np.asarray(got)
    w = _arr(want) if isinstance(want, list) and any(isinstance(x, float) or x is None for x in want) else (np.nan if want is None else want)
    if g.dtype.kind == "f" or np.asarray(w).dtype.kind == "f":
        np.testing.assert_allclose(np.asarray(g, float), np.asarray(w, float), rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=msg)
    else:
        np.testing.assert_array_equal(g, w, err_msg=msg)


def _gold_reference():
    R = GOLD["reference"]
    return S.Reference(R["es"], R["ec"], R["qs"], R["qc"]), np.array(GOLD["tau"])


@pytest.mark.parametrize("quote", ["USDC", "USDT"])
def test_scaled_state_matches_historical_outputs(quote):
    ref, tau = _gold_reference(); g = GOLD[f"scaled_{quote}"]
    got = S.scaled_state(_arr(g["px"]), S.cex_returns(ref, tau, quote))
    for k in ("gap_bp", "GAP", "RS", "RM", "VOL", "rv300", "r60"):
        _eq(got[k], g[k], f"{quote}.{k}")


@pytest.mark.parametrize("quote", ["USDC", "USDT"])
def test_coarse_state_matches_historical_outputs(quote):
    ref, tau = _gold_reference(); c = GOLD["coarse_in"]
    got = S.coarse_state(ref, np.array(c["bt"]), _arr(c["epx"]), tau, quote)
    for nm, x, w in zip(("g", "r60", "rv"), got, GOLD[f"coarse_{quote}"]):
        _eq(x, w, f"{quote}.{nm}")


def _gold_frame():
    F = GOLD["c2_frame"]
    return {k: np.array(v, object if k == "origin" else None) for k, v in F.items()}


def test_c2_matches_historical_outputs():
    F = _gold_frame(); w = GOLD["c2_out"]
    out = S.c2("DIR", F["dir"], np.ones(len(F["dir"]), bool), F["win"], F["solver"], F["s0_gap"], F["s0_mom"], F["s0_vol"], F["origin"], F["ts"])
    assert out["status"]["status"] == w["status"] and list(out["status"]["failed"]) == w["failed"]
    for smp in ("primary", "drop_top5"):
        for k in ("supported_share_of_eligible", "comparable_origins", "estimable", "tokens"):
            _eq(out[smp][k], w[smp][k], f"{smp}.{k}")
        assert set(out[smp].get("cmi", {})) == set(w[smp]["cmi"])
        for k, v in w[smp]["cmi"].items():
            _eq(out[smp]["cmi"][k], v, f"{smp}.cmi.{k}")


def _gold_test_rows():
    F = _gold_frame(); keep = (F["win"] == 2) & ~F["solver"].astype(bool)
    sc, ok = S.cell_code(F["s0_gap"][keep], F["s0_mom"][keep], F["s0_vol"][keep])
    o = S.factorize(F["origin"][keep])[ok]
    mon = np.unique(F["ts"][keep].astype("datetime64[s]").astype("datetime64[M]"), return_inverse=True)[1]
    first = {v: i for i, v in reversed(list(enumerate(mon)))}                    # pandas factorize order
    order = {v: r for r, v in enumerate(sorted(first, key=first.get))}
    return sc[ok], o, F["dir"][keep][ok].astype(np.int64), np.array([order[v] for v in mon])[ok]


def test_support_matches_historical_outputs():
    s, o, _, _ = _gold_test_rows(); sup = S.support(o, s)
    for k, v in GOLD["support_out"].items():
        got = sorted(sup[k]) if isinstance(sup[k], (set, frozenset)) else sup[k]
        _eq(got, v, k)


def test_cmi_test_matches_historical_outputs():
    s, o, a, mon = _gold_test_rows()
    got = S.cmi_test(s, o, {"DIR": a}, s * 3 + mon, 19, 11)["DIR"]
    assert set(got) == set(GOLD["cmi_test_out"])
    for k, v in GOLD["cmi_test_out"].items():
        _eq(got[k], v, k)


def test_seed_for_matches_historical_values():
    assert {str(d): S.seed_for("DIR", "c2", d) for d in (0, 5)} == GOLD["seed_for"]


# ---------------------------------------------------------------- rules the fixture frame does not exercise
def test_p_value_counts_null_ties_as_extreme():
    s = np.zeros(200, int); o = np.repeat(np.arange(4), 50); a = np.zeros(200, int)      # one action: every null equals obs
    r = S.cmi_test(s, o, {"A": a}, s, 9, 1)["A"]
    assert r["cmi"] == pytest.approx(0.0, abs=1e-12) and r["p"] == 1.0                                             # (1 + #{null >= obs}) / (n + 1)


def test_top_origins_break_count_ties_by_first_appearance():
    x = np.array(["c", "a", "b", "b", "a", "c", "d"], object)                            # a, b, c tie at 2
    assert S._top_counts(x, 2).tolist() == ["c", "a"]


def test_blocks_outside_shared_cells_are_not_supported():
    o = np.r_[np.repeat(np.arange(12), 30), np.repeat(np.arange(5), 6)]
    s = np.r_[np.tile(np.repeat([0, 1, 2], 10), 12), np.full(30, 9)]                     # cell 9: 5 origins < K_SHARED
    sup = S.support(o, s)
    assert sup["supported"][:360].all() and not sup["supported"][360:].any()


def test_vol_uses_the_volatility_floor():
    cex = {"ref": np.array([2000.0]), "r12": np.array([0.0]), "rm": np.array([0.0]), "r60": np.array([0.0]), "rv300": np.array([0.1])}
    assert S.scaled_state([2000.0], cex)["VOL"][0] == pytest.approx(np.log(0.5))


def test_estimable_needs_half_of_eligible_rows_supported():
    sup = {"supported": np.r_[np.ones(45, bool), np.zeros(55, bool)], "comparable": np.arange(60)}
    assert not S.estimable(sup, 100)["estimable"]                                       # 0.45 < 0.50
    sup["supported"] = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    assert S.estimable(sup, 100)["estimable"]


# ---------------------------------------------------------------- C2 boundaries and invalid actions (historical outputs)
def test_c2_boundaries_match_historical_outputs():
    F = GOLD["boundary_frame"]; w = GOLD["boundary_out"]
    win, solver = np.array(F["win"]), np.array(F["solver"], bool); usd = _arr(F["usd"]); ok = np.isfinite(usd) & (usd > 0)
    edges = S.train_edges(usd, (win == 0) & ~solver & ok)
    _eq(edges, w["edges"], "edges")
    out = S.c2("SIZE", S.right_inclusive(usd, edges, ok), ok, win, solver, F["s0_gap"], F["s0_mom"], F["s0_vol"],
               np.array(F["origin"], object), np.array(F["ts"]))
    assert (out["status"]["status"], list(out["status"]["failed"])) == (w["status"], w["failed"]) == ("INCONCLUSIVE", ["support"])
    for smp in ("primary", "drop_top5"):
        for k in ("supported_share_of_eligible", "comparable_origins", "estimable", "tokens"):
            assert out[smp][k] == w[smp][k], (smp, k)
    assert out["primary"]["comparable_origins"] == 54 and not out["drop_top5"]["estimable"]   # top-5 removal: 49 < 50
    for k, v in w["cmi"].items():
        _eq(out["primary"]["cmi"][k], v, k)


def test_c2_rejects_valid_rows_without_an_action_code():
    n = 4; z = np.zeros(n, int)
    with pytest.raises(ValueError):
        S.c2("SIZE", np.array([0, 1, -1, 2]), np.ones(n, bool), z + 2, z.astype(bool), z + 2, z + 1, z, np.array(list("abcd"), object), z)


def test_invalid_actions_do_not_count_toward_eligibility():
    n = 30; z = np.zeros(n, int); a = np.r_[np.zeros(29, int), -1]; valid = a >= 0
    out = S.c2("SIZE", a, valid, z + 2, z.astype(bool), z + 2, z + 1, z, np.array(["o"] * n, object), z + 1_767_225_600)
    assert out["primary"]["tokens"] == 29


def test_support_thresholds_at_the_boundary():
    # 10 origins with 30 rows in cells 0-2; cell 3: origins 0-9 with 5-row blocks (shared); cell 4: origins 0-8 (9 < 10);
    # cell 5: origin 0 with a 4-row block only
    o = np.r_[np.repeat(np.arange(10), 30), np.repeat(np.arange(10), 5), np.repeat(np.arange(9), 5), np.zeros(4, int)]
    s = np.r_[np.tile(np.repeat([0, 1, 2], 10), 10), np.full(50, 3), np.full(45, 4), np.full(4, 5)]
    sup = S.support(o, s); cells = {c: sup["supported"][s == c] for c in range(6)}
    assert sup["shared_cells"] == 4 and cells[3].all() and not cells[4].any() and not cells[5].any()
