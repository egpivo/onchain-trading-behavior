"""Frozen V1 market states, state cells and the conditional-information (C2) test.

This module is the single public definition of how the V1 frames' state variables and coarse
state cells are built, and of the C2 support / CMI procedure that uses them. The functions
are ported from the historical V1 research code without changing any definition:

  preflight.py          sha256 4929f91edcc40f02a8e1181300a3bd018b648f33af59149e7e16651ead35edb5
  stage1a/frame.py      sha256 9c3618ee828ac77229c34addaf0f3e769d223bf1d2e4cffe4c412cb81fb6c6fe
  stage1a/run.py        sha256 8294fdb58b5836d81f2e4c0f524ce36d9ba269bd0aad8feae12a4a77e595d652
  stage1b/frame_pool.py sha256 2830426142a17403cddcad6adc8f15832dff2cef3c3e64806fe87f17abcb0f08

See docs/STATE_CELLS.md for the provenance of these files and of the frozen values. The
historical files themselves are not part of this package; tests/test_states.py checks this
port against outputs of the historical functions.

All prices are 1 s Binance closes. Every lookup uses closes of seconds strictly before tau.
Basis points (bp) are 1e4 x natural-log differences.
"""
from __future__ import annotations

import hashlib
from types import MappingProxyType

import numpy as np

# ---------------------------------------------------------------- frozen V1 values
V1 = MappingProxyType({
    "version": "V1",
    "frozen_utc": "2026-10-28T12:30:17Z",
    "gap_neutral_bp": 5.0, "gap_hi_bp": 20.0, "mom_thr_bp": 5.0,
    "vol_edges_bp": (9.97278912181958, 16.67886318202182),
    "publish_s": 12, "eth_stale_s": 2, "q_stale_s": 5, "sig_floor_bp": 0.5,
    "min_origin": 30, "min_cell": 5, "k_shared": 10, "min_shared_cells": 3,
    "estimable_supported_share": 0.50, "estimable_comparable_origins": 50,
    "n_perm": 199, "top_drop": 5, "c2_materiality": 0.02,
    "c2_seed_base": 20261029,   # stage-1a seed of seed_for; the Stage 0 preflight seed (20261028) is a different one
})
"""Frozen V1 constants. Read-only: a different value is a different version, not a default."""

GAP_NEUTRAL, GAP_HI, MOM_THR = V1["gap_neutral_bp"], V1["gap_hi_bp"], V1["mom_thr_bp"]
VOL_EDGES = V1["vol_edges_bp"]
PUBLISH_S, ETH_STALE, Q_STALE, SIG_FLOOR = V1["publish_s"], V1["eth_stale_s"], V1["q_stale_s"], V1["sig_floor_bp"]
MIN_ORIGIN, MIN_CELL, K_SHARED, MIN_SHARED_CELLS = V1["min_origin"], V1["min_cell"], V1["k_shared"], V1["min_shared_cells"]

QUOTES = ("USDC", "USDT")


# ---------------------------------------------------------------- reference prices
def asof(sec, val, t, max_age):
    """Last observation strictly before t (sec < t) and at most max_age s old.
    Returns (value, age); value is NaN when there is none or it is too old."""
    sec = np.asarray(sec); val = np.asarray(val); t = np.asarray(t, np.int64)
    ix = np.searchsorted(sec, t, side="left") - 1; ok = ix >= 0; ixc = np.maximum(ix, 0)
    age = np.where(ok, t - sec[ixc], 10 ** 9); ok &= age <= max_age
    out = np.full(len(t), np.nan); out[ok] = val[ixc[ok]]; return out, age


class Reference:
    """Binance 1 s closes: ETHUSDT (es seconds, ec closes) and USDCUSDT (qs, qc).

    state(tau) returns (ETH/USDC reference, r60, rv300):
      r60   = 1e4 ln(ETHUSDT(tau) / ETHUSDT(tau-60)), each close <= 2 s old
      rv300 = 1e4 sqrt(sum of squared 1 s ETHUSDT log returns ending in (tau-301, tau-1]),
              on a forward-filled 1 s grid; NaN outside the grid
    """

    def __init__(self, es, ec, qs, qc):
        es = np.asarray(es, np.int64); ec = np.asarray(ec, float)
        self.es, self.ec, self.qs, self.qc = es, ec, np.asarray(qs, np.int64), np.asarray(qc, float)
        self.base = int(es[0]); n = int(es[-1]) - self.base + 2; g = np.full(n, np.nan); g[es - self.base] = ec
        pos = np.where(np.isfinite(g), np.arange(n), 0); np.maximum.accumulate(pos, out=pos); g = g[pos]
        lr = np.zeros(n); lr[1:] = np.log(g[1:] / g[:-1]); lr[~np.isfinite(lr)] = 0.0
        self.cs = np.cumsum(lr ** 2); self.n = n

    def state(self, tau):
        t = np.asarray(tau, np.int64)
        e, _ = asof(self.es, self.ec, t, ETH_STALE); q, _ = asof(self.qs, self.qc, t, Q_STALE); e60, _ = asof(self.es, self.ec, t - 60, ETH_STALE)
        k = t - self.base; ok = (k - 301 >= 0) & (k - 1 < self.n); rv = np.full(len(t), np.nan); kk = k[ok]
        rv[ok] = np.sqrt(np.maximum(self.cs[kk - 1] - self.cs[kk - 301], 0.0)) * 1e4
        return e / q, 1e4 * np.log(e / e60), rv


def cex_returns(ref: Reference, tau, quote):
    """CEX part of the continuous state at tau (historical Cex.at / CexQ.at_q).

    ref_px: ETHUSDT / USDCUSDT for a USDC pool, ETHUSDT for a USDT pool
    r12 = 1e4 ln(e(tau) / e(tau-12)); rm = 1e4 ln(e(tau-12) / e(tau-60)); r60 and rv300 as in
    Reference.state. All e are ETHUSDT closes <= 2 s old, so r12 + rm = r60 whenever all three
    closes exist."""
    if quote not in QUOTES:
        raise ValueError(f"quote must be one of {QUOTES}, got {quote!r}")
    t = np.asarray(tau, np.int64)
    e, _ = asof(ref.es, ref.ec, t, ETH_STALE); q, _ = asof(ref.qs, ref.qc, t, Q_STALE)
    e12, _ = asof(ref.es, ref.ec, t - 12, ETH_STALE); e60, _ = asof(ref.es, ref.ec, t - 60, ETH_STALE)
    _, r60, rv = ref.state(t)
    ref_px = e / q if quote == "USDC" else e
    return {"ref": ref_px, "r12": 1e4 * np.log(e / e12), "rm": 1e4 * np.log(e12 / e60), "r60": r60, "rv300": rv}


def scaled_state(px_pool, cex):
    """Continuous model state (historical state_block).

    s12 = max(rv300 sqrt(12/300), 0.5); s48 = max(rv300 sqrt(48/300), 0.5)  (NaN if rv300 is NaN)
    gap_bp = 1e4 ln(px_pool / ref); GAP = gap_bp / s12; RS = r12 / s12; RM = rm / s48;
    VOL = ln(max(rv300, 0.5))"""
    rv = np.asarray(cex["rv300"], float)
    s12 = np.maximum(rv * np.sqrt(12 / 300), SIG_FLOOR); s48 = np.maximum(rv * np.sqrt(48 / 300), SIG_FLOOR)
    gap_bp = 1e4 * np.log(np.asarray(px_pool, float) / cex["ref"])
    return {"gap_bp": gap_bp, "GAP": gap_bp / s12, "RS": cex["r12"] / s12, "RM": cex["rm"] / s48,
            "VOL": np.log(np.maximum(rv, SIG_FLOOR)), "rv300": rv, "r60": cex["r60"], "s12": s12, "s48": s48}


def r60_from_rs_rm(RS, RM, rv300):
    """Undo the RS / RM scaling: RS s12 + RM s48 = r12 + rm, which equals r60 when all three
    ETHUSDT closes exist. NaN where RS or RM is missing (a stale tau-12 close, or no rv300);
    the frozen label s0_mom can exist on those rows, so prefer the stored label."""
    rv = np.asarray(rv300, float)
    s12 = np.maximum(rv * np.sqrt(12 / 300), SIG_FLOOR); s48 = np.maximum(rv * np.sqrt(48 / 300), SIG_FLOOR)
    return np.asarray(RS, float) * s12 + np.asarray(RM, float) * s48


# ---------------------------------------------------------------- coarse state (Stage 0 cells)
def pool_block_index(block_ts, tau):
    """Index of the latest block whose end-of-block pool state is public by tau
    (block time <= tau - 12 s); -1 if none."""
    return np.searchsorted(np.asarray(block_ts), np.asarray(tau, np.int64) - PUBLISH_S, side="right") - 1


def coarse_state(ref: Reference, block_ts, end_px, tau, quote):
    """(gap_bp, r60, rv300) for the coarse cells: the pool's latest public end-of-block price
    against the reference at tau (historical tier_state for USDC pools, the same arithmetic
    against ETHUSDT for USDT pools)."""
    if quote not in QUOTES:
        raise ValueError(f"quote must be one of {QUOTES}, got {quote!r}")
    j = pool_block_index(block_ts, tau); end_px = np.asarray(end_px, float)
    px = np.where(j >= 0, end_px[np.maximum(j, 0)], np.nan)
    r, r60, rv = ref.state(tau)
    if quote == "USDT":
        r, _ = asof(ref.es, ref.ec, np.asarray(tau, np.int64), ETH_STALE)
    return 1e4 * np.log(px / r), r60, rv


def gap_level(g):
    """0 CHEAP_HI g < -20 | 1 CHEAP -20 <= g < -5 | 2 NEUTRAL |g| <= 5 | 3 RICH 5 < g <= 20 | 4 RICH_HI g > 20 | -1 missing"""
    g = np.asarray(g, float)
    out = np.where(g < -GAP_HI, 0, np.where(g < -GAP_NEUTRAL, 1, np.where(g <= GAP_NEUTRAL, 2, np.where(g <= GAP_HI, 3, 4))))
    return np.where(np.isfinite(g), out, -1).astype(np.int64)


def mom_level(r60):
    """On raw r60 (bp): 0 DOWN r60 < -5 | 1 FLAT |r60| <= 5 | 2 UP r60 > 5 | -1 missing"""
    r = np.asarray(r60, float)
    return np.where(~np.isfinite(r), -1, np.where(r < -MOM_THR, 0, np.where(r > MOM_THR, 2, 1))).astype(np.int64)


def right_inclusive(x, edges, valid=None):
    """Bin index with right-inclusive bins (-inf, e0], (e0, e1], ..., (e_last, inf); -1 missing/invalid"""
    x = np.asarray(x, float); ok = np.isfinite(x) if valid is None else np.isfinite(x) & np.asarray(valid, bool)
    return np.where(ok, np.minimum(np.searchsorted(np.asarray(edges, float), x, side="left"), len(edges)), -1).astype(np.int64)


def vol_level(rv300):
    """0 rv300 <= 9.973 | 1 <= 16.679 | 2 above | -1 missing (frozen V1 edges)"""
    return right_inclusive(rv300, VOL_EDGES)


def cell_code(s0_gap, s0_mom, s0_vol):
    """S_c cell = gap x momentum x volatility, encoded s0_gap*100 + s0_mom*10 + s0_vol.
    Returns (code, complete); a row with any missing component (-1) is not complete."""
    g, m, v = (np.asarray(x, np.int64) for x in (s0_gap, s0_mom, s0_vol))
    return g * 100 + m * 10 + v, (g >= 0) & (m >= 0) & (v >= 0)


# ---------------------------------------------------------------- action codes (SIZE / BID, development pool)
def train_edges(x, train_mask):
    """Training-window quartile edges of an action's own values; duplicate edges collapse.

    `train_mask` must already hold the V1 validity rule, as the historical runs did:
    training window, non-solver, finite x, and x > 0 for SIZE (USD) or a typed
    transaction with x >= 0 for BID (priority fee, gwei). Codes are then
    `right_inclusive(x, edges, valid)` with that same validity mask in every window."""
    x = np.asarray(x, float)
    return np.unique(np.quantile(x[np.asarray(train_mask, bool)], [0.25, 0.5, 0.75]))


# ---------------------------------------------------------------- support and CMI
def factorize(x):
    """Integer codes in order of first appearance (pandas.factorize order, no pandas). Values must be non-null."""
    x = np.asarray(x)
    if len(x) == 0:
        return np.zeros(0, np.int64)
    _, first, inv = np.unique(x, return_index=True, return_inverse=True)
    rank = np.empty(len(first), np.int64); rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    return rank[inv.ravel()]


def support(o, s):
    """Eligible origins (>= 30 rows), origin-cell blocks (>= 5 rows), shared cells (>= 10 eligible
    origins with a block); a row is supported if its origin is eligible and its block lies in a
    shared cell; comparable origins have blocks in >= 3 shared cells."""
    o, s = np.asarray(o, np.int64), np.asarray(s, np.int64); n_o = np.bincount(o); elig = n_o[o] >= MIN_ORIGIN
    ns = int(s.max()) + 1 if len(s) else 1; key = o * ns + s
    u, c = np.unique(key[elig], return_counts=True); blk = u[c >= MIN_CELL]; bs = blk % ns
    cs, cn = np.unique(bs, return_counts=True); shared = cs[cn >= K_SHARED]; ok_blk = blk[np.isin(bs, shared)]
    sup = elig & np.isin(key, ok_blk); uo, nb = np.unique(ok_blk // ns, return_counts=True); comparable = uo[nb >= MIN_SHARED_CELLS]
    return {"eligible": elig, "supported": sup, "shared_cells": int(len(shared)), "observed_cells": int(len(np.unique(s))),
            "eligible_origins": int((n_o >= MIN_ORIGIN).sum()), "comparable": comparable}


def estimable(sup, n_tokens_eligible):
    """Estimable if supported rows >= 50% of eligible rows and >= 50 comparable origins."""
    share = float(sup["supported"].sum() / n_tokens_eligible) if n_tokens_eligible else 0.0
    return {"supported_share_of_eligible": share, "comparable_origins": int(len(sup["comparable"])),
            "estimable": bool(share >= V1["estimable_supported_share"] and len(sup["comparable"]) >= V1["estimable_comparable_origins"])}


def _xlogx(keys):
    _, c = np.unique(keys, return_counts=True); c = c.astype(float); return float((c * np.log(c)).sum())


def cmi(s, o, a):
    """Plug-in I(A; O | S) in nats from non-negative integer codes."""
    s, o, a = (np.asarray(x, np.int64) for x in (s, o, a)); n = len(s)
    if n == 0:
        return np.nan
    no, na = int(o.max()) + 1, int(a.max()) + 1
    return (_xlogx((s * no + o) * na + a) + _xlogx(s) - _xlogx(s * no + o) - _xlogx(s * na + a)) / n


def cond_entropy(s, a):
    """H(A | S) in nats."""
    s, a = np.asarray(s, np.int64), np.asarray(a, np.int64); na = int(a.max()) + 1
    return (_xlogx(s) - _xlogx(s * na + a)) / len(s)


def permute_within(strata, x, rng):
    """x with its values randomly permuted among positions that share a stratum."""
    st = np.asarray(strata); base = np.argsort(st, kind="stable"); order = np.lexsort((rng.random(len(st)), st))
    out = np.empty_like(x); out[base] = np.asarray(x)[order]; return out


def cmi_test(s, o, actions, strata, n_perm, seed):
    """Observed I(A; O | S) per action against a null that permutes origin labels within strata
    (a refinement of s); one shared permutation stream. actions: {name: codes, -1 = missing}."""
    rng = np.random.default_rng(seed); s, o, strata = (np.asarray(x, np.int64) for x in (s, o, strata)); res = {}
    obs = {k: cmi(s[a >= 0], o[a >= 0], a[a >= 0]) for k, a in actions.items()}; null = {k: [] for k in actions}
    for _ in range(n_perm):
        op = permute_within(strata, o, rng)
        for k, a in actions.items():
            m = a >= 0; null[k].append(cmi(s[m], op[m], a[m]))
    for k, a in actions.items():
        m = a >= 0; nl = np.asarray(null[k]); hc = cond_entropy(s[m], a[m]) if m.any() else np.nan; ex = obs[k] - nl.mean()
        res[k] = {"tokens": int(m.sum()), "cmi": obs[k], "null_mean": float(nl.mean()), "null_q99": float(np.quantile(nl, 0.99)),
                  "p": float((1 + (nl >= obs[k]).sum()) / (n_perm + 1)), "excess": float(ex), "h_a_given_s": float(hc),
                  "excess_over_h": float(ex / hc) if hc > 0 else np.nan, "ratio_to_null": float(obs[k] / nl.mean()) if nl.mean() > 0 else np.nan}
    return res


def seed_for(*parts):
    """Deterministic seed offset from labels (no Python hash randomisation)."""
    return V1["c2_seed_base"] + int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) % 1_000_000


def c2_status(r):
    """PASS if, for the primary sample and with the top-5 supported origins removed, observed CMI
    exceeds the null 99th percentile and the excess is >= 2% of H(A|S)."""
    if not r["support_ok"]:
        return "INCONCLUSIVE", ["support"]
    if not r["completed"]:
        return "INCONCLUSIVE", ["incomplete"]
    m = V1["c2_materiality"]
    fails = [k for k, ok in (("primary", r["obs"] > r["null_q99"] and r["excess_over_H"] >= m),
                             ("drop_top5", r["obs_drop5"] > r["null_q99_drop5"] and r["excess_over_H_drop5"] >= m)) if not ok]
    return ("FAIL", fails) if fails else ("PASS", [])


def _top_counts(x, k):
    """The k most frequent values, ties in order of first appearance."""
    codes = factorize(x); uniq = np.asarray(x)[np.unique(codes, return_index=True)[1]]
    cnt = np.bincount(codes); order = np.lexsort((np.arange(len(cnt)), -cnt))
    return uniq[order[:k]]


def c2(action, a, valid, win, solver, s0_gap, s0_mom, s0_vol, origin, ts, n_perm=V1["n_perm"], seed=None):
    """C2 on the test window (win == 2): non-solver rows with a valid action and a complete S_c cell;
    strata = cell x UTC month; primary sample and with the top-5 supported origins removed.
    `a`: action codes (DIR: 1 buys ETH, 0 sells; SIZE / BID: `right_inclusive(x, edges, valid)`).
    `valid`: rows with a valid action; every valid row must have a code >= 0, as in the historical
    runs. Invalid rows are dropped before support, so they never count toward eligibility.
    Returns per-sample support, estimability, CMI and the status."""
    a = np.asarray(a, np.int64); valid = np.broadcast_to(np.asarray(valid, bool), a.shape)
    if (valid & (a < 0)).any():   # historical action codes: valid implies a code >= 0
        raise ValueError("valid rows must have an action code >= 0")
    sc_all, ok = cell_code(s0_gap, s0_mom, s0_vol)
    m = (np.asarray(win) == 2) & valid & ~np.asarray(solver, bool) & ok
    sc = sc_all[m]; o = factorize(np.asarray(origin, object)[m]); aa0 = a[m]
    month = np.asarray(ts, np.int64)[m].astype("datetime64[s]").astype("datetime64[M]"); mon = factorize(month)
    out = {}
    for name, drop in (("primary", 0), ("drop_top5", V1["top_drop"])):
        oo, ss, aa, mm = o, sc, aa0, mon
        if drop:
            sup0 = support(oo, ss); top = _top_counts(oo[sup0["supported"]], drop); k = ~np.isin(oo, top)
            oo, ss, aa, mm = oo[k], ss[k], aa[k], mm[k]
        sup = support(oo, ss); e = estimable(sup, int(sup["eligible"].sum())); sp = sup["supported"]; r = dict(e, tokens=int(len(oo)))
        if e["estimable"]:
            sd = seed_for(action, "c2", drop) if seed is None else seed
            r["cmi"] = cmi_test(ss[sp], oo[sp], {action: aa[sp]}, ss[sp] * (int(mm.max()) + 1) + mm[sp], n_perm, sd)[action]
        out[name] = r
    p, d = out["primary"], out["drop_top5"]
    if p["estimable"] and d["estimable"]:
        st = c2_status(dict(support_ok=True, completed=True, obs=p["cmi"]["cmi"], null_q99=p["cmi"]["null_q99"], excess_over_H=p["cmi"]["excess_over_h"],
                            obs_drop5=d["cmi"]["cmi"], null_q99_drop5=d["cmi"]["null_q99"], excess_over_H_drop5=d["cmi"]["excess_over_h"]))
    else:
        st = ("INCONCLUSIVE", ["support"])
    out["status"] = {"status": st[0], "failed": st[1]}
    return out
