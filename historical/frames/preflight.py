"""Conditional-policy Stage 0: data / identification / overlap preflight (compute host, read-only; no model is fitted).
Every definition and the Stage 0 recommendation rule are frozen in CP_OVERLAP_PREFLIGHT.md §1-§6 together with this file, before any action x state x origin statistic is computed.
Guards: lp12 / valid12 are dropped on load and never read; the population ends 2026-10-01 (P-EXEC H2 never touched); action x state x origin statistics use W_EXP only, W_RES enters marginal coverage only.
python -m realdata.conditional_policy.preflight OUT_DIR"""
from __future__ import annotations
import glob, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from realdata.m_world.phase0 import schema as S0
from realdata.n0.construct_opportunities import asof_age

H = Path("inputs")
T_START, W_EXP_END, T_END = 1704067200, 1767225600, 1790812800        # population [2024-01-01, 2026-10-01); W_EXP [2024-01-01, 2026-01-01); W_RES [2026-01-01, 2026-10-01)
PUBLISH_S = 12; ETH_STALE, Q_STALE = 2, 5                                 # a block's end state counts as public PUBLISH_S after its slot start; reference staleness as in N0 / atlas
GAP_NEUTRAL, GAP_HI, MOM_THR = 5.0, 20.0, 5.0
VOL_EDGES = (9.97278912181958, 16.67886318202182)                         # frozen N0 rv300 tercile edges (bp)
MIN_ORIGIN, MIN_CELL, K_SHARED, MIN_SHARED_CELLS = 30, 5, 10, 3
N_PERM, N_PERM_SENS, SEED, TOP_DROP, DEGENERATE = 199, 99, 20261028, 5, 0.95
OUTCOME_COLUMNS = ("lp12", "valid12")
TIERS = ("L1", "SLOT", "SEEN")
ACTIONS = ("DIR", "SIZE", "BID")
LEVELS = {"S_a": ("gap",), "S_b": ("gap", "mom"), "S_c": ("gap", "mom", "vol"), "S_d": ("gap", "mom", "vol", "basefee"), "S_e": ("gap", "mom", "vol", "basefee", "period"), "S_f": ("gap", "mom", "vol", "hour")}
PRIMARY_LEVEL = "S_c"
RULE = {"stop_state_coverage": 0.70, "stop_supported_share": 0.50, "stop_comparable_origins": 50, "go_min_actions": 2, "go_materiality": 0.02, "go_degenerate_max": 0.90, "go_public_lag_le12": 0.80,
        "estimable_supported_share": 0.50, "estimable_comparable_origins": 50}
LABELS = {"GO": "GO — CONDITIONALLY OBSERVED POLICY MODEL FEASIBLE", "NARROW": "NARROW — DESCRIPTIVE EXECUTION BEHAVIOUR ONLY", "STOP": "STOP — INSUFFICIENT EX-ANTE STATE OR SUPPORT"}


def sha(p):
    with open(p, "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def drop_outcomes(df):
    df = df.drop(columns=[c for c in OUTCOME_COLUMNS if c in df.columns])
    assert not set(OUTCOME_COLUMNS) & set(df.columns); return df


# ---- state reconstruction at an anchor time tau (strict as-of)
def pool_block_index(block_ts, tau):
    """index of the latest block whose end-of-block pool state is public by tau (slot start <= tau - PUBLISH_S); -1 if none"""
    return np.searchsorted(np.asarray(block_ts), np.asarray(tau, np.int64) - PUBLISH_S, side="right") - 1


class Reference:
    """ETHUSDT / USDCUSDT 1 s closes; every lookup uses closes of seconds strictly before tau"""
    def __init__(self, es, ec, qs, qc):
        self.es, self.ec, self.qs, self.qc = es, ec, qs, qc; self.base = int(es[0]); n = int(es[-1]) - self.base + 2; g = np.full(n, np.nan); g[es - self.base] = ec
        pos = np.where(np.isfinite(g), np.arange(n), 0); np.maximum.accumulate(pos, out=pos); g = g[pos]; lr = np.zeros(n); lr[1:] = np.log(g[1:] / g[:-1]); lr[~np.isfinite(lr)] = 0.0
        self.cs = np.cumsum(lr ** 2); self.n = n

    def state(self, tau):
        """(ref, r60_bp, rv300_bp) at tau; rv300 = sqrt(sum of squared 1 s log returns ending in (tau-301, tau-1]) on the forward-filled grid (N0 / atlas definition)"""
        t = np.asarray(tau, np.int64); e, _ = asof_age(self.es, self.ec, t, ETH_STALE); q, _ = asof_age(self.qs, self.qc, t, Q_STALE); e60, _ = asof_age(self.es, self.ec, t - 60, ETH_STALE)
        k = t - self.base; ok = (k - 301 >= 0) & (k - 1 < self.n); rv = np.full(len(t), np.nan); kk = k[ok]; rv[ok] = np.sqrt(np.maximum(self.cs[kk - 1] - self.cs[kk - 301], 0.0)) * 1e4
        return e / q, 1e4 * np.log(e / e60), rv


def tier_state(ref, block_ts, end_px, tau):
    """signed gap (bp, pool rich > 0) of the latest public pool end state against the reference at tau, plus r60 and rv300 at tau"""
    j = pool_block_index(block_ts, tau); px = np.where(j >= 0, end_px[np.maximum(j, 0)], np.nan); r, r60, rv = ref.state(tau); return 1e4 * np.log(px / r), r60, rv


# ---- coarse state and action codes (fixed edges; -1 = missing)
def gap_level(g):
    """0 CHEAP_HI g < -20 | 1 CHEAP -20 <= g < -5 | 2 NEUTRAL |g| <= 5 | 3 RICH 5 < g <= 20 | 4 RICH_HI g > 20"""
    g = np.asarray(g, float); out = np.where(g < -GAP_HI, 0, np.where(g < -GAP_NEUTRAL, 1, np.where(g <= GAP_NEUTRAL, 2, np.where(g <= GAP_HI, 3, 4))))
    return np.where(np.isfinite(g), out, -1).astype(np.int64)


def mom_level(r60):
    r = np.asarray(r60, float); return np.where(~np.isfinite(r), -1, np.where(r < -MOM_THR, 0, np.where(r > MOM_THR, 2, 1))).astype(np.int64)


def right_inclusive(x, edges, valid=None):
    x = np.asarray(x, float); ok = np.isfinite(x) if valid is None else np.isfinite(x) & np.asarray(valid, bool)
    return np.where(ok, np.minimum(np.searchsorted(np.asarray(edges, float), x, side="left"), len(edges)), -1).astype(np.int64)


def utc_period(ts): return ((np.asarray(ts, np.int64) % 86400) // 21600).astype(np.int64)


def bid_gwei(tx_type, max_prio, gas_price, base_fee):
    """offered priority bid: typed (2/3/4) maxPriorityFeePerGas; legacy (0/1) gasPrice - baseFee. NaN when missing or negative"""
    t = np.asarray(tx_type); typed = np.isin(t, [2, 3, 4]); b = np.where(typed, np.asarray(max_prio, float), np.asarray(gas_price, float) - np.asarray(base_fee, float)) / 1e9
    return np.where(np.isfinite(b) & (b >= 0), b, np.nan)


def cap_binding(tx_type, max_fee, max_prio, base_fee):
    """typed tx whose effective tip was set by maxFee - baseFee rather than by the offered bid"""
    typed = np.isin(np.asarray(tx_type), [2, 3, 4]); mf, mp, bf = (np.asarray(x, float) for x in (max_fee, max_prio, base_fee)); return typed & np.isfinite(mf) & np.isfinite(mp) & (mf - bf < mp)


def identity_class(routing, evidence, tx_to):
    r = np.asarray(routing, object); e = np.asarray(evidence, object); miss = pd.isna(np.asarray(tx_to, object))
    out = np.select([miss, r == "INTENT_SETTLEMENT", np.isin(r, ["UNIVERSAL_ROUTER", "AGGREGATOR_ROUTER"]), r == "AUTOMATION_EXECUTOR", r == "DIRECT_POOL", e == "SUPPORTED_INFERENCE"],
                    ["TX_TO_MISSING", "SOLVER_FOR_SIGNED_ORDER", "USER_VIA_VERIFIED_ROUTER", "AUTOMATION_EXECUTOR", "DIRECT_POOL", "SHARED_CONTRACT_E1E2"], "UNCLASSIFIED_CONTRACT")
    return out.astype(object)


# ---- conditional information diagnostics
def _xlogx(keys):
    _, c = np.unique(keys, return_counts=True); c = c.astype(float); return float((c * np.log(c)).sum())


def cmi(s, o, a):
    """plug-in I(A; O | S) in nats from non-negative integer codes"""
    s, o, a = (np.asarray(x, np.int64) for x in (s, o, a)); n = len(s)
    if n == 0: return np.nan
    no, na = int(o.max()) + 1, int(a.max()) + 1
    return (_xlogx((s * no + o) * na + a) + _xlogx(s) - _xlogx(s * no + o) - _xlogx(s * na + a)) / n


def cond_entropy(s, a):
    s, a = np.asarray(s, np.int64), np.asarray(a, np.int64); na = int(a.max()) + 1; return (_xlogx(s) - _xlogx(s * na + a)) / len(s)


def permute_within(strata, x, rng):
    """x with its values randomly permuted among positions sharing a stratum"""
    st = np.asarray(strata); base = np.argsort(st, kind="stable"); order = np.lexsort((rng.random(len(st)), st)); out = np.empty_like(x); out[base] = np.asarray(x)[order]; return out


def cmi_test(s, o, actions, strata, n_perm, seed):
    """observed I(A;O|S) for each action against a null permuting origin labels within `strata` (a refinement of s), which keeps every origin's stratum counts and every token's (s, a);
    actions: {name: codes, -1 = missing}; one shared permutation stream for all actions"""
    rng = np.random.default_rng(seed); s, o, strata = (np.asarray(x, np.int64) for x in (s, o, strata)); res = {}
    obs = {k: cmi(s[a >= 0], o[a >= 0], a[a >= 0]) for k, a in actions.items()}; null = {k: [] for k in actions}
    for _ in range(n_perm):
        op = permute_within(strata, o, rng)
        for k, a in actions.items(): m = a >= 0; null[k].append(cmi(s[m], op[m], a[m]))
    for k, a in actions.items():
        m = a >= 0; nl = np.asarray(null[k]); hc = cond_entropy(s[m], a[m]) if m.any() else np.nan; ex = obs[k] - nl.mean()
        res[k] = {"tokens": int(m.sum()), "cmi": obs[k], "null_mean": float(nl.mean()), "null_q99": float(np.quantile(nl, 0.99)), "p": float((1 + (nl >= obs[k]).sum()) / (n_perm + 1)), "excess": float(ex),
                  "h_a_given_s": float(hc), "excess_over_h": float(ex / hc) if hc > 0 else np.nan, "ratio_to_null": float(obs[k] / nl.mean()) if nl.mean() > 0 else np.nan}
    return res


def support(o, s):
    """eligible origins (>= MIN_ORIGIN tokens), origin-cell blocks (>= MIN_CELL), shared cells (>= K_SHARED eligible origins with a block); returns masks and counts"""
    o, s = np.asarray(o, np.int64), np.asarray(s, np.int64); n_o = np.bincount(o); elig = n_o[o] >= MIN_ORIGIN; ns = int(s.max()) + 1 if len(s) else 1; key = o * ns + s
    u, c = np.unique(key[elig], return_counts=True); blk = u[c >= MIN_CELL]; bs = blk % ns
    cs, cn = np.unique(bs, return_counts=True); shared = cs[cn >= K_SHARED]; ok_blk = blk[np.isin(bs, shared)]
    sup = elig & np.isin(key, ok_blk); uo, nb = np.unique(ok_blk // ns, return_counts=True); comparable = uo[nb >= MIN_SHARED_CELLS]
    return {"eligible": elig, "supported": sup, "shared_cells": int(len(shared)), "observed_cells": int(len(np.unique(s))), "eligible_origins": int((n_o >= MIN_ORIGIN).sum()), "comparable": comparable}


def action_variation(o, s, a):
    """origin-cell blocks with >= MIN_CELL tokens: share whose modal action carries >= DEGENERATE of the block (no within-origin choice variation at comparable state)"""
    df = pd.DataFrame({"o": o, "s": s, "a": a}); n_osa = df.value_counts(); g = n_osa.groupby(level=["o", "s"]); bc = pd.DataFrame({"n": g.sum(), "modal": g.max() / g.sum()}); bc = bc[bc.n >= MIN_CELL]
    na = df.groupby(["o", "a"]).size(); om = na.groupby(level="o").max() / na.groupby(level="o").sum()
    return {"blocks": int(len(bc)), "degenerate_block_share": float((bc.modal >= DEGENERATE).mean()) if len(bc) else np.nan, "degenerate_block_token_share": float(bc.n[bc.modal >= DEGENERATE].sum() / bc.n.sum()) if len(bc) else np.nan,
            "origins_overall_degenerate_share": float((om >= DEGENERATE).mean()), "median_block_modal_share": float(bc.modal.median()) if len(bc) else np.nan}


def estimable(sup, n_tokens_eligible):
    share = float(sup["supported"].sum() / n_tokens_eligible) if n_tokens_eligible else 0.0
    return {"supported_share_of_eligible": share, "comparable_origins": int(len(sup["comparable"])),
            "estimable": bool(share >= RULE["estimable_supported_share"] and len(sup["comparable"]) >= RULE["estimable_comparable_origins"])}


def heterogeneous(r):
    """one action at one level: excess beyond the within-stratum null q99 and material relative to H(A|S)"""
    return bool(r["cmi"] > r["null_q99"] and np.isfinite(r["excess_over_h"]) and r["excess_over_h"] >= RULE["go_materiality"])


def decide(d):
    """Stage 0 recommendation from the frozen inputs (CP_OVERLAP_PREFLIGHT.md §6); returns (key, reasons)"""
    why = []
    if d["state_coverage_L1"] < RULE["stop_state_coverage"]: why.append("STOP: L1 complete-state coverage below threshold")
    if d["supported_share"] < RULE["stop_supported_share"]: why.append("STOP: shared-support share below threshold")
    if d["comparable_origins"] < RULE["stop_comparable_origins"]: why.append("STOP: too few comparable origins")
    if why: return "STOP", why
    ok = [a for a in ACTIONS if d["primary"][a] and d["loo"][a] and d["degenerate_block_share"][a] < RULE["go_degenerate_max"]]
    deep = d["deep_level_estimable"]; pub = d["seen_estimable"]
    rob = [a for a in ok if deep and d["deep"][a] and pub and d["seen"][a]]
    if len(ok) < RULE["go_min_actions"]: why.append(f"NARROW: only {len(ok)} primary action(s) heterogeneous beyond exposure at S_c with top-{TOP_DROP} removed and non-degenerate")
    if not deep: why.append("NARROW: neither S_e nor S_d estimable")
    if not pub: why.append("NARROW: decision-time (SEEN) comparison not estimable on the public subset")
    if len(rob) < RULE["go_min_actions"]: why.append(f"NARROW: only {len(rob)} action(s) survive the deeper-state and SEEN-tier checks")
    if d["public_lag_le12"] < RULE["go_public_lag_le12"]: why.append("NARROW: public transactions too often pending longer than one slot; the L1 anchor is not a justified decision-time proxy")
    return ("NARROW", why) if why else ("GO", [f"GO: actions {rob} pass every frozen condition"])


# ---- real-data assembly (compute host)
def ref_series(sym):
    """same archive set and de-duplication as realdata.lp_reference_validity.scan.ref_series (fa5f0ebc)"""
    files = sorted({Path(f).name: f for d in (H / "rep24" / "atlas" / "binance", H / "atlas" / "binance", H / "p2h" / "atlas" / "binance") for f in glob.glob(str(d / f"{sym}_*.npz"))}.values())
    parts = [np.load(f) for f in files]; sec = np.concatenate([p["sec"] for p in parts]); c = np.concatenate([p["close"] for p in parts]); o = np.argsort(sec, kind="stable"); sec, c = sec[o], c[o]; keep = np.r_[True, np.diff(sec) > 0]
    return sec[keep].astype(np.int64), c[keep], {Path(f).name: sha(f) for f in files}


def assemble():
    F = pd.read_pickle(H / "mworld" / "facets.pkl")[["h", "b", "ti", "ts", "origin", "usdc", "side", "F7_routing", "F7_evidence", "tx_to", "year", "quarter", "month"]]
    T = drop_outcomes(pd.read_pickle(H / "pexec" / "trades.pkl"))[["h", "type", "max_fee", "max_prio", "gas_price", "base_fee", "tx_coinbase_eth", "trace_available", "first_seen_ms", "mempool_covered", "mempool", "g_bp"]]
    R = F.merge(T, on="h", how="left", validate="one_to_one"); assert len(R) == len(F) and R.ts.max() < T_END and R.ts.min() >= T_START
    R = R.sort_values(["b", "ti"]).reset_index(drop=True); R["first_in_block"] = R.b.ne(R.b.shift()); return R


def run(out):
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True); res = {"generated_utc": pd.Timestamp.now("UTC").isoformat(), "rule": RULE, "constants": {k: globals()[k] for k in (
        "T_START", "W_EXP_END", "T_END", "PUBLISH_S", "ETH_STALE", "Q_STALE", "GAP_NEUTRAL", "GAP_HI", "MOM_THR", "VOL_EDGES", "MIN_ORIGIN", "MIN_CELL", "K_SHARED", "MIN_SHARED_CELLS", "N_PERM", "N_PERM_SENS", "SEED", "TOP_DROP", "DEGENERATE")}}
    src = {p: sha(H / p) for p in ("mworld/facets.pkl", "pexec/trades.pkl", "exec_ub/refval_blocks.npz", "mworld/bins.json", "pexec/acq/mempool_first_seen.csv.gz")}
    bins = json.loads((H / "mworld" / "bins.json").read_text()); F3E, F4E = bins["F3_size_usdc_quartile_edges"], bins["F4a_tip_gwei_quartile_edges"]
    R = assemble(); n_all = len(R); Z = np.load(H / "exec_ub" / "refval_blocks.npz"); BT, END, BN, EP = Z["ts"], Z["end_px"], Z["b"], Z["in_ep"]
    es, ec, he = ref_series("ETHUSDT"); qs, qc, hq = ref_series("USDCUSDT"); ref = Reference(es, ec, qs, qc); src["binance"] = {**he, **hq}; res["sources_sha256"] = src
    ts = R.ts.to_numpy(np.int64); pub = (R.mempool.to_numpy() == 0) & np.isfinite(R.first_seen_ms.to_numpy(float))
    tau = {"SLOT": ts, "L1": ts - PUBLISH_S, "SEEN": np.floor(np.where(pub, R.first_seen_ms.to_numpy(float), ts * 1000.0) / 1000).astype(np.int64)}
    st = {}
    for k, tt in tau.items():
        g, r60, rv = tier_state(ref, BT, END, tt); st[k] = {"gap": gap_level(g), "mom": mom_level(r60), "vol": right_inclusive(rv, VOL_EDGES), "g": g}
        if k == "SEEN":
            for c in ("gap", "mom", "vol"): st[k][c] = np.where(pub, st[k][c], -1)
    wexp = ts < W_EXP_END; bf = R.base_fee.to_numpy(float) / 1e9; bf_edges = np.quantile(bf[wexp & np.isfinite(bf)], [1 / 3, 2 / 3]); res["basefee_tercile_edges_gwei_W_EXP"] = bf_edges.tolist()
    common = {"basefee": right_inclusive(bf, bf_edges), "period": utc_period(ts), "hour": (ts - T_START) // 3600, "month": pd.factorize(R.month)[0].astype(np.int64)}
    bid = bid_gwei(R.type, R.max_prio, R.gas_price, R.base_fee); usd = R.usdc.to_numpy(float)
    A = {"DIR": (R.side.to_numpy() > 0).astype(np.int64), "SIZE": right_inclusive(usd, F3E, usd > 0), "BID": right_inclusive(bid, F4E),
         "CB": np.where(R.trace_available.to_numpy(bool), (R.tx_coinbase_eth.fillna(0).to_numpy(float) > 0).astype(np.int64), -1)}
    idc = identity_class(R.F7_routing, R.F7_evidence, R.tx_to); A["ENTRY"] = pd.factorize(idc, sort=True)[0].astype(np.int64)
    O0 = pd.factorize(R.origin)[0].astype(np.int64); i1 = np.where(idc == "SHARED_CONTRACT_E1E2", "c:" + R.tx_to.fillna("").to_numpy(object), R.origin.to_numpy(object)); O1 = pd.factorize(i1)[0].astype(np.int64)
    yr = R.year.to_numpy(); legacy = ~np.isin(R.type.to_numpy(), [2, 3, 4]); capb = cap_binding(R.type, R.max_fee, R.max_prio, R.base_fee)
    vol_reg = right_inclusive(tier_state(ref, BT, END, ts - PUBLISH_S)[2], VOL_EDGES); ep = EP[np.clip(np.searchsorted(BN, R.b.to_numpy()), 0, len(BN) - 1)]
    print(f"assembled {n_all} rows in {time.time() - t0:.0f}s", flush=True)

    # D1 / D2 depth and concentration (marginal; all years)
    def depth(m):
        if not m.any(): return {"tokens": 0}
        o = O0[m]; u = usd[m]; n = np.bincount(o); n = n[n > 0]; uo = np.bincount(o, weights=u); uo = uo[np.bincount(o) > 0]; srt = np.sort(n)[::-1]; su = np.sort(uo)[::-1]; d = {"tokens": int(m.sum()), "origins": int(len(n)),
             "tokens_per_origin_q": dict(zip(("q50", "q75", "q90", "q99", "max"), map(float, (*np.quantile(n, [.5, .75, .9, .99]), n.max()))))}
        for k in (5, 30, 100, 1000): d[f"origins_ge{k}"] = int((n >= k).sum()); d[f"token_share_ge{k}"] = float(n[n >= k].sum() / n.sum()); d[f"usd_share_ge{k}"] = float(uo[n >= k].sum() / uo.sum())
        for k in (1, 5, 10, 50): d[f"top{k}_token_share"] = float(srt[:k].sum() / srt.sum()); d[f"top{k}_usd_share"] = float(su[:k].sum() / su.sum())
        d["hhi_tokens"] = float(((srt / srt.sum()) ** 2).sum()); return d
    res["D1_D2_depth_concentration"] = {"W_EXP": depth(wexp), **{f"year={y}": depth(yr == y) for y in (2024, 2025, 2026)}, **{f"quarter={q}": depth(R.quarter.to_numpy() == q) for q in sorted(R.quarter.unique())}}

    # D6 coverage (marginal; all years, by quarter, by volatility regime and divergence episode)
    def cov(m):
        d = {"tokens": int(m.sum())}
        if not m.any(): return d
        for k in TIERS: c = st[k]; d[f"state_complete_{k}"] = float(((c["gap"] >= 0) & (c["mom"] >= 0) & (c["vol"] >= 0))[m].mean()); d[f"gap_missing_{k}"] = float((c["gap"] < 0)[m].mean())
        d.update({"public_observed": float(pub[m].mean()), "mempool_coverage_unavailable": float((R.mempool.to_numpy() == 2)[m].mean()), "bid_missing": float((A["BID"] < 0)[m].mean()), "size_invalid": float((A["SIZE"] < 0)[m].mean()),
                  "legacy_type": float(legacy[m].mean()), "cap_binding_typed": float(capb[m].sum() / max((~legacy)[m].sum(), 1)), "coinbase_trace_unavailable": float((A["CB"] < 0)[m].mean()),
                  "identity_class": pd.Series(idc[m]).value_counts(normalize=True).round(5).to_dict(), "pexec_inclusion_gap_missing": float((~np.isfinite(R.g_bp.to_numpy(float)))[m].mean())})
        return d
    res["D6_coverage"] = {"all": cov(np.ones(n_all, bool)), **{f"year={y}": cov(yr == y) for y in (2024, 2025, 2026)}, **{f"quarter={q}": cov(R.quarter.to_numpy() == q) for q in sorted(R.quarter.unique())},
                          **{f"vol_regime_L1={v}": cov(vol_reg == v) for v in (-1, 0, 1, 2)}, "divergence_episode": cov(ep), "outside_episode": cov(~ep)}

    # D7 timing / decision-proxy audit (state and timestamps only)
    lag = ts - R.first_seen_ms.to_numpy(float) / 1000
    def lagd(m):
        x = lag[m & pub]; return {"public_tokens": int(len(x)), "q": dict(zip(("q10", "q25", "q50", "q75", "q90", "q99"), map(float, np.quantile(x, [.1, .25, .5, .75, .9, .99])))) if len(x) else None,
                                   **{f"share_le{k}s": float((x <= k).mean()) if len(x) else None for k in (12, 24)}, **{f"share_gt{k}s": float((x > k).mean()) if len(x) else None for k in (60, 300)}}
    def agree(k1, k2, m):
        c1, c2 = st[k1], st[k2]; ok = m & np.all([c1[c] >= 0 for c in ("gap", "mom", "vol")] + [c2[c] >= 0 for c in ("gap", "mom", "vol")], axis=0)
        return {"tokens": int(ok.sum()), "cell_S_c": float(np.all([c1[c][ok] == c2[c][ok] for c in ("gap", "mom", "vol")], axis=0).mean()) if ok.any() else None, **{c: float((c1[c][ok] == c2[c][ok]).mean()) if ok.any() else None for c in ("gap", "mom", "vol")}}
    incl = gap_level(R.g_bp.to_numpy(float)); okc = (incl >= 0) & (st["SLOT"]["gap"] >= 0)
    res["D7_timing"] = {"public_inclusion_lag_s": {"all": lagd(np.ones(n_all, bool)), **{f"year={y}": lagd(yr == y) for y in (2024, 2025, 2026)}, **{f"class={c}": lagd(idc == c) for c in sorted(set(idc))}},
                        "public_share_by_class": {c: float(pub[idc == c].mean()) for c in sorted(set(idc))},
                        "agreement_public": {"SEEN_vs_L1": agree("SEEN", "L1", pub), "SEEN_vs_SLOT": agree("SEEN", "SLOT", pub), "L1_vs_SLOT": agree("L1", "SLOT", pub)}, "agreement_all_L1_vs_SLOT": agree("L1", "SLOT", np.ones(n_all, bool)),
                        "pexec_inclusion_gap_vs_SLOT_gap_level_agreement": {"all": float((incl == st["SLOT"]["gap"])[okc].mean()), "first_target_tx_in_block": float((incl == st["SLOT"]["gap"])[okc & R.first_in_block.to_numpy()].mean()),
                                                                             "later_target_tx_in_block": float((incl == st["SLOT"]["gap"])[okc & ~R.first_in_block.to_numpy()].mean())},
                        "share_not_first_target_tx_in_block": float((~R.first_in_block.to_numpy()).mean())}
    print(f"marginal sections done {time.time() - t0:.0f}s", flush=True)

    # Identity / operator caveats (descriptive)
    unk = wexp & (idc == "UNCLASSIFIED_CONTRACT"); g = pd.DataFrame({"to": R.tx_to.to_numpy(object)[unk], "o": O0[unk]}).groupby("to").o.nunique()
    tok = pd.Series(R.tx_to.to_numpy(object)[unk]).value_counts(); res["identity"] = {"W_EXP_class_share": pd.Series(idc[wexp]).value_counts(normalize=True).round(5).to_dict(),
        "unclassified_contracts": int(len(g)), "unclassified_tokens_via_contracts_with_1_origin": float(tok[g[g == 1].index].sum() / unk.sum()), "via_2_to_20_origins": float(tok[g[(g >= 2) & (g <= 20)].index].sum() / unk.sum()),
        "via_gt20_origins": float(tok[g[g > 20].index].sum() / unk.sum()), "e1e2_origins": int(len(np.unique(O0[wexp & (idc == "SHARED_CONTRACT_E1E2")]))), "I0_identities_W_EXP": int(len(np.unique(O0[wexp]))), "I1_identities_W_EXP": int(len(np.unique(O1[wexp])))}

    # ---- action x state x origin diagnostics: W_EXP only
    def cell(tier, level, m):
        comps = [st[tier][c] if c in ("gap", "mom", "vol") else common[c] for c in LEVELS[level]]; ok = m & np.all([c >= 0 for c in comps], axis=0); code = np.zeros(n_all, np.int64)
        for c in comps: code = code * (int(c.max()) + 2) + (c + 1)
        return ok, code
    def level_test(tier, level, O, m, n_perm, seed, drop_top=0, with_overlap=False):
        ok, s = cell(tier, level, m); o = O[ok]; sc = s[ok]
        if drop_top:
            sup0 = support(o, sc); top = pd.Series(o[sup0["supported"]]).value_counts().index[:drop_top].to_numpy(); keep = ~np.isin(o, top); idx = np.flatnonzero(ok)[keep]; ok = np.zeros(n_all, bool); ok[idx] = True; o, sc = O[ok], s[ok]
        sup = support(o, sc); e = estimable(sup, int(sup["eligible"].sum())); r = {"tokens_complete": int(ok.sum()), "eligible_tokens": int(sup["eligible"].sum()), "eligible_origins": sup["eligible_origins"], "observed_cells": sup["observed_cells"], "shared_cells": sup["shared_cells"], **e}
        if with_overlap: r["overlap"] = overlap(o, sc, sup, {k: A[k][ok] for k in A})
        if not e["estimable"]: r["cmi"] = None; return r
        sp = sup["supported"]; strat = sc[sp] if "hour" in LEVELS[level] else sc[sp] * (int(common["month"].max()) + 1) + common["month"][ok][sp]      # null strata: cell x UTC month (the hour level is already finer)
        r["cmi"] = cmi_test(sc[sp], o[sp], {k: A[k][ok][sp] for k in ACTIONS + ("CB", "ENTRY")}, strat, n_perm, seed); r["supported_tokens"] = int(sp.sum()); return r
    def overlap(o, sc, sup, acts):
        el = sup["eligible"]; oe, se = o[el], sc[el]; per = pd.DataFrame({"o": oe, "sup": sup["supported"][el]}).groupby("o").sup.mean()
        top = pd.Series(oe).value_counts().index[:50].to_numpy(); P = pd.crosstab(oe[np.isin(oe, top)], se[np.isin(oe, top)], normalize="index").to_numpy()
        ovl = np.array([np.minimum(P[i], P[j]).sum() for i in range(len(P)) for j in range(i + 1, len(P))])
        v = {"origin_x_state": S0.cramers_v_bc(pd.crosstab(oe, se).to_numpy())}
        for k in ACTIONS: m = acts[k][el] >= 0; v[f"origin_x_{k}"] = S0.cramers_v_bc(pd.crosstab(oe[m], acts[k][el][m]).to_numpy()); v[f"state_x_{k}"] = S0.cramers_v_bc(pd.crosstab(se[m], acts[k][el][m]).to_numpy())
        deg = {k: action_variation(oe[acts[k][el] >= 0], se[acts[k][el] >= 0], acts[k][el][acts[k][el] >= 0]) for k in ACTIONS}
        return {"supported_share_per_origin_q": dict(zip(("q10", "q25", "q50"), map(float, np.quantile(per.to_numpy(), [.1, .25, .5])))), "top50_pairwise_ovl_q": dict(zip(("q10", "q50", "q90"), map(float, np.quantile(ovl, [.1, .5, .9])))),
                "top50_pairs_ovl_ge_0.5": float((ovl >= 0.5).mean()), "cramers_v_bc": v, "action_variation": deg, "comparable_origin_token_share_of_eligible": float(np.isin(oe, sup["comparable"]).mean())}

    res["W_EXP_tokens"] = int(wexp.sum()); res["state_coverage_W_EXP"] = {k: float(np.all([st[k][c] >= 0 for c in ("gap", "mom", "vol")], axis=0)[wexp].mean()) for k in TIERS}
    D = {}; D["primary"] = level_test("L1", PRIMARY_LEVEL, O0, wexp, N_PERM, SEED, with_overlap=True); print(f"primary done {time.time() - t0:.0f}s", flush=True)
    D["loo_top5"] = level_test("L1", PRIMARY_LEVEL, O0, wexp, N_PERM_SENS, SEED + 1, drop_top=TOP_DROP)
    D["identity_I1"] = level_test("L1", PRIMARY_LEVEL, O1, wexp, N_PERM_SENS, SEED + 2)
    D["levels"] = {lv: level_test("L1", lv, O0, wexp, N_PERM_SENS, SEED + 10 + i) for i, lv in enumerate(LEVELS) if lv != PRIMARY_LEVEL}; print(f"levels done {time.time() - t0:.0f}s", flush=True)
    pubc = wexp & pub & np.all([st[k][c] >= 0 for k in TIERS for c in ("gap", "mom", "vol")], axis=0)
    D["public_subset"] = {k: level_test(k, PRIMARY_LEVEL, O0, pubc, N_PERM_SENS, SEED + 20 + i) for i, k in enumerate(TIERS)}
    D["tier_SLOT_all"] = level_test("SLOT", PRIMARY_LEVEL, O0, wexp, N_PERM_SENS, SEED + 30)
    res["D3_D5_E_conditional"] = D; print(f"conditional done {time.time() - t0:.0f}s", flush=True)

    # recommendation inputs (frozen mapping, §6)
    het = lambda r, a: bool(r.get("cmi") and heterogeneous(r["cmi"][a]))
    deep_lv = "S_e" if D["levels"]["S_e"]["estimable"] else ("S_d" if D["levels"]["S_d"]["estimable"] else None)
    inp = {"state_coverage_L1": res["state_coverage_W_EXP"]["L1"], "supported_share": D["primary"]["supported_share_of_eligible"], "comparable_origins": D["primary"]["comparable_origins"],
           "primary": {a: het(D["primary"], a) for a in ACTIONS}, "loo": {a: het(D["loo_top5"], a) for a in ACTIONS},
           "degenerate_block_share": {a: D["primary"]["overlap"]["action_variation"][a]["degenerate_block_share"] for a in ACTIONS},
           "deep_level": deep_lv, "deep_level_estimable": deep_lv is not None, "deep": {a: het(D["levels"][deep_lv], a) if deep_lv else False for a in ACTIONS},
           "seen_estimable": bool(D["public_subset"]["SEEN"]["estimable"]), "seen": {a: het(D["public_subset"]["SEEN"], a) for a in ACTIONS},
           "public_lag_le12": res["D7_timing"]["public_inclusion_lag_s"]["all"]["share_le12s"]}
    key, why = decide(inp); res["recommendation_inputs"] = inp; res["recommendation"] = {"key": key, "label": LABELS[key], "reasons": why}; res["runtime_s"] = round(time.time() - t0, 1)
    res["guards"] = {"outcome_columns_read": False, "max_ts": int(ts.max()), "h2_accessed": False, "conditional_statistics_window": "W_EXP [2024-01-01, 2026-01-01)", "model_fitted": False}
    (out / "CP_PREFLIGHT_RESULTS.json").write_text(json.dumps(res, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))); print(json.dumps(res["recommendation"], indent=1), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
