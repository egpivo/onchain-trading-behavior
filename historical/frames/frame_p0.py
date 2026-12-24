"""Stage 1a (P0) analysis frame on the compute host: one row per P0 parent (Stage 0 unit), raw actions, identity, and the strict-L1
lagged pre-inclusion state (CP_STATE_ACTION_SPEC.md §3-§6). No action-given-state statistic is computed here and no
transform constant or action edge is fitted (those come from frozen code after the freeze, TRAIN marginals only).

Inputs (all held; no acquisition):
  inputs/mworld/facets.pkl                  P0 rows: h, b, ti, ts, origin (tx.from), usdc, side, F7 routing / evidence, tx_to
  inputs/pexec/trades.pkl                   envelope fields type, max_prio, gas_price, mempool, first_seen_ms (lp12 / valid12 dropped on load)
  inputs/exec_ub/block_ts_all.npz           exact canonical slot timestamps
  inputs/exec_ub/refval_blocks.npz          Stage 0 pool end-of-block prices (cross-check and the C2 coarse state)
  inputs/{rep24,,p2h}/atlas/binance          ETHUSDT / USDCUSDT 1 s closes (Stage 0 Reference)
  INPUTS/p0_events.parquet                     P0 Initialize / Mint / Burn / Swap from creation (data-host export, seal-guarded)
  INPUTS/headers_wsl.parquet                   extension headers, envelope block columns, archived fee histories (data-host export)
  inputs/pexec/acq/headers/*.csv.gz         P-EXEC headers
  inputs/normalized_blocks.parquet   flow_clamm T1 headers (with parentHash)

python -m realdata.conditional_policy.stage1a.frame INPUTS OUT
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from realdata.conditional_policy import preflight as PF
from realdata.conditional_policy.stage1a import replay as RP
from realdata.n0.construct_opportunities import asof_age

H = Path("inputs")
FLOW = Path("inputs/normalized_blocks.parquet")
T0, T_TRAIN_END, T_VAL_END, T1 = 1704067200, 1751328000, 1767225600, 1790812800       # TRAIN < 2025-07-01 <= VAL < 2026-01-01 <= W_RES < 2026-10-01
PUBLISH_S, ETH_STALE, Q_STALE, SIG_FLOOR = 12, 2, 5, 0.5
TIERS = ("VERIFIED_LINK_AND_EIP1559", "VERIFIED_EIP1559", "EXACT_DIRECT_UNLINKED", "EXACT_COMPUTED_FROM_PARENT", "CONFLICT", "MISSING")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def window(ts):
    ts = np.asarray(ts, np.int64)
    return np.where(ts < T_TRAIN_END, 0, np.where(ts < T_VAL_END, 1, np.where(ts < T1, 2, -1))).astype(np.int8)


# ---------------------------------------------------------------- strict-L1 base fee
def _null(v):
    return v is None or (isinstance(v, float) and not np.isfinite(v))


def eip1559_next(bf, gu, gl):
    """base fee of block b'+1 from header b' (integer consensus rule); object arrays of Python ints / None"""
    out = np.empty(len(bf), object)
    for i, (f, u, l) in enumerate(zip(bf, gu, gl)):
        if _null(f) or _null(u) or _null(l):
            out[i] = None; continue
        f, u, l = int(f), int(u), int(l); t = l // 2
        out[i] = f if u == t else (f + max(f * (u - t) // t // 8, 1) if u > t else f - f * (t - u) // t // 8)
    return out


def header_union(inputs):
    """per block: hash, parent, base_fee, gas_used, gas_limit (each the unique held value; disagreements counted)"""
    parts = []
    for f in sorted(glob.glob(str(H / "pexec/acq/headers/*.csv.gz"))):
        x = pd.read_csv(f, dtype={"hash": str}); parts.append(pd.DataFrame({"b": x.b, "hash": x.hash.str.lower(), "parent": None, "base_fee": x.base_fee,
                                                                            "gas_used": x.gas_used, "gas_limit": x.gas_limit, "src": "pexec_headers"}))
    fl = pq.read_table(FLOW, columns=["block_number", "block_hash", "parent_hash", "base_fee_per_gas", "gas_used", "gas_limit"]).to_pandas()
    parts.append(pd.DataFrame({"b": fl.block_number, "hash": fl.block_hash.str.lower(), "parent": fl.parent_hash.str.lower(), "base_fee": fl.base_fee_per_gas,
                               "gas_used": fl.gas_used, "gas_limit": fl.gas_limit, "src": "flow_clamm_T1"}))
    w = pq.read_table(Path(inputs) / "headers_wsl.parquet").to_pandas()
    w["base_fee"] = w.base_fee.astype(object); parts.append(w[["b", "hash", "parent", "base_fee", "gas_used", "src"]].assign(gas_limit=None))
    U = pd.concat(parts, ignore_index=True)
    for c in ("base_fee", "gas_used", "gas_limit"):                      # exact integers as Python ints
        U[c] = U[c].map(lambda v: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else int(v))
    agg, conf = pd.DataFrame(index=pd.Index(np.unique(U.b.to_numpy(np.int64)), name="b")), {}
    for c in ("hash", "parent", "base_fee", "gas_used", "gas_limit"):
        x = U.loc[U[c].notna(), ["b", c]].drop_duplicates(); n = x.groupby("b").size()
        conf[c] = int((n > 1).sum()); agg[c] = x.drop_duplicates("b").set_index("b")[c].reindex(agg.index).astype(object)
        agg[c] = agg[c].where(agg[c].notna(), None)
    src = U.groupby("src").agg(rows=("b", "size"), blocks=("b", "nunique")).to_dict("index")
    return agg, conf, src


def l1_tiers(bprime, hdr):
    """tier per b' (vectorised over unique b'); returns DataFrame indexed by b' with bf_primary (tier 1 only), bf_any (tiers 1-4), tier"""
    u = np.unique(bprime); h0 = hdr.reindex(u); h1 = hdr.reindex(u + 1)
    comp = eip1559_next(h0.base_fee.to_numpy(object), h0.gas_used.to_numpy(object), h0.gas_limit.to_numpy(object))
    d1 = h1.base_fee.to_numpy(object); par = h1.parent.to_numpy(object); hh = h0.hash.to_numpy(object)
    tier = np.empty(len(u), object); prim = np.full(len(u), np.nan); anyv = np.full(len(u), np.nan)
    for i in range(len(u)):
        dv, cv = d1[i], comp[i]; dv = None if _null(dv) else int(dv)
        if dv is not None and cv is not None:
            if dv != cv:
                tier[i] = "CONFLICT"; continue
            link = par[i] is not None and hh[i] is not None and isinstance(par[i], str) and isinstance(hh[i], str) and par[i] == hh[i]
            tier[i] = "VERIFIED_LINK_AND_EIP1559" if link else "VERIFIED_EIP1559"; anyv[i] = dv
            if link:
                prim[i] = dv
        elif dv is not None:
            tier[i] = "EXACT_DIRECT_UNLINKED"; anyv[i] = dv
        elif cv is not None:
            tier[i] = "EXACT_COMPUTED_FROM_PARENT"; anyv[i] = cv
        else:
            tier[i] = "MISSING"
    return pd.DataFrame({"bf_primary": prim, "bf_any": anyv, "tier": tier}, index=u)


# ---------------------------------------------------------------- CEX state
class Cex:
    def __init__(self):
        es, ec, he = PF.ref_series("ETHUSDT"); qs, qc, hq = PF.ref_series("USDCUSDT")
        self.R = PF.Reference(es, ec, qs, qc); self.es, self.ec, self.qs, self.qc = es, ec, qs, qc; self.hashes = {**he, **hq}

    def at(self, tau):
        """ETH/USDC reference, CEX returns r12 over (tau-12, tau] and rm over (tau-60, tau-12], rv300 (bp), all from closes strictly before tau"""
        t = np.asarray(tau, np.int64)
        e, _ = asof_age(self.es, self.ec, t, ETH_STALE); q, _ = asof_age(self.qs, self.qc, t, Q_STALE)
        e12, _ = asof_age(self.es, self.ec, t - 12, ETH_STALE); e60, _ = asof_age(self.es, self.ec, t - 60, ETH_STALE)
        _, r60, rv = self.R.state(t)
        return e / q, 1e4 * np.log(e / e12), 1e4 * np.log(e12 / e60), r60, rv


def state_block(px_pool, cex_out):
    ref, r12, rm, r60, rv = cex_out
    s12 = np.maximum(rv * np.sqrt(12 / 300), SIG_FLOOR); s48 = np.maximum(rv * np.sqrt(48 / 300), SIG_FLOOR)
    gap_bp = 1e4 * np.log(px_pool / ref)
    return {"gap_bp": gap_bp, "GAP": gap_bp / s12, "RS": r12 / s12, "RM": rm / s48, "VOL": np.log(np.maximum(rv, SIG_FLOOR)), "rv300": rv, "r60": r60}


def main(inputs, out):
    t_start = time.time(); out = Path(out); out.mkdir(parents=True, exist_ok=True); inputs = Path(inputs); log = {}
    F = pd.read_pickle(H / "mworld/facets.pkl")[["h", "b", "ti", "ts", "origin", "usdc", "side", "F7_routing", "F7_evidence", "tx_to", "month"]]
    T = PF.drop_outcomes(pd.read_pickle(H / "pexec/trades.pkl"))[["h", "type", "max_prio", "max_fee", "gas_price", "mempool", "first_seen_ms"]]
    R = F.merge(T, on="h", how="left", validate="one_to_one"); del F, T
    assert len(R) and R.ts.min() >= T0 and R.ts.max() < T1
    Z = np.load(H / "exec_ub/block_ts_all.npz"); BN, BT = Z["b"].astype(np.int64), Z["t"].astype(np.int64); assert np.all(np.diff(BN) == 1)
    b = R.b.to_numpy(np.int64); ts = R.ts.to_numpy(np.int64)
    log["ts_equals_canonical"] = int((BT[b - BN[0]] == ts).sum()); log["rows"] = len(R)
    # strict-L1 anchor: tau = slot(b) - 12; pool and fee state of b' = latest block with slot <= tau - 12
    tau = ts - PUBLISH_S; bprime = BN[np.searchsorted(BT, tau - PUBLISH_S, side="right") - 1]
    pub = (R.mempool.to_numpy() == 0) & np.isfinite(R.first_seen_ms.to_numpy(float))
    tau_seen = np.where(pub, np.floor(R.first_seen_ms.to_numpy(float) / 1000), np.nan)
    ok_seen = np.isfinite(tau_seen); tsn = np.where(ok_seen, tau_seen, 0).astype(np.int64)
    bprime_seen = np.where(ok_seen, BN[np.clip(np.searchsorted(BT, tsn - PUBLISH_S, side="right") - 1, 0, None)], -1)
    log["bprime_offsets"] = {str(k): int(v) for k, v in zip(*np.unique(b - bprime, return_counts=True))}
    # ---- tick replay (P0: token0 = USDC)
    evt = pq.read_table(inputs / "p0_events.parquet"); ev = evt.to_pydict()
    # action-definition check: Stage 0 side / usdc vs the row's first P0 Swap (buy ETH <=> amount1 < 0; USD = |amount0| / 1e6)
    sw = evt.filter(pc.equal(evt.column("ev"), "Swap")).select(["h", "amount0", "amount1"]).to_pandas()
    sw = sw.drop_duplicates("h"); chk = R[["h", "side", "usdc"]].merge(sw, on="h", how="left"); del evt, sw
    a1 = chk.amount1.map(lambda v: int(v) if isinstance(v, str) else None); a0 = chk.amount0.map(lambda v: abs(int(v)) / 1e6 if isinstance(v, str) else np.nan)
    has = a1.notna().to_numpy()
    log["action_check"] = {"rows_with_first_swap": int(has.sum()), "dir_agrees": int(((chk.side.to_numpy() > 0) == (a1.fillna(0).to_numpy(float) < 0))[has].sum()),
                           "usd_rel_err_gt_1e-6": int((np.abs(chk.usdc.to_numpy(float) / a0.to_numpy(float) - 1) > 1e-6)[has].sum())}
    need = np.unique(np.concatenate([bprime, bprime_seen[ok_seen]]))
    month = lambda x: (time.strftime("%Y-%m", time.gmtime(int(BT[x - BN[0]]))) if BN[0] <= x <= BN[-1] else None)
    cache = out / "_replay_cache.pkl"                                       # development cache; the final frame is built from a clean run
    log["replay_cache_used"] = cache.exists()
    if cache.exists():
        FT, rstats = pd.read_pickle(cache); assert np.array_equal(FT.index.to_numpy(), need)
    else:
        feats, rstats = RP.replay(ev, need, stable_is_token0=True, block_month=month)
        FT = pd.DataFrame(feats, columns=["px", "depth1_usd", "imp_buy_bp", "imp_sell_bp", "L", "tick"], index=need); pd.to_pickle((FT, rstats), cache)
    del ev
    log["replay"] = rstats; log["replay_s"] = round(time.time() - t_start, 1)
    # cross-check: replayed end-of-block price vs Stage 0 refval end_px (same blocks)
    RV = np.load(H / "exec_ub/refval_blocks.npz"); rb, rpx = RV["b"], RV["end_px"]
    k = np.isin(need, rb); rp = rpx[np.searchsorted(rb, need[k])]; mine = FT.px.to_numpy()[k]; okc = np.isfinite(rp) & np.isfinite(mine)
    log["px_vs_refval"] = {"blocks": int(okc.sum()), "max_abs_rel": float(np.max(np.abs(mine[okc] / rp[okc] - 1))) if okc.any() else None,
                           "share_rel_lt_1e-9": float(np.mean(np.abs(mine[okc] / rp[okc] - 1) < 1e-9)) if okc.any() else None}
    # ---- headers and L1 tiers
    hdr, conf, src = header_union(inputs); log["header_conflicts"] = conf; log["header_sources"] = src
    L1 = l1_tiers(bprime, hdr); L1s = l1_tiers(bprime_seen[ok_seen], hdr)
    # ---- CEX
    cx = Cex(); log["binance_sha256"] = cx.hashes
    fb = FT.reindex(bprime); S = state_block(fb.px.to_numpy(), cx.at(tau))
    fs = FT.reindex(np.where(ok_seen, bprime_seen, need[0])); Ss = state_block(fs.px.to_numpy(), cx.at(np.where(ok_seen, tsn, tau)))
    # Stage 0 coarse state at L1 (C2): Stage 0 code on the Stage 0 price table, unchanged
    g0, r60_0, rv0 = PF.tier_state(cx.R, RV["ts"], RV["end_px"], tau)
    idc = PF.identity_class(R.F7_routing, R.F7_evidence, R.tx_to)
    typed = np.isin(R.type.to_numpy(), [2, 3, 4])
    hour = (ts % 86400) / 3600.0; dow = ((ts // 86400) + 3) % 7                     # 1970-01-01 was a Thursday: dow 0 = Monday
    lb = L1.reindex(bprime); ls_ = L1s.reindex(np.where(ok_seen, bprime_seen, need[0]))
    D = pd.DataFrame({
        "h": R.h.to_numpy(), "b": b, "ti": R.ti.to_numpy(), "ts": ts, "win": window(ts), "origin": R.origin.str.lower().to_numpy(),
        "idc": idc, "solver": idc == "SOLVER_FOR_SIGNED_ORDER", "i1": np.where(idc == "SHARED_CONTRACT_E1E2", "c:" + R.tx_to.fillna("").str.lower().to_numpy(object), R.origin.str.lower().to_numpy(object)),
        "dir": (R.side.to_numpy() > 0).astype(np.int8), "usd": R.usdc.to_numpy(float), "typed": typed, "tx_type": R.type.to_numpy(),
        "bid_gwei": np.where(typed, R.max_prio.to_numpy(float) / 1e9, np.nan),
        "bprime": bprime, "GAP": S["GAP"], "RS": S["RS"], "RM": S["RM"], "VOL": S["VOL"], "gap_bp": S["gap_bp"], "rv300": S["rv300"],
        "BF": np.log(lb.bf_primary.to_numpy(float) / 1e9), "BF_any": np.log(lb.bf_any.to_numpy(float) / 1e9), "bf_tier": lb.tier.to_numpy(object),
        "DEPTH1": np.log(fb.depth1_usd.to_numpy()), "IMP": np.log(0.5 * (fb.imp_buy_bp.to_numpy() + fb.imp_sell_bp.to_numpy())),
        "IMP_ASYM": (fb.imp_buy_bp.to_numpy() - fb.imp_sell_bp.to_numpy()) / (fb.imp_buy_bp.to_numpy() + fb.imp_sell_bp.to_numpy()),
        "HS1": np.sin(2 * np.pi * hour / 24), "HC1": np.cos(2 * np.pi * hour / 24), "HS2": np.sin(4 * np.pi * hour / 24), "HC2": np.cos(4 * np.pi * hour / 24),
        "WKND": (dow >= 5).astype(np.int8),
        "public": pub, "bprime_seen": bprime_seen,
        "GAP_seen": np.where(ok_seen, Ss["GAP"], np.nan), "RS_seen": np.where(ok_seen, Ss["RS"], np.nan), "RM_seen": np.where(ok_seen, Ss["RM"], np.nan),
        "VOL_seen": np.where(ok_seen, Ss["VOL"], np.nan), "BF_seen": np.where(ok_seen, np.log(ls_.bf_primary.to_numpy(float) / 1e9), np.nan),
        "DEPTH1_seen": np.where(ok_seen, np.log(fs.depth1_usd.to_numpy()), np.nan),
        "IMP_seen": np.where(ok_seen, np.log(0.5 * (fs.imp_buy_bp.to_numpy() + fs.imp_sell_bp.to_numpy())), np.nan),
        "IMP_ASYM_seen": np.where(ok_seen, (fs.imp_buy_bp.to_numpy() - fs.imp_sell_bp.to_numpy()) / (fs.imp_buy_bp.to_numpy() + fs.imp_sell_bp.to_numpy()), np.nan),
        "s0_gap": PF.gap_level(g0), "s0_mom": PF.mom_level(r60_0), "s0_vol": PF.right_inclusive(rv0, PF.VOL_EDGES),
    })
    D.to_parquet(out / "stage1a_frame.parquet", index=False)
    log["tier_counts_rows"] = D.groupby(["win", "bf_tier"]).size().unstack(fill_value=0).to_dict("index")
    log["runtime_s"] = round(time.time() - t_start, 1)
    log["frame_sha256"] = sha(out / "stage1a_frame.parquet")
    log["inputs_sha256"] = {"facets.pkl": sha(H / "mworld/facets.pkl"), "trades.pkl": sha(H / "pexec/trades.pkl"), "block_ts_all.npz": sha(H / "exec_ub/block_ts_all.npz"),
                            "refval_blocks.npz": sha(H / "exec_ub/refval_blocks.npz"), "normalized_blocks.parquet": sha(FLOW),
                            **{p.name: sha(p) for p in sorted(inputs.glob("*.parquet"))}}
    (out / "FRAME_LOG.json").write_text(json.dumps(log, indent=1, default=str)); print(json.dumps({k: v for k, v in log.items() if k != "replay"}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
