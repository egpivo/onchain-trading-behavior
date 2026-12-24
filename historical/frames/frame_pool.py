"""Stage 1b pool-parameterised analysis frame (compute host). One row per parent transaction x pool (the transaction's FIRST Swap in the pool), the same columns
and the same definitions as the frozen Stage 1a P0 frame (`stage1a/frame.py`, unchanged and imported for every shared function), with these pool-parameterised parts:

  orientation   P3 (token0 = USDC): buy ETH <=> amount1 < 0; P1 / P2 / P4 (token0 = WETH, token1 = USDT): buy ETH <=> amount0 < 0 (computed on the data host, `dir_buy_eth`)
  reference     GAP / the Stage 0 coarse gap compare the pool's own quote currency with Binance: USDC pool -> ETHUSDT / USDCUSDT (as Stage 1a);
                USDT pool -> ETHUSDT. CEX returns, rv300 and sigma_h are the Stage 1a functions (`Cex.at` logic, unchanged)
  SIZE          first-leg USD: USDC leg as is; USDT leg / USDCUSDT 1 s close strictly before the block time (<= 5 s old); a stale close gives SIZE = missing (counted)
  identity      F7 `tx.to` map unchanged (`m_world/phase0/routing.py` VERIFIED / SUPPORTED_INFERENCE); DIRECT_POOL = this pool's own address
  anchor / BF   strict-L1: tau = slot(b) - 12 s; b' = latest block with slot <= tau - 12 s; BF = baseFee(b' + 1), primary tier VERIFIED_LINK_AND_EIP1559 only (unchanged l1_tiers)
                headers come from the fullrange header table only (every canonical block; hash, parentHash, baseFee, gasUsed, gasLimit)
  SEEN anchor   not available for P1-P4 (no mempool observations): public = False, *_seen = NaN, bprime_seen = -1
  XG (secondary only, never in the primary state): 1e4 ln(price_p / price_q) / sigma_12 at the end of b', q in R(p) = the two other atlas-set pools with the most TRAIN-window
                Swap events (P2 and P0 for P1 / P3 / P4; P0 and P1 for P2); prices compared in USDC terms (a USDT-quoted price is divided by the USDCUSDT close before tau)
  descriptors   n_pools, other_swaps, pool_rank, n_swaps_pool (cross-pool dependence, never used as state)

No action-given-state statistic and no model is computed here. python -m realdata.conditional_policy.stage1b.frame_pool PID INPUTS OUT
INPUTS holds headers.parquet, <PID>/{events,parents}.parquet and P0/p0_events.parquet (+ the other pools' events for XG) as transferred from the data host.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from realdata.conditional_policy import preflight as PF
from realdata.conditional_policy.stage1a import frame as F1                 # unchanged Stage 1a functions
from realdata.conditional_policy.stage1a import replay as RP                # unchanged Stage 1a replay
from realdata.m_world.phase0 import routing as RT
from realdata.n0.construct_opportunities import asof_age

POOLS = {"P0": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640", "P1": "0x11b815efb8f581194ae79006d24e0d814b7697f6", "P2": "0xc7bbec68d12a0d1830360f8ec58fa599ba1b0e9b",
         "P3": "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8", "P4": "0x4e68ccd3e89f51c3074ca5072bbac773960dfa36"}
STABLE_IS_TOKEN0 = {"P0": True, "P1": False, "P2": False, "P3": True, "P4": False}
QUOTE = {"P0": "USDC", "P1": "USDT", "P2": "USDT", "P3": "USDC", "P4": "USDT"}
XG_REF = {"P1": ("P2", "P0"), "P2": ("P0", "P1"), "P3": ("P2", "P0"), "P4": ("P2", "P0")}      # the two other atlas-set pools with the most TRAIN-window Swap events
PUBLISH_S, ETH_STALE, Q_STALE, SIG_FLOOR = F1.PUBLISH_S, F1.ETH_STALE, F1.Q_STALE, F1.SIG_FLOOR
EV_COLS = ["ev", "b", "ti", "li", "tick_lower", "tick_upper", "amount", "sqrt_price_x96", "tick", "liquidity"]


def classify_pool(to, pool):
    """RT.classify with DIRECT_POOL = this pool (the Stage 0 map was written for P0); every other label is the frozen F7 map"""
    t = (to or "").lower()
    if t == pool:
        return "DIRECT_POOL", "VERIFIED"
    if t in RT.VERIFIED:
        return RT.VERIFIED[t][0], "VERIFIED"
    if t in RT.SUPPORTED_INFERENCE:
        return "UNKNOWN", "SUPPORTED_INFERENCE"
    return "UNKNOWN", "UNKNOWN"


class CexQ(F1.Cex):
    """Stage 1a CEX state with the reference expressed in the pool's quote currency (USDC: ETHUSDT/USDCUSDT as Stage 1a; USDT: ETHUSDT)"""
    def at_q(self, tau, quote):
        t = np.asarray(tau, np.int64)
        e, _ = asof_age(self.es, self.ec, t, ETH_STALE); q, _ = asof_age(self.qs, self.qc, t, Q_STALE)
        e12, _ = asof_age(self.es, self.ec, t - 12, ETH_STALE); e60, _ = asof_age(self.es, self.ec, t - 60, ETH_STALE)
        _, r60, rv = self.R.state(t)
        ref = e / q if quote == "USDC" else e
        return ref, 1e4 * np.log(e / e12), 1e4 * np.log(e12 / e60), r60, rv

    def q_before(self, t):
        q, _ = asof_age(self.qs, self.qc, np.asarray(t, np.int64), Q_STALE)
        return q


def anchors(BN, BT, ts):
    """strict-L1 anchor: tau = slot(b) - 12 s; b' = latest block with slot <= tau - 12 s (b - 2 normally, b - 1 after an empty slot); -1 if before the first held block"""
    tau = np.asarray(ts, np.int64) - PUBLISH_S; ix = np.searchsorted(BT, tau - PUBLISH_S, side="right") - 1; ok = ix >= 0
    return tau, np.where(ok, BN[np.maximum(ix, 0)], -1), ok


def eth_usd_from_sqrt(sqrt_x96, stable_is_token0):
    p = (np.asarray([int(x) for x in sqrt_x96], dtype=object).astype(float) / 2.0 ** 96) ** 2
    return 1e12 / p if stable_is_token0 else p * 1e12


def end_block_prices(ev, stable_is_token0):
    """(block, end-of-block pool price) over every block that has a Swap: the last Swap's post-swap price (Stage 0 `refval` semantics, carried forward by lookup)"""
    ix = np.flatnonzero(ev["ev"] == "Swap"); b = ev["b"][ix]; last = np.r_[b[1:] != b[:-1], True]; ix = ix[last]
    return ev["b"][ix].astype(np.int64), eth_usd_from_sqrt(ev["sqrt_price_x96"][ix], stable_is_token0)


def load_events(path):
    t = pq.read_table(path, columns=EV_COLS).to_pandas()
    return {c: (t[c].to_numpy(object) if c in ("ev", "amount", "sqrt_price_x96", "liquidity") else t[c].to_numpy()) for c in EV_COLS}


def coarse_state(cx, block_ts, end_px, tau, quote):
    """Stage 0 coarse state at L1: the Stage 0 `tier_state` for USDC pools (unchanged call); the same arithmetic against ETHUSDT for USDT pools"""
    if quote == "USDC":
        return PF.tier_state(cx.R, block_ts, end_px, tau)
    j = PF.pool_block_index(block_ts, tau); px = np.where(j >= 0, end_px[np.maximum(j, 0)], np.nan)
    e, _ = asof_age(cx.es, cx.ec, np.asarray(tau, np.int64), ETH_STALE); _, r60, rv = cx.R.state(tau)
    return 1e4 * np.log(px / e), r60, rv


def sha(p):
    return F1.sha(p)


def main(pid, inputs, out):
    t_start = time.time(); inputs, out = Path(inputs), Path(out); out.mkdir(parents=True, exist_ok=True); log = {"pool": pid, "address": POOLS[pid]}
    quote, s0 = QUOTE[pid], STABLE_IS_TOKEN0[pid]
    # ---- headers (exact): slot timestamps, hash / parent / fee fields
    Hd = pq.read_table(inputs / "headers.parquet").to_pandas(); BN = Hd.b.to_numpy(np.int64); BT = Hd.ts.to_numpy(np.int64)
    assert np.all(np.diff(BN) == 1) and np.all(np.diff(BT) > 0), "headers must be contiguous with strictly increasing slot times"
    P = pq.read_table(inputs / pid / "parents.parquet").to_pandas().sort_values(["b", "ti"], kind="stable").reset_index(drop=True)
    assert P.hash_ok.all() and P.origin.notna().all()
    b = P.b.to_numpy(np.int64); ts = P.ts.to_numpy(np.int64); log["rows"] = len(P)
    log["ts_equals_header"] = int((BT[b - BN[0]] == ts).sum())
    assert F1.T0 <= ts.min() and ts.max() < F1.T1
    # ---- strict-L1 anchor
    tau, bprime, valid_anchor = anchors(BN, BT, ts); ix = np.where(valid_anchor, bprime - BN[0], 0)
    log["anchor_before_window"] = int((~valid_anchor).sum()); log["bprime_offsets"] = {str(k): int(v) for k, v in zip(*np.unique((b - bprime)[valid_anchor], return_counts=True))}
    assert np.all(bprime[valid_anchor] < b[valid_anchor]) and np.all(BT[bprime[valid_anchor] - BN[0]] <= tau[valid_anchor] - PUBLISH_S)
    # ---- tick replay of this pool (and the XG reference pools) at every needed b'
    need = np.unique(bprime[valid_anchor]); ev = load_events(inputs / pid / "events.parquet")
    month = lambda x: (time.strftime("%Y-%m", time.gmtime(int(BT[x - BN[0]]))) if BN[0] <= x <= BN[-1] else None)
    feats, rstats = RP.replay(ev, need, stable_is_token0=s0, block_month=month)
    FT = pd.DataFrame(feats, columns=["px", "depth1_usd", "imp_buy_bp", "imp_sell_bp", "L", "tick"], index=need); log["replay"] = rstats
    blk_end, px_end = end_block_prices(ev, s0); keep_e = (blk_end >= BN[0]) & (blk_end <= BN[-1]); blk_end, px_end = blk_end[keep_e], px_end[keep_e]; del ev
    log["replay_s"] = round(time.time() - t_start, 1)
    # ---- L1 base fee tiers from the fullrange headers
    u = np.unique(np.concatenate([need, need + 1])); sub = Hd.set_index("b").reindex(u)
    hdr = pd.DataFrame({"hash": sub.hash.astype(object), "parent": sub.parent.astype(object), "base_fee": sub.base_fee.map(lambda v: None if pd.isna(v) else int(v)).astype(object),
                        "gas_used": sub.gas_used.map(lambda v: None if pd.isna(v) else int(v)).astype(object), "gas_limit": sub.gas_limit.map(lambda v: None if pd.isna(v) else int(v)).astype(object)}, index=u)
    del Hd, sub
    L1 = F1.l1_tiers(need, hdr); lb = L1.reindex(bprime)
    # ---- CEX state
    cx = CexQ(); log["binance_sha256"] = cx.hashes
    fb = FT.reindex(bprime); cexo = cx.at_q(tau, quote); S = F1.state_block(fb.px.to_numpy(), cexo)
    sig12 = np.maximum(cexo[4] * np.sqrt(12 / 300), SIG_FLOOR)
    g0, r60_0, rv0 = coarse_state(cx, BT[np.searchsorted(BN, blk_end)], px_end, tau, quote)
    # ---- XG (secondary): other pools' price at the end of b', in USDC terms
    qtau, _ = asof_age(cx.qs, cx.qc, np.asarray(tau, np.int64), Q_STALE)
    def usdc_terms(px, qt):
        return px if quote == "USDC" else px / qt
    xg = {}
    for k, rp in enumerate(XG_REF[pid], 1):
        pe = {"P0": inputs / "P0" / "p0_events.parquet"}.get(rp, inputs / rp / "events.parquet")
        e2 = load_events(pe); r_feats, _ = RP.replay(e2, need, stable_is_token0=STABLE_IS_TOKEN0[rp]); del e2
        pq_ = pd.DataFrame(r_feats[:, 0], index=need).reindex(bprime)[0].to_numpy()
        pq_usdc = pq_ if QUOTE[rp] == "USDC" else pq_ / qtau
        xg[f"XG{k}"] = 1e4 * np.log(usdc_terms(fb.px.to_numpy(), qtau) / pq_usdc) / sig12
    log["xg_ref_pools"] = list(XG_REF[pid])
    # ---- actions, identity, calendar
    typed = np.isin(P.tx_type.to_numpy(), [2, 3, 4]); idc_pairs = [classify_pool(t, POOLS[pid]) for t in P.tx_to.fillna("").to_numpy()]
    routing = np.array([x for x, _ in idc_pairs], object); evid = np.array([y for _, y in idc_pairs], object)
    idc = PF.identity_class(routing, evid, P.tx_to.to_numpy(object)); to_l = P.tx_to.fillna("").str.lower().to_numpy(object); org = P.origin.str.lower().to_numpy(object)
    stable = P.stable_amt.to_numpy(float)
    qb = cx.q_before(ts) if quote == "USDT" else np.ones(len(P))
    usd = np.where(np.isfinite(qb), stable / qb, np.nan); log["size_missing_stale_usdcusdt"] = int((~np.isfinite(usd)).sum())
    hour = (ts % 86400) / 3600.0; dow = ((ts // 86400) + 3) % 7
    imp_mid = 0.5 * (fb.imp_buy_bp.to_numpy() + fb.imp_sell_bp.to_numpy())
    D = pd.DataFrame({
        "h": P.h.to_numpy(), "b": b, "ti": P.ti.to_numpy(), "ts": ts, "win": F1.window(ts), "origin": org, "idc": idc, "solver": idc == "SOLVER_FOR_SIGNED_ORDER",
        "i1": np.where(idc == "SHARED_CONTRACT_E1E2", "c:" + to_l, org), "dir": P.dir_buy_eth.to_numpy(np.int8), "usd": usd, "typed": typed, "tx_type": P.tx_type.to_numpy(),
        "bid_gwei": np.where(typed, P.max_prio.astype(float).to_numpy() / 1e9, np.nan), "bprime": bprime,
        "GAP": S["GAP"], "RS": S["RS"], "RM": S["RM"], "VOL": S["VOL"], "gap_bp": S["gap_bp"], "rv300": S["rv300"],
        "BF": np.log(lb.bf_primary.to_numpy(float) / 1e9), "BF_any": np.log(lb.bf_any.to_numpy(float) / 1e9), "bf_tier": lb.tier.fillna("NO_ANCHOR").to_numpy(object),
        "DEPTH1": np.log(fb.depth1_usd.to_numpy()), "IMP": np.log(imp_mid),
        "IMP_ASYM": (fb.imp_buy_bp.to_numpy() - fb.imp_sell_bp.to_numpy()) / (fb.imp_buy_bp.to_numpy() + fb.imp_sell_bp.to_numpy()),
        "HS1": np.sin(2 * np.pi * hour / 24), "HC1": np.cos(2 * np.pi * hour / 24), "HS2": np.sin(4 * np.pi * hour / 24), "HC2": np.cos(4 * np.pi * hour / 24), "WKND": (dow >= 5).astype(np.int8),
        "public": np.zeros(len(P), bool), "bprime_seen": np.full(len(P), -1, np.int64),
        **{f"{c}_seen": np.full(len(P), np.nan) for c in ("GAP", "RS", "RM", "VOL", "BF", "DEPTH1", "IMP", "IMP_ASYM")},
        "s0_gap": PF.gap_level(g0), "s0_mom": PF.mom_level(r60_0), "s0_vol": PF.right_inclusive(rv0, PF.VOL_EDGES),
        **xg, "n_pools": P.n_pools.to_numpy(np.int8), "other_swaps": P.other_swaps.to_numpy(np.int32), "pool_rank": P.pool_rank.to_numpy(np.int32), "n_swaps_pool": P.n_swaps_pool.to_numpy(np.int32),
        "selector": P.selector.to_numpy(object), "nonce": P.nonce.to_numpy(np.int64),
    })
    D.loc[~valid_anchor, ["GAP", "RS", "RM", "VOL", "BF", "BF_any", "DEPTH1", "IMP", "IMP_ASYM"]] = np.nan
    D.to_parquet(out / f"{pid}_frame.parquet", index=False)
    log["tier_counts_rows"] = D.groupby(["win", "bf_tier"]).size().unstack(fill_value=0).to_dict("index")
    log["runtime_s"] = round(time.time() - t_start, 1); log["frame_sha256"] = sha(out / f"{pid}_frame.parquet"); log["frame_rows"] = len(D)
    log["inputs_sha256"] = {p.name if p.parent == inputs else f"{p.parent.name}/{p.name}": sha(p) for p in [inputs / "headers.parquet", inputs / pid / "parents.parquet", inputs / pid / "events.parquet"]}
    (out / f"{pid}_FRAME_LOG.json").write_text(json.dumps(log, indent=1, default=str)); print(json.dumps({k: v for k, v in log.items() if k != "replay"}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main(*sys.argv[1:4])
