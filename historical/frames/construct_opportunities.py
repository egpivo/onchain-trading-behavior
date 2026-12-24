"""N0 sections 2-3 and 6: block-start opportunity states over the verified actual-block universe, first target-pool transaction per block, opportunity types and multi-block episodes.
Requires inputs/n0/blocks.npz with every universe block exact (audit_opportunity_coverage --fetch, validation passed). Outputs inputs/n0/states.pkl (one row per in-period block), episodes.pkl, txs.pkl.
python -m realdata.n0.construct_opportunities"""
from __future__ import annotations
import glob, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from realdata.atlas import reference as REF
from realdata.atlas.a1.build_a1_panel import rv300
from realdata.n0 import config as C

ATLAS = Path("inputs") / "atlas"; OUT = Path("inputs") / "n0"
MAG_EDGES = np.array(C.GAP_EDGES[1:], float)                                     # (5,10] (10,20] (20,40] >40 -> 0..3


def asof_age(sec, val, t, max_age):
    """last observation strictly before t (sec < t) and at most max_age s old; returns value (NaN if invalid) and age"""
    ix = np.searchsorted(sec, t, side="left") - 1; ok = ix >= 0; ixc = np.maximum(ix, 0); age = np.where(ok, t - sec[ixc], 10 ** 9); ok &= age <= max_age
    out = np.full(len(t), np.nan); out[ok] = val[ixc[ok]]; return out, age


def gap_mag_bin(g):
    return np.searchsorted(MAG_EDGES, np.abs(g), side="left").clip(0, 3)


def momentum_code(g, r60, near=C.RET_NEAR_ZERO_BP):
    """0 AGREE, 1 CONFLICT, 2 NEAR, 3 MISSING; closing side = -sign(g) (pool cheap g < 0 -> buy ETH, +1)"""
    close = -np.sign(g); out = np.full(len(g), 3, np.int8); fin = np.isfinite(r60); big = fin & (np.abs(np.nan_to_num(r60)) > near)
    out[fin & ~big] = 2; out[big & (np.sign(np.nan_to_num(r60)) == close)] = 0; out[big & (np.sign(np.nan_to_num(r60)) != close)] = 1; return out


def ret_code(r60, near=C.RET_NEAR_ZERO_BP):
    r = np.nan_to_num(r60); return np.where(~np.isfinite(r60), 3, np.where(r < -near, 0, np.where(r > near, 2, 1))).astype(np.int8)


def episodes(valid, elig, sign, traded):
    """episode id per block (-1 outside eligible blocks), per frozen config.EPISODE. Block j continues j-1 iff j-1 was valid, eligible, untraded and j is valid, eligible, same sign."""
    e = valid & elig; cont = np.zeros(len(e), bool); cont[1:] = e[1:] & e[:-1] & ~traded[:-1] & (sign[1:] == sign[:-1])
    start = e & ~cont; eid = np.cumsum(start) - 1; return np.where(e, eid, -1), start


def episode_table(eid, valid, traded):
    """one row per episode: start index, length, end type (TRADED / STATE_CHANGED / UNKNOWN / PERIOD_END), offset of the traded block"""
    m = eid >= 0; ids = eid[m]; pos = np.where(m)[0]
    first = pos[np.r_[True, ids[1:] != ids[:-1]]]; last = pos[np.r_[ids[1:] != ids[:-1], True]]
    end = np.where(traded[last], 0, np.where(last + 1 >= len(valid), 3, np.where(~valid[np.minimum(last + 1, len(valid) - 1)], 2, 1)))
    return pd.DataFrame({"first_i": first, "last_i": last, "length": last - first + 1, "end": pd.Categorical.from_codes(end, ["TRADED", "STATE_CHANGED", "UNKNOWN", "PERIOD_END"]), "traded_offset": np.where(end == 0, last - first, -1)})


def load_tx():
    fs = sorted(glob.glob(str(ATLAS / "extract" / "chunk_*.csv.gz")))
    return pd.concat([pd.read_csv(f, usecols=["h", "b", "ti", "from", "tx_index_rpc", "block_rpc", "block_ts"], dtype={"from": str}) for f in fs], ignore_index=True)


def build():
    t0 = time.time(); Z = np.load(OUT / "blocks.npz"); B, TS = Z["b"], Z["t"]
    if (TS < 0).any(): raise RuntimeError("universe has blocks without exact timestamps: run the audit with --fetch first")
    sw = pd.read_csv(ATLAS / "target_swaps.csv.gz", usecols=["b", "ti", "li", "h", "a0", "a1", "sp"], dtype={"a0": float, "a1": float, "sp": float, "h": str}).sort_values(["b", "li"]).reset_index(drop=True)
    sw["mid"] = 1e12 / (sw.sp.to_numpy() / 2.0 ** 96) ** 2; sw["side"] = np.where(sw.a1 < 0, 1, -1); sw["usdc"] = np.abs(sw.a0) / 1e6
    tx = load_tx(); tx["from"] = tx["from"].str.lower()
    # ordering checks: lake vs RPC tx index and block, Swap logs monotone in tx index within a block
    fsw = sw.groupby("h", sort=False).head(1)[["h", "b", "ti", "li", "side", "usdc"]].merge(tx[["h", "tx_index_rpc", "block_rpc", "from"]], on="h", how="left")
    inb = fsw.b >= B[0]; f = fsw[inb]
    s2 = sw[sw.b >= B[0]]
    mono = ((s2.b.to_numpy()[1:] != s2.b.to_numpy()[:-1]) | (np.diff(s2.ti.to_numpy()) >= 0)).all()
    order = {"target_txs": int(len(f)), "missing_rpc_envelope": int(f.tx_index_rpc.isna().sum()), "ti_mismatch": int((f.ti != f.tx_index_rpc).sum()), "block_mismatch": int((f.b != f.block_rpc).sum()), "missing_from": int(f["from"].isna().sum()), "swap_logs_monotone_in_tx_index": bool(mono)}
    # block-end pool price for every target-active block (last Swap of the block, any period incl. the 14 pre-period days)
    last = sw.groupby("b", sort=True).tail(1); tb = last.b.to_numpy(np.int64); tmid = last.mid.to_numpy()
    j = np.searchsorted(tb, B, side="left") - 1; pool_ok = j >= 0; pool = np.where(pool_ok, tmid[np.maximum(j, 0)], np.nan); last_b = np.where(pool_ok, tb[np.maximum(j, 0)], -1)
    li = np.searchsorted(B, last_b); in_u = (last_b >= B[0]); last_t = np.where(in_u, TS[np.clip(li, 0, len(B) - 1)], -1)
    stale = np.where(in_u, TS - last_t, np.nan)                                                  # last swap before the universe (pre-period): no exact header, staleness NaN
    # reference strictly before t_b
    es, ec = REF.load("ETHUSDT"); qs, qc = REF.load("USDCUSDT"); e0, eage = asof_age(es, ec, TS, C.ETH_STALE_S); q0, qage = asof_age(qs, qc, TS, C.Q_STALE_S); e60, _ = asof_age(es, ec, TS - 60, C.ETH_STALE_S)
    ref = e0 / q0; valid = np.isfinite(ref) & np.isfinite(pool); g = 1e4 * np.log(pool / ref); r60 = 1e4 * np.log(e0 / e60); rv = rv300(TS)
    elig = valid & (np.abs(np.nan_to_num(g)) > C.GAP_THRESHOLD_BP); sign = np.where(np.nan_to_num(g) > 0, 1, -1).astype(np.int8)
    # first target-pool tx per block (smallest RPC tx index)
    ft = f.sort_values(["b", "tx_index_rpc"]); ntx = ft.groupby("b").size(); dup = ft.duplicated(["b", "tx_index_rpc"]).any()
    first = ft.groupby("b").head(1).set_index("b"); traded = np.isin(B, first.index.to_numpy())
    fi = first.reindex(B)
    st = pd.DataFrame({"b": B, "ts": TS, "tclass": Z["cls"], "valid": valid, "pool_ok": pool_ok, "pool": pool, "ref": ref, "g": g, "elig": elig, "sign": sign, "mag": gap_mag_bin(np.nan_to_num(g)).astype(np.int8),
                       "r60": r60, "rv300": rv, "basis_bp": 1e4 * np.log(q0), "eth_age": eage, "q_age": qage, "pool_stale_s": stale, "last_swap_b": last_b, "traded": traded,
                       "first_h": fi.h.to_numpy(), "first_from": fi["from"].to_numpy(), "first_side": fi.side.to_numpy(), "first_usdc": fi.usdc.to_numpy(), "first_txi": fi.tx_index_rpc.to_numpy(), "n_target_tx": ntx.reindex(B).fillna(0).to_numpy(int)})
    st["n_subsequent"] = np.maximum(st.n_target_tx - 1, 0); st["closing"] = st.traded & (st.first_side * st.g < 0); st["dust"] = st.traded & (st.first_usdc < 0.01)
    st["mom"] = momentum_code(np.nan_to_num(st.g.to_numpy()), st.r60.to_numpy()); st["ret"] = ret_code(st.r60.to_numpy()); st["type8"] = ((st.sign.to_numpy() > 0).astype(int) * 4 + st.mag.to_numpy()).astype(np.int8)
    ve = np.nanquantile(st.rv300[st.valid], [1 / 3, 2 / 3]); st["vol"] = np.where(np.isfinite(st.rv300), np.searchsorted(ve, st.rv300.to_numpy()), 3).astype(np.int8); st["tod"] = ((st.ts // 3600) % 24 // 6).astype(np.int8)
    st["month"] = pd.to_datetime(st.ts, unit="s", utc=True).dt.strftime("%Y-%m"); st["day"] = (st.ts // 86400).astype(np.int32)
    g_next = np.r_[st.g.to_numpy()[1:], np.nan]; v_next = np.r_[st.valid.to_numpy()[1:], False]; s_next = np.r_[st.sign.to_numpy()[1:], 0]
    st["next_valid"] = v_next; st["next_gone"] = v_next & ((np.abs(np.nan_to_num(g_next)) <= C.GAP_THRESHOLD_BP) | (s_next != st.sign.to_numpy()))
    inper = (st.ts >= C.T0) & (st.ts < C.T1); st = st[inper].reset_index(drop=True)
    eid, _ = episodes(st.valid.to_numpy(), st.elig.to_numpy(), st.sign.to_numpy(), st.traded.to_numpy()); st["episode"] = eid; ep = episode_table(eid, st.valid.to_numpy(), st.traded.to_numpy())
    meta = {"ordering": order, "duplicate_tx_index_in_block": bool(dup), "vol_edges_bp": [float(x) for x in ve], "pool_price_reconstructible_blocks": int(st.pool_ok.sum()), "blocks": int(len(st)), "runtime_s": round(time.time() - t0, 1)}
    return st, ep, meta


def main():
    st, ep, meta = build(); st.to_pickle(OUT / "states.pkl"); ep.to_pickle(OUT / "episodes.pkl"); (OUT / "construct_meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
