#!/usr/bin/env python3
"""Stage 1b A-PREP, the data host: derive compact per-pool datasets for P1-P4 (read-only on the canonical lake and on the fullrange dataset).

Authorisation: #26 (research-lead decisions on draft e31081a): D-6 (zero-RPC import of the P1 / P3 / P4 increments, new manifested dataset),
A-PREP (derive event / parent / anchor datasets; no RPC; no canonical file modified). Nothing here computes an action-given-state statistic.

Outputs under OUT (a NEW directory; refuses to run if OUT/MANIFEST.json exists):
  headers.parquet            every fullrange block: b, hash, parent, ts (exact header time), base_fee, gas_used, gas_limit, tx_count   (hex strings; ints)
  <PID>/events.parquet       Initialize / Mint / Burn / Swap from pool creation to block 26,093,737 (replay fields + swap amounts), deduplicated on (hash, log_index)
  <PID>/parents.parquet      Stage 0 unit: one row per parent transaction x pool = the transaction's FIRST Swap in the pool, with the fullrange transaction fields
  <PID>/checks.json          import / overlap / join checks
  p0_swap_keys.parquet       P0 Swap (hash, b, ti, li) keys only (cross-pool dependence descriptors; P0 is the development pool, not sealed)
  MANIFEST.json              SHA-256, rows, schema of every output; source hashes; script hash; seal guard
Timestamps always come from the fullrange block headers; the event tables' own timestamps are defective and are never read.

python derive_inputs.py OUT SEAL_DIR IMPORT_STAGING_DIR
"""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import duckdb

SEALED_SHA = "648874dd2ae0e23edeba86410d47043a1a80444812489a93b78eef7d17f82203"
L = "lake/uniswap_v3"
D = "lake/ethereum_blocks"
POOLS = {"P0": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640", "P1": "0x11b815efb8f581194ae79006d24e0d814b7697f6", "P2": "0xc7bbec68d12a0d1830360f8ec58fa599ba1b0e9b",
         "P3": "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8", "P4": "0x4e68ccd3e89f51c3074ca5072bbac773960dfa36"}
STABLE_IS_TOKEN0 = {"P1": False, "P2": False, "P3": True, "P4": False}            # P1 / P2 / P4: WETH / USDT; P3: USDC / WETH
IMPORT_POOLS = ("P1", "P3", "P4")                                                   # D-6
B_LO, B_HI = 18908895, 26093737                                                      # first / last canonical block of [2024-01-01, 2026-10-01) UTC
T0, T1 = 1704067200, 1790812800


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main(out, seal_dir, staging):
    out = Path(out); staging = Path(staging)
    assert not (out / "MANIFEST.json").exists(), "OUT already holds a manifest: refusing to overwrite a derived dataset"
    assert hashlib.sha256((Path(seal_dir) / "sealed_pools.txt").read_bytes()).hexdigest() == SEALED_SHA, "seal list hash mismatch"
    spec = importlib.util.spec_from_file_location("seal", str(Path(seal_dir) / "seal.py")); seal = importlib.util.module_from_spec(spec); spec.loader.exec_module(seal)
    atlas = seal.atlas_only(list(POOLS.values())); assert atlas == list(POOLS.values()) and not (set(atlas) & seal.SEALED)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"; tmp.mkdir(exist_ok=True)
    c = duckdb.connect(); c.execute(f"SET threads=8; SET memory_limit='22GB'; SET preserve_insertion_order=false; SET temp_directory='{tmp}'")
    c.execute("CREATE MACRO hx(b) AS '0x' || lower(hex(b))")
    T = {}; log = {}

    def step(name, sql, params=None):
        t = time.time(); c.execute(sql, params or []); T[name] = round(time.time() - t, 1); print(name, T[name], flush=True)

    # ---- 1. headers (exact) -----------------------------------------------------------------
    step("headers", f"""COPY (SELECT number::BIGINT b, hx(hash) hash, hx(parent_hash) parent, timestamp::BIGINT ts, base_fee_per_gas::BIGINT base_fee, gas_used::BIGINT gas_used,
        gas_limit::BIGINT gas_limit, tx_count::INTEGER tx_count FROM read_parquet('{D}/blocks/*.parquet') ORDER BY number) TO '{out}/headers.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    n, lo, hi, nd, tmin, tmax = c.execute(f"SELECT count(*), min(b), max(b), count(DISTINCT b), min(ts), max(ts) FROM read_parquet('{out}/headers.parquet')").fetchone()
    assert (n, lo, hi, nd) == (7184843, B_LO, B_HI, 7184843) and hi - lo + 1 == n and T0 <= tmin and tmax < T1, (n, lo, hi, nd, tmin, tmax)
    log["headers"] = dict(rows=n, b_min=lo, b_max=hi, ts_min=tmin, ts_max=tmax)
    c.execute(f"CREATE TABLE blk AS SELECT b, ts FROM read_parquet('{out}/headers.parquet')")

    # ---- 2. events per pool: lake (+ the D-6 import for P1 / P3 / P4), deduplicated on (hash, log_index) --------------------------------
    J = "json_extract_string(decoded_json, '$.{}')"
    lake_events = f"{L}/raw/pool_events/event=*/year=*/month=*/*.parquet"
    c.execute("CREATE TABLE inc AS SELECT * FROM read_parquet(?)", [str(staging / "incr_p1p3p4.parquet")])
    log["import_rows_loaded"] = c.execute("SELECT count(*) FROM inc").fetchone()[0]
    for pid in ("P1", "P2", "P3", "P4"):
        addr = POOLS[pid]; od = out / pid; od.mkdir(exist_ok=True)
        step(f"{pid}_lake", f"""CREATE OR REPLACE TABLE lk AS SELECT event ev, block_number::BIGINT b, transaction_index::BIGINT ti, log_index::BIGINT li, lower(transaction_hash) h,
              {J.format('tickLower')}::BIGINT tick_lower, {J.format('tickUpper')}::BIGINT tick_upper, {J.format('amount')} amount, {J.format('sqrtPriceX96')} sqrt_price_x96,
              {J.format('tick')}::BIGINT tick, {J.format('liquidity')} liquidity, {J.format('amount0')} amount0, {J.format('amount1')} amount1, 0 pref, 'lake' src
            FROM read_parquet('{lake_events}', hive_partitioning=true, union_by_name=true)
            WHERE lower(pool_address) = '{addr}' AND event IN ('Initialize','Mint','Burn','Swap') AND block_number <= {B_HI}""")
        if pid in IMPORT_POOLS:
            step(f"{pid}_incr", f"""CREATE OR REPLACE TABLE ic AS SELECT CASE type WHEN 'swap' THEN 'Swap' WHEN 'mint' THEN 'Mint' ELSE 'Burn' END ev, block::BIGINT b, tx_index::BIGINT ti,
                  log_index::BIGINT li, lower(tx_hash) h, try_cast(nullif(tickLower,'') AS BIGINT) tick_lower, try_cast(nullif(tickUpper,'') AS BIGINT) tick_upper,
                  nullif(liquidity_delta,'') amount, nullif(sqrtP,'') sqrt_price_x96, try_cast(nullif(tick,'') AS BIGINT) tick, nullif(swap_liquidity,'') liquidity,
                  nullif(amount0,'') amount0, nullif(amount1,'') amount1, 1 pref, 'incr' src
                FROM inc WHERE pool = '{pid}' AND removed = '0' AND block::BIGINT <= {B_HI}""")
            # overlap agreement (lake vs increments on the same (hash, log_index)): every compared field
            ov = c.execute("""SELECT count(*) n, sum(CASE WHEN l.ev = i.ev AND l.b = i.b AND l.ti = i.ti AND l.tick IS NOT DISTINCT FROM i.tick
                    AND l.sqrt_price_x96 IS NOT DISTINCT FROM i.sqrt_price_x96 AND l.liquidity IS NOT DISTINCT FROM i.liquidity AND l.amount IS NOT DISTINCT FROM i.amount
                    AND l.amount0 IS NOT DISTINCT FROM i.amount0 AND l.amount1 IS NOT DISTINCT FROM i.amount1
                    AND l.tick_lower IS NOT DISTINCT FROM i.tick_lower AND l.tick_upper IS NOT DISTINCT FROM i.tick_upper THEN 1 ELSE 0 END) n_equal
                FROM lk l JOIN ic i ON l.h = i.h AND l.li = i.li""").fetchone()
            ev_sql = "SELECT * FROM lk UNION ALL SELECT * FROM ic"
            ic_stats = c.execute("SELECT count(*), min(b), max(b) FROM ic").fetchone()
        else:
            ov, ev_sql, ic_stats = (0, 0), "SELECT * FROM lk", None
        step(f"{pid}_events", f"""COPY (SELECT ev, b, ti, li, h, tick_lower, tick_upper, amount, sqrt_price_x96, tick, liquidity, amount0, amount1, src FROM
                (SELECT *, row_number() OVER (PARTITION BY h, li ORDER BY pref) rk FROM ({ev_sql})) WHERE rk = 1 ORDER BY b, ti, li)
              TO '{od}/events.parquet' (FORMAT parquet, COMPRESSION zstd)""")
        c.execute(f"CREATE OR REPLACE TABLE ev AS SELECT * FROM read_parquet('{od}/events.parquet')")
        ck = dict(overlap_rows=ov[0], overlap_rows_equal_all_fields=int(ov[1] or 0), incr_rows=ic_stats[0] if ic_stats else 0,
                  incr_block_range=[ic_stats[1], ic_stats[2]] if ic_stats else None)
        ck["raw_rows"] = c.execute("SELECT (SELECT count(*) FROM lk)" + (" + (SELECT count(*) FROM ic)" if ic_stats else "")).fetchone()[0]
        ck["events_dedup"] = c.execute("SELECT count(*) FROM ev").fetchone()[0]
        ck["by_event_src"] = {f"{a}/{b}": n for a, b, n in c.execute("SELECT ev, src, count(*) FROM ev GROUP BY 1, 2 ORDER BY 1, 2").fetchall()}
        ck["keys_with_conflicting_block_or_index"] = c.execute("SELECT count(*) FROM (SELECT h, li FROM (SELECT h, li, b, ti FROM lk UNION ALL SELECT h, li, b, ti FROM ic) GROUP BY 1, 2 HAVING count(DISTINCT (b, ti)) > 1)" if ic_stats else
                                                                "SELECT count(*) FROM (SELECT h, li FROM lk GROUP BY 1, 2 HAVING count(DISTINCT (b, ti)) > 1)").fetchone()[0]
        ck["swaps_in_window"] = c.execute(f"SELECT count(*) FROM ev WHERE ev = 'Swap' AND b >= {B_LO}").fetchone()[0]
        ck["swap_months_utc"] = {m: n for m, n in c.execute("""SELECT strftime(make_timestamp(blk.ts * 1000000), '%Y-%m') m, count(*) FROM ev JOIN blk USING (b) WHERE ev.ev = 'Swap' GROUP BY 1 ORDER BY 1""").fetchall()}
        (od / "checks.json").write_text(json.dumps(ck, indent=1)); log[pid] = ck
        c.execute("DROP TABLE lk"); c.execute("DROP TABLE IF EXISTS ic")

    # ---- 3. P0 Swap keys (dependence descriptors only) -------------------------------------------
    step("p0_keys", f"""COPY (SELECT h, b, ti, li FROM (SELECT lower(transaction_hash) h, block_number::BIGINT b, transaction_index::BIGINT ti, log_index::BIGINT li
              FROM read_parquet('{lake_events}', hive_partitioning=true, union_by_name=true) WHERE lower(pool_address) = '{POOLS["P0"]}' AND event = 'Swap' AND block_number BETWEEN {B_LO} AND {B_HI}
            UNION SELECT lower(transaction_hash), block_number::BIGINT, transaction_index::BIGINT, log_index::BIGINT
              FROM read_parquet('{L}/derived/target_pool_swaps_rpc_v1/**/*.parquet') WHERE lower(pool_address) = '{POOLS["P0"]}' AND block_number BETWEEN {B_LO} AND {B_HI}) ORDER BY b, ti, li)
        TO '{out}/p0_swap_keys.parquet' (FORMAT parquet, COMPRESSION zstd)""")

    # ---- 4. transaction fields for every parent (one scan of the fullrange transactions) ---------------------
    c.execute("CREATE TABLE sw (pid VARCHAR, h VARCHAR, b BIGINT, ti BIGINT, li BIGINT, amount0 VARCHAR, amount1 VARCHAR)")
    for pid in ("P1", "P2", "P3", "P4"):
        c.execute(f"INSERT INTO sw SELECT '{pid}', h, b, ti, li, amount0, amount1 FROM read_parquet('{out}/{pid}/events.parquet') WHERE ev = 'Swap' AND b BETWEEN {B_LO} AND {B_HI}")
    c.execute(f"CREATE TABLE sw0 AS SELECT 'P0' pid, h, b, ti, li FROM read_parquet('{out}/p0_swap_keys.parquet')")
    c.execute("CREATE TABLE need AS SELECT DISTINCT b, ti FROM sw")
    step("tx_join", f"""CREATE TABLE ptx AS SELECT t.block_number::BIGINT b, t.tx_index::BIGINT ti, hx(t.hash) th, hx(t."from") origin, hx(t."to") tx_to, hx(t.selector) selector,
          t.type::INTEGER tx_type, t.nonce::BIGINT nonce, t.gas_price::HUGEINT gas_price, t.max_fee_per_gas::HUGEINT max_fee, t.max_priority_fee_per_gas::HUGEINT max_prio
        FROM read_parquet('{D}/transactions/*.parquet') t SEMI JOIN need n ON t.block_number = n.b AND t.tx_index = n.ti""")
    log["ptx_rows"] = c.execute("SELECT count(*) FROM ptx").fetchone()[0]
    assert log["ptx_rows"] == c.execute("SELECT count(*) FROM need").fetchone()[0], "a needed (block, index) is missing from the fullrange transactions"

    # ---- 5. parents: first Swap per pool x transaction, with cross-pool descriptors ---------------------------------
    c.execute("CREATE TABLE allsw AS SELECT pid, h, b, ti, li FROM sw UNION ALL SELECT pid, h, b, ti, li FROM sw0")
    c.execute("""CREATE TABLE xp AS SELECT pid, h, b, ti, li, count(*) OVER (PARTITION BY h) n_swaps_all, count(DISTINCT pid) OVER (PARTITION BY h) n_pools,
        row_number() OVER (PARTITION BY h ORDER BY b, ti, li) rank_all FROM allsw""")
    for pid in ("P1", "P2", "P3", "P4"):
        od = out / pid; s0 = STABLE_IS_TOKEN0[pid]
        eth, stb = ("amount1", "amount0") if s0 else ("amount0", "amount1")
        step(f"{pid}_parents", f"""COPY (
          WITH f AS (SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY h ORDER BY b, ti, li) rk, count(*) OVER (PARTITION BY h) n_swaps_pool FROM sw WHERE pid = '{pid}') WHERE rk = 1),
               x AS (SELECT h, min(rank_all) first_rank_all, any_value(n_pools) n_pools, any_value(n_swaps_all) n_swaps_all FROM xp WHERE pid = '{pid}' GROUP BY h)
          SELECT f.h, f.b, f.ti, f.li, blk.ts, p.origin, p.tx_to, p.selector, p.tx_type, p.nonce, p.gas_price, p.max_fee, p.max_prio, (p.th = f.h) hash_ok,
                 ({eth}::HUGEINT < 0)::TINYINT dir_buy_eth, abs({stb}::HUGEINT)::DOUBLE / 1e6 stable_amt, abs({eth}::HUGEINT)::DOUBLE / 1e18 eth_amt,
                 f.n_swaps_pool, x.n_pools, x.n_swaps_all - f.n_swaps_pool other_swaps , x.first_rank_all pool_rank
          FROM f JOIN blk ON blk.b = f.b JOIN ptx p ON p.b = f.b AND p.ti = f.ti JOIN x ON x.h = f.h ORDER BY f.b, f.ti)
          TO '{od}/parents.parquet' (FORMAT parquet, COMPRESSION zstd)""")
        r = c.execute(f"""SELECT count(*), sum(hash_ok::INT), sum((origin IS NULL)::INT), sum((tx_to IS NULL)::INT), count(DISTINCT origin), min(ts), max(ts), sum((n_pools > 1)::INT)
                          FROM read_parquet('{od}/parents.parquet')""").fetchone()
        nsw = c.execute(f"SELECT count(DISTINCT h) FROM sw WHERE pid = '{pid}'").fetchone()[0]
        ck = json.loads((od / "checks.json").read_text())
        ck["parents"] = dict(swap_parent_tx=nsw, rows=r[0], hash_matches=r[1], origin_null=r[2], to_null_contract_creation=r[3], distinct_origins=r[4], ts_min=r[5], ts_max=r[6], multi_pool_rows=r[7],
                             dir_buy_share=c.execute(f"SELECT avg(dir_buy_eth) FROM read_parquet('{od}/parents.parquet')").fetchone()[0])
        assert r[0] == nsw == r[1], (pid, r, nsw)
        (od / "checks.json").write_text(json.dumps(ck, indent=1)); log[pid] = ck

    # ---- 6. manifest -----------------------------------------------------------------------------------------------
    man = dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script_sha256=sha(__file__), sealed_list_sha256=SEALED_SHA, atlas_pools=POOLS, stable_is_token0=STABLE_IS_TOKEN0,
               fullrange_manifest_sha256=sha(f"{D}/MANIFEST.json"), fullrange_validation_sha256=sha(f"{D}/validation.json"),
               import_staging={p.name: sha(p) for p in sorted(staging.glob("incr_p1p3p4.*"))}, window=dict(b_lo=B_LO, b_hi=B_HI, t0=T0, t1=T1), timings_s=T, log=log, files={})
    for p in sorted(out.rglob("*")):
        if p.is_file() and "_tmp" not in p.parts and p.name != "MANIFEST.json":
            rows = c.execute(f"SELECT count(*) FROM read_parquet('{p}')").fetchone()[0] if p.suffix == ".parquet" else None
            cols = [x[0] + ":" + x[1] for x in c.execute(f"DESCRIBE SELECT * FROM read_parquet('{p}')").fetchall()] if p.suffix == ".parquet" else None
            man["files"][str(p.relative_to(out))] = dict(bytes=p.stat().st_size, sha256=sha(p), rows=rows, columns=cols)
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1, default=str))
    c.close()
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({k: v for k, v in man.items() if k not in ("log", "files")}, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:4])
