"""Retrieve the Ethereum inputs of the analysis frames through a JSON-RPC endpoint you supply.

NEW CODE. The released frames were not built with this script: they were built from an internal data
store assembled earlier by other tools. This script retrieves the same public on-chain fields and writes
them in the column layout that the frame builders read (see docs/REPRODUCTION.md). It has been tested
on synthetic RPC responses only; a full retrieval has not been run with it, and its output has not been
compared with the released frames.

Usage (endpoint from the environment; never put a key on the command line or in a file in this repo):
    export ETH_RPC_URL=https://...                 # an archive-capable endpoint (logs back to 2021)
    python retrieval/ethereum_rpc.py events  OUT --pool P1 [--from-block N] [--to-block 26093737]
    python retrieval/ethereum_rpc.py headers OUT [--from-block 18908895] [--to-block 26093737]
    python retrieval/ethereum_rpc.py txs     OUT --pool P1

Outputs (parquet; needs pyarrow):
    OUT/<PID>/events/<from>_<to>.parquet   Initialize / Mint / Burn / Swap of one pool, from its creation block
                                           columns ev, b, ti, li, h, tick_lower, tick_upper, amount,
                                           sqrt_price_x96, tick, liquidity, amount0, amount1 (big integers as
                                           decimal strings, as in the historical event tables)
    OUT/headers/<from>_<to>.parquet        b, hash, parent, ts, base_fee, gas_used, gas_limit, tx_count
    OUT/<PID>/txs.parquet                  one row per transaction with a Swap in the pool: h, b, ti, origin
                                           (tx.from), tx_to, selector, tx_type, nonce, gas_price, max_fee, max_prio
Each chunk file is written once and skipped on a rerun, so an interrupted retrieval can be resumed.
Removed logs (reorgs) are dropped. Missing blocks or transactions raise an error rather than being skipped.

Scale: the frame window has 7,184,843 blocks (18,908,895 to 26,093,737) and the pools have tens of millions of
events in total. Expect a long retrieval and provider rate limits; --chunk sets the blocks per eth_getLogs call.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

POOLS = {"P0": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640",    # USDC/WETH 0.05%
         "P1": "0x11b815efb8f581194ae79006d24e0d814b7697f6",    # WETH/USDT 0.05%
         "P2": "0xc7bbec68d12a0d1830360f8ec58fa599ba1b0e9b",    # WETH/USDT 0.01%
         "P3": "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8",    # USDC/WETH 0.30%
         "P4": "0x4e68ccd3e89f51c3074ca5072bbac773960dfa36"}    # WETH/USDT 0.30%
TOPICS = {"0x98636036cb66a9c19a37435efc1e90142190214e8abeb821bdba3f2990dd4c95": "Initialize",
          "0x7a53080ba414158be7ec69b987b5fb7d07dee101fe85488f0853ae16239d0bde": "Mint",
          "0x0c396cd989a39f4459b5fa1aed6a9a8dcdbc45908acfd67e028cd568da98982c": "Burn",
          "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67": "Swap"}
B_LO, B_HI = 18908895, 26093737          # first and last block of [2024-01-01, 2026-10-01) UTC
EV_COLS = ["ev", "b", "ti", "li", "h", "tick_lower", "tick_upper", "amount", "sqrt_price_x96", "tick", "liquidity", "amount0", "amount1"]
HDR_COLS = ["b", "hash", "parent", "ts", "base_fee", "gas_used", "gas_limit", "tx_count"]
TX_COLS = ["h", "b", "ti", "origin", "tx_to", "selector", "tx_type", "nonce", "gas_price", "max_fee", "max_prio"]


# ---------------------------------------------------------------- JSON-RPC
class Rpc:
    def __init__(self, url: str, retries: int = 6):
        if not url:
            raise SystemExit("set ETH_RPC_URL to your JSON-RPC endpoint")
        self.url, self.retries, self.n = url, retries, 0

    def batch(self, calls: list[tuple[str, list]]) -> list:
        body = json.dumps([{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]).encode()
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    out = json.loads(r.read())
                out = out if isinstance(out, list) else [out]
                err = [o["error"] for o in out if "error" in o]
                if err:
                    raise RuntimeError(f"RPC error: {err[0]}")
                self.n += len(calls)
                return [o["result"] for o in sorted(out, key=lambda o: o["id"])]
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)

    def call(self, method: str, params: list):
        return self.batch([(method, params)])[0]


# ---------------------------------------------------------------- ABI decoding (static types only)
def _words(data: str) -> list[int]:
    d = data[2:] if data.startswith("0x") else data
    return [int(d[i:i + 64], 16) for i in range(0, len(d), 64)]


def _signed(x: int, bits: int) -> int:
    x &= (1 << bits) - 1
    return x - (1 << bits) if x >> (bits - 1) else x


def decode_log(log: dict) -> dict:
    """One raw log -> one row in the historical event layout. Big integers as decimal strings, ticks as int."""
    ev = TOPICS[log["topics"][0]]; w = _words(log["data"]); t = log["topics"]
    row = dict.fromkeys(EV_COLS)
    row.update(ev=ev, b=int(log["blockNumber"], 16), ti=int(log["transactionIndex"], 16), li=int(log["logIndex"], 16),
               h=log["transactionHash"].lower())
    if ev == "Initialize":                       # data: sqrtPriceX96, tick
        row.update(sqrt_price_x96=str(w[0]), tick=_signed(w[1], 24))
    elif ev == "Mint":                           # topics: owner, tickLower, tickUpper; data: sender, amount, amount0, amount1
        row.update(tick_lower=_signed(int(t[2], 16), 24), tick_upper=_signed(int(t[3], 16), 24),
                   amount=str(w[1]), amount0=str(w[2]), amount1=str(w[3]))
    elif ev == "Burn":                           # topics: owner, tickLower, tickUpper; data: amount, amount0, amount1
        row.update(tick_lower=_signed(int(t[2], 16), 24), tick_upper=_signed(int(t[3], 16), 24),
                   amount=str(w[0]), amount0=str(w[1]), amount1=str(w[2]))
    else:                                        # Swap; data: amount0, amount1, sqrtPriceX96, liquidity, tick
        row.update(amount0=str(_signed(w[0], 256)), amount1=str(_signed(w[1], 256)), sqrt_price_x96=str(w[2]),
                   liquidity=str(w[3]), tick=_signed(w[4], 24))
    return row


def header_row(blk: dict) -> dict:
    hx = lambda k: int(blk[k], 16) if blk.get(k) is not None else None
    return {"b": hx("number"), "hash": blk["hash"].lower(), "parent": blk["parentHash"].lower(), "ts": hx("timestamp"),
            "base_fee": hx("baseFeePerGas"), "gas_used": hx("gasUsed"), "gas_limit": hx("gasLimit"), "tx_count": len(blk["transactions"])}


def tx_row(tx: dict) -> dict:
    hx = lambda k: int(tx[k], 16) if tx.get(k) is not None else None
    return {"h": tx["hash"].lower(), "b": hx("blockNumber"), "ti": hx("transactionIndex"), "origin": tx["from"].lower(),
            "tx_to": (tx.get("to") or "").lower() or None, "selector": (tx.get("input") or "0x")[:10].lower(),
            "tx_type": hx("type") or 0, "nonce": hx("nonce"), "gas_price": hx("gasPrice"),
            "max_fee": hx("maxFeePerGas"), "max_prio": hx("maxPriorityFeePerGas")}


# ---------------------------------------------------------------- writers
def write(rows: list[dict], cols: list[str], path: Path, big_ints: tuple[str, ...] = ()):
    import pyarrow as pa
    import pyarrow.parquet as pq
    arrays = {}
    for c in cols:
        v = [r[c] for r in rows]
        arrays[c] = pa.array([None if x is None else str(x) for x in v], pa.string()) if c in big_ints else pa.array(v)
    tmp = path.with_suffix(".part"); pq.write_table(pa.table(arrays), tmp, compression="zstd"); tmp.rename(path)


def ranges(lo: int, hi: int, step: int):
    for a in range(lo, hi + 1, step):
        yield a, min(a + step - 1, hi)


def cmd_events(rpc: Rpc, out: Path, pid: str, lo: int, hi: int, chunk: int):
    d = out / pid / "events"; d.mkdir(parents=True, exist_ok=True)
    for a, z in ranges(lo, hi, chunk):
        f = d / f"{a:09d}_{z:09d}.parquet"
        if f.exists():
            continue
        logs = rpc.call("eth_getLogs", [{"address": POOLS[pid], "fromBlock": hex(a), "toBlock": hex(z), "topics": [list(TOPICS)]}])
        rows = sorted((decode_log(x) for x in logs if not x.get("removed")), key=lambda r: (r["b"], r["ti"], r["li"]))
        write(rows, EV_COLS, f); print(f"{pid} {a}-{z}: {len(rows)} events", flush=True)


def cmd_headers(rpc: Rpc, out: Path, lo: int, hi: int, chunk: int):
    d = out / "headers"; d.mkdir(parents=True, exist_ok=True)
    for a, z in ranges(lo, hi, chunk):
        f = d / f"{a:09d}_{z:09d}.parquet"
        if f.exists():
            continue
        blks = rpc.batch([("eth_getBlockByNumber", [hex(b), False]) for b in range(a, z + 1)])
        if any(x is None for x in blks):
            raise RuntimeError(f"missing block in {a}-{z}")
        write([header_row(x) for x in blks], HDR_COLS, f, big_ints=()); print(f"headers {a}-{z}", flush=True)


def cmd_txs(rpc: Rpc, out: Path, pid: str, batch: int):
    import pyarrow.parquet as pq
    files = sorted((out / pid / "events").glob("*.parquet"))
    if not files:
        raise SystemExit(f"run `events` for {pid} first")
    hs = sorted({h for f in files for h, e in zip(*pq.read_table(f, columns=["h", "ev"]).to_pydict().values()) if e == "Swap"})
    f = out / pid / "txs.parquet"
    if f.exists():
        return
    rows = []
    for i in range(0, len(hs), batch):
        res = rpc.batch([("eth_getTransactionByHash", [h]) for h in hs[i:i + batch]])
        if any(x is None for x in res):
            raise RuntimeError("missing transaction")
        rows += [tx_row(x) for x in res]
        print(f"{pid} txs {i + len(res)}/{len(hs)}", flush=True)
    write(rows, TX_COLS, f, big_ints=("gas_price", "max_fee", "max_prio"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Retrieve pool events, block headers and swap transactions over JSON-RPC.")
    p.add_argument("what", choices=["events", "headers", "txs"]); p.add_argument("out", type=Path)
    p.add_argument("--pool", choices=sorted(POOLS)); p.add_argument("--from-block", type=int); p.add_argument("--to-block", type=int, default=B_HI)
    p.add_argument("--chunk", type=int, default=2000, help="blocks per eth_getLogs call / headers per batch")
    p.add_argument("--batch", type=int, default=100, help="transactions per batched request")
    a = p.parse_args(argv)
    rpc = Rpc(os.environ.get("ETH_RPC_URL", ""))
    if a.what in ("events", "txs") and not a.pool:
        p.error("--pool is required")
    if a.what == "events":
        # from pool creation: the replay needs every Mint / Burn since the pool was initialised
        cmd_events(rpc, a.out, a.pool, a.from_block if a.from_block is not None else 12369621, a.to_block, a.chunk)
    elif a.what == "headers":
        cmd_headers(rpc, a.out, a.from_block if a.from_block is not None else B_LO, a.to_block, min(a.chunk, 200))
    else:
        cmd_txs(rpc, a.out, a.pool, a.batch)
    print(f"{rpc.n} RPC calls", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
