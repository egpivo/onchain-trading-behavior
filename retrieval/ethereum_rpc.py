"""Retrieve the Ethereum inputs of the analysis frames through a JSON-RPC endpoint you supply.

NEW CODE. The released frames were not built with this script: they were built from an internal data
store assembled earlier by other tools. This script retrieves the same public on-chain fields. It has been
tested on synthetic RPC responses only; a full retrieval has not been run with it, and its output has not
been compared with the released frames. docs/REPRODUCTION.md lists the conversion still needed between
its output and the inputs of the historical frame builders.

Usage (endpoint from the environment; never put a key on the command line or in a file in this repo):
    export ETH_RPC_URL=https://...                 # an archive-capable Ethereum mainnet endpoint
    python retrieval/ethereum_rpc.py events  OUT --pool P1 [--from-block N] [--to-block 26093737]
    python retrieval/ethereum_rpc.py headers OUT [--from-block 18908895] [--to-block 26093737]
    python retrieval/ethereum_rpc.py txs     OUT --pool P1 [--rebuild]

Outputs (parquet with fixed schemas, written even when a chunk is empty; needs pyarrow):
    OUT/<PID>/events/<from>_<to>.parquet   Initialize / Mint / Burn / Swap of one pool, by block range:
                                           ev, b, ti, li, h, tick_lower, tick_upper, amount, sqrt_price_x96,
                                           tick, liquidity, amount0, amount1 (big integers as decimal strings)
    OUT/headers/<from>_<to>.parquet        b, hash, parent, ts, base_fee, gas_used, gas_limit, tx_count
    OUT/<PID>/txs.parquet                  one row per transaction with a Swap in the pool: h, b, ti, origin
                                           (tx.from), tx_to, selector, tx_type, nonce, gas_price, max_fee, max_prio
    OUT/<PID>/txs.sources.json             the event chunks (name, SHA-256) txs.parquet was built from

Checks: the endpoint must report chain id 1; every batched response must carry exactly the request ids;
every block and transaction returned must be the one requested; a new event chunk may not overlap an
existing one; the events may not repeat a (transaction hash, log index) key; txs.parquet is refused when
the event chunks it was built from have changed (rerun with --rebuild). Each chunk file is written once
and skipped on a rerun, so an interrupted retrieval can be resumed. Removed logs (reorgs) are dropped.

Scale: the frame window has 7,184,843 blocks (18,908,895 to 26,093,737) and the pools have tens of millions of
events in total. Expect a long retrieval and provider rate limits; --chunk sets the blocks per eth_getLogs call.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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
CHAIN_ID = 1
V3_FACTORY_BLOCK = 12369621              # Uniswap v3 factory deployment; every pool was created later
B_LO, B_HI = 18908895, 26093737          # first and last block of [2024-01-01, 2026-10-01) UTC
CHUNK_RE = re.compile(r"^(\d{9})_(\d{9})\.parquet$")


def schemas():
    import pyarrow as pa
    s, i64 = pa.string(), pa.int64()
    ev = pa.schema([("ev", s), ("b", i64), ("ti", i64), ("li", i64), ("h", s), ("tick_lower", i64), ("tick_upper", i64),
                    ("amount", s), ("sqrt_price_x96", s), ("tick", i64), ("liquidity", s), ("amount0", s), ("amount1", s)])
    hdr = pa.schema([("b", i64), ("hash", s), ("parent", s), ("ts", i64), ("base_fee", i64), ("gas_used", i64),
                     ("gas_limit", i64), ("tx_count", i64)])
    tx = pa.schema([("h", s), ("b", i64), ("ti", i64), ("origin", s), ("tx_to", s), ("selector", s), ("tx_type", i64),
                    ("nonce", i64), ("gas_price", s), ("max_fee", s), ("max_prio", s)])   # wei amounts as decimal strings
    return {"events": ev, "headers": hdr, "txs": tx}


# ---------------------------------------------------------------- JSON-RPC
class Rpc:
    def __init__(self, url: str, retries: int = 6, post=None):
        if not url:
            raise SystemExit("set ETH_RPC_URL to your JSON-RPC endpoint")
        self.url, self.retries, self.n = url, retries, 0
        self._post = post or self._http

    def _http(self, body: bytes):
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())

    def batch(self, calls: list[tuple[str, list]]) -> list:
        """Results in request order. Raises unless the response ids are exactly the request ids, once each."""
        body = json.dumps([{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]).encode()
        for attempt in range(self.retries):
            try:
                out = self._post(body)
                break
            except (OSError, ValueError):
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        out = out if isinstance(out, list) else [out]
        err = [o["error"] for o in out if isinstance(o, dict) and "error" in o]
        if err:
            raise RuntimeError(f"RPC error: {err[0]}")
        ids = [o.get("id") for o in out]
        if sorted(ids, key=str) != list(range(len(calls))) or len(set(ids)) != len(ids):
            raise RuntimeError(f"RPC response ids do not match the request: expected 0..{len(calls) - 1}, got {sorted(ids, key=str)[:10]}")
        self.n += len(calls)
        res = {o["id"]: o.get("result") for o in out}
        return [res[i] for i in range(len(calls))]

    def call(self, method: str, params: list):
        return self.batch([(method, params)])[0]


def check_chain(rpc: Rpc):
    cid = int(rpc.call("eth_chainId", []), 16)
    if cid != CHAIN_ID:
        raise SystemExit(f"endpoint reports chain id {cid}; Ethereum mainnet (1) is required")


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
    row = dict.fromkeys(schemas()["events"].names)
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
    wei = lambda k: str(hx(k)) if tx.get(k) is not None else None
    return {"h": tx["hash"].lower(), "b": hx("blockNumber"), "ti": hx("transactionIndex"), "origin": tx["from"].lower(),
            "tx_to": (tx.get("to") or "").lower() or None, "selector": (tx.get("input") or "0x")[:10].lower(),
            "tx_type": hx("type") or 0, "nonce": hx("nonce"), "gas_price": wei("gasPrice"),
            "max_fee": wei("maxFeePerGas"), "max_prio": wei("maxPriorityFeePerGas")}


# ---------------------------------------------------------------- writers and chunk bookkeeping
def write(rows: list[dict], kind: str, path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    sch = schemas()[kind]
    t = pa.Table.from_pylist(rows, schema=sch) if rows else sch.empty_table()
    tmp = path.with_name(path.name + ".part"); pq.write_table(t, tmp, compression="zstd"); tmp.rename(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def chunks(d: Path) -> list[tuple[int, int, Path]]:
    out = []
    for f in sorted(d.glob("*.parquet")):
        m = CHUNK_RE.match(f.name)
        if not m:
            raise SystemExit(f"unexpected file in {d}: {f.name}")
        out.append((int(m[1]), int(m[2]), f))
    return out


def check_no_overlap(existing: list[tuple[int, int, Path]], a: int, z: int):
    for lo, hi, f in existing:
        if not (z < lo or a > hi) and (lo, hi) != (a, z):
            raise SystemExit(f"block range {a}-{z} overlaps the existing chunk {f.name}; use the same --chunk and --from-block "
                             "as the earlier run, or move the old chunks away")


def ranges(lo: int, hi: int, step: int):
    for a in range(lo, hi + 1, step):
        yield a, min(a + step - 1, hi)


def cmd_events(rpc: Rpc, out: Path, pid: str, lo: int, hi: int, chunk: int):
    d = out / pid / "events"; d.mkdir(parents=True, exist_ok=True)
    for a, z in ranges(lo, hi, chunk):
        f = d / f"{a:09d}_{z:09d}.parquet"
        if f.exists():
            continue
        check_no_overlap(chunks(d), a, z)
        logs = rpc.call("eth_getLogs", [{"address": POOLS[pid], "fromBlock": hex(a), "toBlock": hex(z), "topics": [list(TOPICS)]}])
        rows = [decode_log(x) for x in logs if not x.get("removed")]
        if any(not a <= r["b"] <= z for r in rows):
            raise RuntimeError(f"eth_getLogs returned a log outside {a}-{z}")
        if any(x["address"].lower() != POOLS[pid] for x in logs):
            raise RuntimeError("eth_getLogs returned a log of another contract")
        rows.sort(key=lambda r: (r["b"], r["ti"], r["li"]))
        write(rows, "events", f); print(f"{pid} {a}-{z}: {len(rows)} events", flush=True)


def cmd_headers(rpc: Rpc, out: Path, lo: int, hi: int, chunk: int):
    d = out / "headers"; d.mkdir(parents=True, exist_ok=True)
    for a, z in ranges(lo, hi, chunk):
        f = d / f"{a:09d}_{z:09d}.parquet"
        if f.exists():
            continue
        check_no_overlap(chunks(d), a, z)
        want = list(range(a, z + 1))
        blks = rpc.batch([("eth_getBlockByNumber", [hex(b), False]) for b in want])
        rows = []
        for b, x in zip(want, blks):
            if x is None or int(x["number"], 16) != b:
                raise RuntimeError(f"block {b}: missing or a different block returned")
            rows.append(header_row(x))
        write(rows, "headers", f); print(f"headers {a}-{z}", flush=True)


def swap_hashes(files: list[Path]) -> list[str]:
    """Distinct transaction hashes with a Swap; raises if any (hash, log index) key repeats across chunks."""
    import pyarrow.parquet as pq
    seen, hs = set(), set()
    for f in files:
        t = pq.read_table(f, columns=["h", "li", "ev"]).to_pydict()
        for h, li, e in zip(t["h"], t["li"], t["ev"]):
            if (h, li) in seen:
                raise SystemExit(f"duplicate event ({h}, log {li}) in {f.name}: overlapping event chunks")
            seen.add((h, li))
            if e == "Swap":
                hs.add(h)
    return sorted(hs)


def cmd_txs(rpc: Rpc, out: Path, pid: str, batch: int, rebuild: bool = False):
    files = [f for _, _, f in chunks(out / pid / "events")] if (out / pid / "events").is_dir() else []
    if not files:
        raise SystemExit(f"run `events` for {pid} first")
    sources = {f.name: sha256(f) for f in files}
    f, side = out / pid / "txs.parquet", out / pid / "txs.sources.json"
    if f.exists() and not rebuild:
        if side.exists() and json.loads(side.read_text()) == sources:
            return
        raise SystemExit(f"{f} was built from different event chunks; rerun with --rebuild")
    hs = swap_hashes(files)
    rows = []
    for i in range(0, len(hs), batch):
        want = hs[i:i + batch]
        res = rpc.batch([("eth_getTransactionByHash", [h]) for h in want])
        for h, x in zip(want, res):
            if x is None or x["hash"].lower() != h:
                raise RuntimeError(f"transaction {h}: missing or a different transaction returned")
            rows.append(tx_row(x))
        print(f"{pid} txs {i + len(res)}/{len(hs)}", flush=True)
    side.unlink(missing_ok=True)
    write(rows, "txs", f); side.write_text(json.dumps(sources, indent=1))


def main(argv=None, rpc: Rpc | None = None) -> int:
    p = argparse.ArgumentParser(description="Retrieve pool events, block headers and swap transactions over JSON-RPC.")
    p.add_argument("what", choices=["events", "headers", "txs"]); p.add_argument("out", type=Path)
    p.add_argument("--pool", choices=sorted(POOLS)); p.add_argument("--from-block", type=int); p.add_argument("--to-block", type=int, default=B_HI)
    p.add_argument("--chunk", type=int, default=2000, help="blocks per eth_getLogs call / headers per batch (at most 200)")
    p.add_argument("--batch", type=int, default=100, help="transactions per batched request")
    p.add_argument("--rebuild", action="store_true", help="txs: rebuild txs.parquet from the current event chunks")
    a = p.parse_args(argv)
    if a.what in ("events", "txs") and not a.pool:
        p.error("--pool is required")
    rpc = rpc or Rpc(os.environ.get("ETH_RPC_URL", ""))
    check_chain(rpc)
    if a.what == "events":
        # from before pool creation: the replay needs every Mint / Burn since the pool was initialised
        cmd_events(rpc, a.out, a.pool, a.from_block if a.from_block is not None else V3_FACTORY_BLOCK, a.to_block, a.chunk)
    elif a.what == "headers":
        cmd_headers(rpc, a.out, a.from_block if a.from_block is not None else B_LO, a.to_block, min(a.chunk, 200))
    else:
        cmd_txs(rpc, a.out, a.pool, a.batch, a.rebuild)
    print(f"{rpc.n} RPC calls", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
