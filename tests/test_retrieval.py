"""Retrieval scripts on synthetic inputs only: no network access."""
import importlib.util
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "retrieval" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


E = load("ethereum_rpc")
B = load("binance_klines")


def word(x, bits=256):
    return format(x & ((1 << bits) - 1), "064x")


def log(topic, data_words, topics=(), b=10, ti=2, li=7):
    return {"topics": [topic, *topics], "data": "0x" + "".join(data_words), "blockNumber": hex(b),
            "transactionIndex": hex(ti), "logIndex": hex(li), "transactionHash": "0xABC"}


INIT, MINT, BURN, SWAP = list(E.TOPICS)


def test_topics_match_event_names():
    assert list(E.TOPICS.values()) == ["Initialize", "Mint", "Burn", "Swap"]


def test_decode_swap_signed_amounts_and_tick():
    r = E.decode_log(log(SWAP,
                         [word(-5), word(123), word(2 ** 96), word(10 ** 18), word(-201234)],
                         topics=["0x" + word(1), "0x" + word(2)]))
    assert (r["ev"], r["b"], r["ti"], r["li"], r["h"]) == ("Swap", 10, 2, 7, "0xabc")
    assert (r["amount0"], r["amount1"], r["sqrt_price_x96"], r["liquidity"], r["tick"]) == ("-5", "123", str(2 ** 96), str(10 ** 18), -201234)
    assert r["tick_lower"] is None and r["amount"] is None


def test_decode_mint_burn_initialize():
    tl, tu = "0x" + word(-887220), "0x" + word(887220)
    m = E.decode_log(log(MINT, [word(0xdead), word(77), word(5), word(6)], topics=["0x" + word(1), tl, tu]))
    assert (m["ev"], m["tick_lower"], m["tick_upper"], m["amount"], m["amount0"], m["amount1"]) == ("Mint", -887220, 887220, "77", "5", "6")
    bn = E.decode_log(log(BURN, [word(77), word(5), word(6)], topics=["0x" + word(1), tl, tu]))
    assert (bn["ev"], bn["amount"], bn["amount0"], bn["amount1"]) == ("Burn", "77", "5", "6")
    i = E.decode_log(log(INIT, [word(2 ** 96), word(-3)]))
    assert (i["ev"], i["sqrt_price_x96"], i["tick"]) == ("Initialize", str(2 ** 96), -3)


def test_header_and_tx_rows():
    h = E.header_row({"number": "0xa", "hash": "0xAA", "parentHash": "0xBB", "timestamp": "0x10", "baseFeePerGas": "0x3",
                      "gasUsed": "0x5", "gasLimit": "0x6", "transactions": ["0x1", "0x2"]})
    assert h == {"b": 10, "hash": "0xaa", "parent": "0xbb", "ts": 16, "base_fee": 3, "gas_used": 5, "gas_limit": 6, "tx_count": 2}
    t = E.tx_row({"hash": "0xAB", "blockNumber": "0xa", "transactionIndex": "0x1", "from": "0xF", "to": None, "input": "0x12345678ff",
                  "type": "0x2", "nonce": "0x0", "gasPrice": "0x9", "maxFeePerGas": "0x8", "maxPriorityFeePerGas": "0x7"})
    assert (t["tx_to"], t["selector"], t["tx_type"], t["max_prio"]) == (None, "0x12345678", 2, "7")
    legacy = E.tx_row({"hash": "0x1", "blockNumber": "0x1", "transactionIndex": "0x0", "from": "0x2", "to": "0x3", "input": "0x",
                       "nonce": "0x1", "gasPrice": "0x9"})
    assert (legacy["tx_type"], legacy["max_prio"]) == (0, None)


def test_rpc_requires_endpoint():
    with pytest.raises(SystemExit):
        E.Rpc("")


def test_binance_months_and_dry_run(capsys):
    assert B.months("2025-11", "2026-02") == [(2025, 11), (2025, 12), (2026, 1), (2026, 2)]
    with pytest.raises(ValueError):
        B.months("2026-02", "2025-11")
    assert B.main(["unused", "--symbols", "ETHUSDT", "--start", "2026-01", "--end", "2026-01", "--dry-run"]) == 0
    assert capsys.readouterr().out.strip() == "https://data.binance.vision/data/spot/monthly/klines/ETHUSDT/1s/ETHUSDT-1s-2026-01.zip"


def _zip(tmp_path, rows):
    p = tmp_path / "x.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("x.csv", "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    return p


@pytest.mark.parametrize("scale", [1000, 1_000_000])   # millisecond (to 2024) and microsecond (2025 on) archives
def test_binance_reduce_keeps_traded_seconds(tmp_path, scale):
    pytest.importorskip("pandas")
    rows = [[1735689600 * scale + i * scale, 1, 1, 1, 3300.5 + i, 0, 0, 0, n, 0, 0, 0] for i, n in enumerate([3, 0, 1])]
    sec, close, n = B.reduce_zip(_zip(tmp_path, rows))
    assert n == 3 and sec.tolist() == [1735689600, 1735689602] and np.allclose(close, [3300.5, 3302.5])


def test_manuscript_values_reads_paths_and_reports_missing(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("mv", ROOT / "scripts" / "manuscript_values.py")
    mv = importlib.util.module_from_spec(spec); spec.loader.exec_module(mv)
    assert mv.get({"a": {"<=-5": [1, {"D": 0.5}]}}, "a.<=-5.1") == 0.5
    with pytest.raises(KeyError):
        mv.get({"a": 1}, "b")
    assert mv.main([str(tmp_path)]) == 1                       # empty directory: every value missing
    assert "0 of" in capsys.readouterr().out


# ---------------------------------------------------------------- RPC consistency, schemas, chunk bookkeeping
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


class FakePost:
    """Answers JSON-RPC batches from a handler; `mangle` may corrupt the response list."""
    def __init__(self, handler, mangle=None):
        self.handler, self.mangle, self.calls = handler, mangle, []

    def __call__(self, body):
        import json
        req = json.loads(body); self.calls += req
        out = [{"jsonrpc": "2.0", "id": r["id"], "result": self.handler(r["method"], r["params"])} for r in req]
        return self.mangle(out) if self.mangle else out


def chain1(m, p):
    return "0x1" if m == "eth_chainId" else None


@pytest.mark.parametrize("mangle", [lambda o: o[:-1], lambda o: o + [o[0]], lambda o: [dict(x, id=x["id"] + 1) for x in o]])
def test_rpc_rejects_missing_duplicate_or_foreign_ids(mangle):
    rpc = E.Rpc("x", post=FakePost(lambda m, p: "0x1", mangle))
    with pytest.raises(RuntimeError, match="ids"):
        rpc.batch([("eth_chainId", []), ("eth_chainId", [])])


def test_rpc_returns_results_in_request_order():
    rpc = E.Rpc("x", post=FakePost(lambda m, p: p[0], lambda o: o[::-1]))
    assert rpc.batch([("m", ["a"]), ("m", ["b"]), ("m", ["c"])]) == ["a", "b", "c"]


def test_wrong_chain_is_refused(tmp_path):
    rpc = E.Rpc("x", post=FakePost(lambda m, p: "0x5"))
    with pytest.raises(SystemExit, match="chain id 5"):
        E.main(["headers", str(tmp_path), "--from-block", "1", "--to-block", "1"], rpc=rpc)


def blk(n):
    return {"number": hex(n), "hash": "0x" + format(n, "064x"), "parentHash": "0x" + format(n - 1, "064x"), "timestamp": hex(1000 + 12 * n),
            "baseFeePerGas": "0x1", "gasUsed": "0x2", "gasLimit": "0x3", "transactions": []}


def test_headers_check_block_numbers(tmp_path):
    ok = E.Rpc("x", post=FakePost(lambda m, p: chain1(m, p) or blk(int(p[0], 16))))
    assert E.main(["headers", str(tmp_path), "--from-block", "5", "--to-block", "7"], rpc=ok) == 0
    t = pq.read_table(tmp_path / "headers" / "000000005_000000007.parquet")
    assert t.column("b").to_pylist() == [5, 6, 7] and t.schema == E.schemas()["headers"]
    bad = E.Rpc("x", post=FakePost(lambda m, p: chain1(m, p) or blk(int(p[0], 16) + 1)))
    with pytest.raises(RuntimeError, match="block 9"):
        E.main(["headers", str(tmp_path / "b"), "--from-block", "9", "--to-block", "9"], rpc=bad)


def swap_log(b, li, h="0xaa"):
    return {"address": E.POOLS["P1"], "topics": [SWAP, "0x" + word(1), "0x" + word(2)], "removed": False,
            "data": "0x" + "".join([word(-5), word(6), word(2 ** 96), word(7), word(-3)]),
            "blockNumber": hex(b), "transactionIndex": "0x0", "logIndex": hex(li), "transactionHash": h}


def events_handler(logs_by_from):
    def h(m, p):
        if m == "eth_chainId":
            return "0x1"
        if m == "eth_getLogs":
            return logs_by_from.get(int(p[0]["fromBlock"], 16), [])
        if m == "eth_getTransactionByHash":
            return {"hash": p[0], "blockNumber": "0x1", "transactionIndex": "0x0", "from": "0xf", "to": "0xd", "input": "0x",
                    "type": "0x2", "nonce": "0x0", "gasPrice": "0x9", "maxFeePerGas": "0x8", "maxPriorityFeePerGas": "0x7"}
    return h


def test_empty_and_nonempty_event_chunks_share_one_schema(tmp_path):
    import pyarrow.dataset as ds
    rpc = E.Rpc("x", post=FakePost(events_handler({11: [swap_log(12, 0)]})))
    E.main(["events", str(tmp_path), "--pool", "P1", "--from-block", "1", "--to-block", "20", "--chunk", "10"], rpc=rpc)
    files = sorted((tmp_path / "P1" / "events").glob("*.parquet"))
    assert [pq.read_table(f).num_rows for f in files] == [0, 1]
    assert all(pq.read_schema(f) == E.schemas()["events"] for f in files)
    assert ds.dataset(files).to_table().num_rows == 1                          # chunks read together


def test_overlapping_event_chunks_are_refused(tmp_path):
    rpc = E.Rpc("x", post=FakePost(events_handler({})))
    E.main(["events", str(tmp_path), "--pool", "P1", "--from-block", "1", "--to-block", "20", "--chunk", "10"], rpc=rpc)
    with pytest.raises(SystemExit, match="overlaps"):
        E.main(["events", str(tmp_path), "--pool", "P1", "--from-block", "5", "--to-block", "20", "--chunk", "10"], rpc=rpc)


def test_logs_outside_range_or_of_another_contract_are_refused(tmp_path):
    rpc = E.Rpc("x", post=FakePost(events_handler({1: [swap_log(99, 0)]})))
    with pytest.raises(RuntimeError, match="outside"):
        E.main(["events", str(tmp_path), "--pool", "P1", "--from-block", "1", "--to-block", "10"], rpc=rpc)
    other = dict(swap_log(2, 0), address=E.POOLS["P2"])
    rpc = E.Rpc("x", post=FakePost(events_handler({1: [other]})))
    with pytest.raises(RuntimeError, match="another contract"):
        E.main(["events", str(tmp_path / "b"), "--pool", "P1", "--from-block", "1", "--to-block", "10"], rpc=rpc)


def test_duplicate_events_across_chunks_are_refused(tmp_path):
    d = tmp_path / "P1" / "events"; d.mkdir(parents=True)
    row = E.decode_log(swap_log(2, 0))
    E.write([row], "events", d / "000000001_000000010.parquet")
    E.write([row], "events", d / "000000011_000000020.parquet")                # same (hash, log index) twice
    rpc = E.Rpc("x", post=FakePost(events_handler({})))
    with pytest.raises(SystemExit, match="duplicate event"):
        E.main(["txs", str(tmp_path), "--pool", "P1"], rpc=rpc)


def test_txs_are_refused_when_stale_and_rebuilt_on_request(tmp_path):
    rpc = E.Rpc("x", post=FakePost(events_handler({1: [swap_log(2, 0, "0xaa")], 11: [swap_log(12, 0, "0xbb")]})))
    E.main(["events", str(tmp_path), "--pool", "P1", "--from-block", "1", "--to-block", "10", "--chunk", "10"], rpc=rpc)
    E.main(["txs", str(tmp_path), "--pool", "P1"], rpc=rpc)
    tx = tmp_path / "P1" / "txs.parquet"
    assert pq.read_table(tx).column("h").to_pylist() == ["0xaa"] and pq.read_schema(tx) == E.schemas()["txs"]
    E.main(["txs", str(tmp_path), "--pool", "P1"], rpc=rpc)                     # unchanged events: kept
    E.main(["events", str(tmp_path), "--pool", "P1", "--from-block", "11", "--to-block", "20", "--chunk", "10"], rpc=rpc)
    with pytest.raises(SystemExit, match="--rebuild"):
        E.main(["txs", str(tmp_path), "--pool", "P1"], rpc=rpc)
    E.main(["txs", str(tmp_path), "--pool", "P1", "--rebuild"], rpc=rpc)
    assert pq.read_table(tx).column("h").to_pylist() == ["0xaa", "0xbb"]


def test_tx_hash_mismatch_is_refused(tmp_path):
    def h(m, p):
        r = events_handler({1: [swap_log(2, 0, "0xaa")]})(m, p)
        return dict(r, hash="0xcc") if m == "eth_getTransactionByHash" else r
    rpc = E.Rpc("x", post=FakePost(h))
    E.main(["events", str(tmp_path), "--pool", "P1", "--from-block", "1", "--to-block", "10"], rpc=rpc)
    with pytest.raises(RuntimeError, match="0xaa"):
        E.main(["txs", str(tmp_path), "--pool", "P1"], rpc=rpc)


# ---------------------------------------------------------------- Binance NPZ provenance
def test_binance_cached_npz_is_rebuilt_unless_its_source_matches(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    import hashlib
    rows = [[1735689600000 + i * 1000, 1, 1, 1, 3300.5 + i, 0, 0, 0, 1, 0, 0, 0] for i in range(3)]
    zbytes = _zip(tmp_path, rows).read_bytes()
    files = {"zip": zbytes, "zip.CHECKSUM": (hashlib.sha256(zbytes).hexdigest() + "  x.zip").encode()}
    def fake_download(url, dest):
        if not dest.exists():
            dest.write_bytes(files["zip.CHECKSUM" if url.endswith(".CHECKSUM") else "zip"])
        return dest
    monkeypatch.setattr(B, "download", fake_download)
    out = tmp_path / "o"; (out / "raw").mkdir(parents=True); (out / "npz").mkdir()
    assert B.fetch_month("ETHUSDT", 2025, 1, out)["status"] == "ok"
    assert B.fetch_month("ETHUSDT", 2025, 1, out)["status"] == "cached"
    npz = out / "npz" / "ETHUSDT_2025-01.npz"
    np.savez_compressed(npz, sec=np.array([1]), close=np.array([1.0]))           # a stale or foreign NPZ
    r = B.fetch_month("ETHUSDT", 2025, 1, out)
    assert r["status"] == "rebuilt" and np.load(npz)["sec"].tolist() == [1735689600, 1735689601, 1735689602]
    (out / "npz" / "ETHUSDT_2025-01.source.json").unlink()                      # no provenance record
    assert B.fetch_month("ETHUSDT", 2025, 1, out)["status"] == "rebuilt"


# ---------------------------------------------------------------- historical reference copies
def test_historical_copies_parse_and_match_their_recorded_hashes():
    import ast
    import hashlib
    import re
    readme = (ROOT / "historical" / "README.md").read_text()
    rows = re.findall(r"^\| `([^`]+\.py)` \|.*\| `([0-9a-f]{16})` \| (identical|`([0-9a-f]{16})`) \|$", readme, re.M)
    files = sorted(p.relative_to(ROOT / "historical").as_posix() for p in (ROOT / "historical").rglob("*.py"))
    assert sorted(r[0] for r in rows) == files
    for path, orig, kind, public in rows:
        src = (ROOT / "historical" / path).read_bytes()
        ast.parse(src)
        assert hashlib.sha256(src).hexdigest()[:16] == (orig if kind == "identical" else public), path
