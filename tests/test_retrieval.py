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
    assert (t["tx_to"], t["selector"], t["tx_type"], t["max_prio"]) == (None, "0x12345678", 2, 7)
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
