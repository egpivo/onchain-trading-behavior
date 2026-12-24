"""Binance 1-second kline archives (monthly, public data.binance.vision) for ETHUSDT, USDCUSDT, ETHUSDC, 2024-12..2026-03, checksum-verified, reduced to (second, close) for seconds with trades > 0.
Outside Git (inputs/atlas/binance). python -m realdata.atlas.reference"""
from __future__ import annotations
import hashlib, io, json, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HOME = Path("inputs") / "atlas" / "binance"; SYMBOLS = ("ETHUSDT", "USDCUSDT", "ETHUSDC"); MONTHS = [(2024, 12)] + [(2025, m) for m in range(1, 13)] + [(2026, m) for m in (1, 2, 3)]
URL = "https://data.binance.vision/data/spot/monthly/klines/{s}/1s/{s}-1s-{y}-{m:02d}.zip"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "atlas/1.0"}), timeout=300) as r: return r.read()


def fetch_month(sym, y, m):
    out = HOME / f"{sym}_{y}-{m:02d}.npz"
    if out.exists(): return {"symbol": sym, "month": f"{y}-{m:02d}", "status": "cached"}
    url = URL.format(s=sym, y=y, m=m); z = get(url); chk = get(url + ".CHECKSUM").decode().split()[0]; ok = hashlib.sha256(z).hexdigest() == chk
    if not ok: return {"symbol": sym, "month": f"{y}-{m:02d}", "status": "CHECKSUM_MISMATCH"}
    with zipfile.ZipFile(io.BytesIO(z)) as zf: df = pd.read_csv(zf.open(zf.namelist()[0]), header=None, usecols=[0, 4, 8], names=["t", "close", "n"])
    t = df.t.to_numpy(np.int64); t = t // 1_000_000 if t.max() > 10 ** 15 else t // 1000; keep = df.n.to_numpy() > 0
    np.savez_compressed(out, sec=t[keep], close=df.close.to_numpy(float)[keep]); return {"symbol": sym, "month": f"{y}-{m:02d}", "status": "ok", "rows": int(len(df)), "rows_with_trades": int(keep.sum()), "sha256_zip": chk, "first": int(t.min()), "last": int(t.max())}


def main():
    HOME.mkdir(parents=True, exist_ok=True); res = []
    for s in SYMBOLS:
        for y, m in MONTHS:
            try: r = fetch_month(s, y, m)
            except Exception as e: r = {"symbol": s, "month": f"{y}-{m:02d}", "status": "ERROR " + type(e).__name__}
            res.append(r); print(r, flush=True)
    (HOME / "download_manifest.json").write_text(json.dumps(res, indent=1))


def load(sym):
    parts = [np.load(HOME / f"{sym}_{y}-{m:02d}.npz") for y, m in MONTHS]; sec = np.concatenate([p["sec"] for p in parts]); c = np.concatenate([p["close"] for p in parts]); o = np.argsort(sec, kind="stable"); return sec[o], c[o]


if __name__ == "__main__":
    main()
