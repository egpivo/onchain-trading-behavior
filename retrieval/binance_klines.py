"""Download Binance spot 1-second klines from data.binance.vision and reduce them to (second, close).

Usage:
    python retrieval/binance_klines.py OUT_DIR [--symbols ETHUSDT USDCUSDT] [--start 2023-12] [--end 2026-11]

The paper uses ETHUSDT and USDCUSDT 1 s closes. The frames cover 2024-01-01 to 2026-10-01 UTC, the
October–November 2026 extension runs to 2026-12-01, and the volatility edges were computed over
January 2025 to March 2026; the default range covers all of these with one month of lead-in.

For each symbol and month the script
  1. downloads  https://data.binance.vision/data/spot/monthly/klines/{SYM}/1s/{SYM}-1s-{YYYY}-{MM}.zip
     and its .CHECKSUM file into OUT_DIR/raw/ (an existing file is never overwritten);
  2. checks the zip's SHA-256 against the published checksum and stops that month on a mismatch;
  3. keeps only seconds with at least one trade (column 8 > 0), converts the open time to Unix seconds
     (the archives switched from milliseconds to microseconds in 2025) and writes
     OUT_DIR/npz/{SYM}_{YYYY}-{MM}.npz with arrays `sec` (int64) and `close` (float64);
  4. records the zip and NPZ checksums in OUT_DIR/npz/{SYM}_{YYYY}-{MM}.source.json; on a rerun an NPZ is
     reused only if that record matches the current zip and the NPZ itself, and is rebuilt otherwise;
  5. records URL, status, row counts and hashes in OUT_DIR/download_manifest.json.

Step 3 follows the reduction used to build the released frames (same columns, same trade filter, same
time-unit rule, pandas CSV parser). The download and file layout are packaging for this repository.

Licence: the archives are distributed under the Binance Vision Dataset Terms (CC BY-NC-SA 4.0 with
additional restrictions, including no re-hosting of the data). Read the terms at
https://github.com/binance/binance-public-data before use. Nothing downloaded here may be redistributed.
No credentials are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.binance.vision/data/spot/monthly/klines/{s}/1s/{s}-1s-{y}-{m:02d}.zip"
USER_AGENT = "onchain-trading-behavior-retrieval/1.0"


def months(start: str, end: str) -> list[tuple[int, int]]:
    y, m = map(int, start.split("-")); y1, m1 = map(int, end.split("-"))
    if (y, m) > (y1, m1):
        raise ValueError(f"start {start} is after end {end}")
    out = []
    while (y, m) <= (y1, m1):
        out.append((y, m)); y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=900) as r:
            data = r.read()
        tmp = dest.with_suffix(dest.suffix + ".part"); tmp.write_bytes(data); tmp.rename(dest)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def reduce_zip(zpath: Path):
    """(sec, close, rows) from one monthly archive: seconds with trades > 0 only."""
    import numpy as np
    import pandas as pd
    with zipfile.ZipFile(zpath) as zf:
        df = pd.read_csv(zf.open(zf.namelist()[0]), header=None, usecols=[0, 4, 8], names=["t", "close", "n"])
    t = df.t.to_numpy(np.int64)
    t = t // 1_000_000 if t.max() > 10 ** 15 else t // 1000          # microsecond archives from 2025 on
    keep = df.n.to_numpy() > 0
    return t[keep], df.close.to_numpy(float)[keep], len(df)


def fetch_month(sym: str, y: int, m: int, out: Path) -> dict:
    """Download, verify and reduce one month. An existing NPZ is reused only if its sidecar records the same
    source-zip checksum and the NPZ still has the recorded hash; otherwise it is rebuilt from the zip."""
    import numpy as np
    rec = {"symbol": sym, "month": f"{y}-{m:02d}", "url": URL.format(s=sym, y=y, m=m)}
    npz = out / "npz" / f"{sym}_{y}-{m:02d}.npz"
    side = out / "npz" / f"{sym}_{y}-{m:02d}.source.json"
    z = download(rec["url"], out / "raw" / f"{sym}-1s-{y}-{m:02d}.zip")
    c = download(rec["url"] + ".CHECKSUM", out / "raw" / f"{sym}-1s-{y}-{m:02d}.zip.CHECKSUM")
    rec["sha256_zip"] = sha256(z); rec["sha256_published"] = c.read_text().split()[0]
    if rec["sha256_zip"] != rec["sha256_published"]:
        rec["status"] = "CHECKSUM_MISMATCH"; return rec
    prov = json.loads(side.read_text()) if side.exists() else {}
    if npz.exists() and prov.get("sha256_zip") == rec["sha256_zip"] and prov.get("sha256_npz") == sha256(npz):
        rec["status"] = "cached"
    else:
        rec["status"] = "rebuilt" if npz.exists() else "ok"
        sec, close, rows = reduce_zip(z)
        tmp = npz.with_name(npz.stem + ".part.npz"); np.savez_compressed(tmp, sec=sec, close=close); tmp.rename(npz)
        rec.update(rows=int(rows), rows_with_trades=int(len(sec)), first=int(sec.min()), last=int(sec.max()))
        side.write_text(json.dumps({"sha256_zip": rec["sha256_zip"], "sha256_npz": sha256(npz), "url": rec["url"]}, indent=1))
    rec["sha256_npz"] = sha256(npz)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--symbols", nargs="+", default=["ETHUSDT", "USDCUSDT"])
    p.add_argument("--start", default="2023-12"); p.add_argument("--end", default="2026-11")
    p.add_argument("--dry-run", action="store_true", help="print the URLs and exit")
    a = p.parse_args(argv)
    ms = months(a.start, a.end)
    if a.dry_run:
        for s in a.symbols:
            for y, m in ms:
                print(URL.format(s=s, y=y, m=m))
        return 0
    (a.out / "raw").mkdir(parents=True, exist_ok=True); (a.out / "npz").mkdir(parents=True, exist_ok=True)
    res = []
    for s in a.symbols:
        for y, m in ms:
            try:
                r = fetch_month(s, y, m, a.out)
            except Exception as e:                                         # record and continue; the manifest shows the gap
                r = {"symbol": s, "month": f"{y}-{m:02d}", "status": f"ERROR {type(e).__name__}: {e}"}
            res.append(r); print(json.dumps(r), flush=True)
    (a.out / "download_manifest.json").write_text(json.dumps(res, indent=1))
    bad = [r for r in res if r["status"] not in ("ok", "cached", "rebuilt")]
    print(f"{len(res) - len(bad)} of {len(res)} months ok" + (f"; problems: {[(r['symbol'], r['month'], r['status']) for r in bad]}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
