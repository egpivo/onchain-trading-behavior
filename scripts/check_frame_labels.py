"""Recompute the stored state labels of the released V1 frames from columns in the same frame.

Usage: python scripts/check_frame_labels.py FRAME.parquet [...]
Needs pyarrow (not a package dependency). Reads only gap_bp, RS, RM, rv300, s0_gap, s0_mom, s0_vol.

  s0_vol  vs vol_level(rv300)                         same rv300 series and time
  s0_mom  vs mom_level(r60_from_rs_rm(RS, RM, rv300))  r60 is not stored; where RS/RM are missing
                                                       the label cannot be rebuilt from the frame
  s0_gap  vs gap_level(gap_bp)                         gap_bp uses the replayed pool price at the
                                                       anchor block, s0_gap the last swap's end price;
                                                       both are the same state, so any mismatch is reported
"""
import sys

import numpy as np
import pyarrow.parquet as pq

from latent_response_logit import states as S

COLS = ["gap_bp", "RS", "RM", "rv300", "s0_gap", "s0_mom", "s0_vol"]


def check(path):
    t = pq.read_table(path, columns=COLS); c = {k: t.column(k).to_numpy(zero_copy_only=False) for k in COLS}; n = len(c["s0_gap"])
    r60 = S.r60_from_rs_rm(c["RS"], c["RM"], c["rv300"])
    rows = {"s0_vol": (S.vol_level(c["rv300"]), c["s0_vol"], np.ones(n, bool)),
            "s0_mom": (S.mom_level(r60), c["s0_mom"], np.isfinite(r60)),
            "s0_gap": (S.gap_level(c["gap_bp"]), c["s0_gap"], np.ones(n, bool))}
    print(f"{path}: {n:,} rows")
    for k, (new, old, rebuildable) in rows.items():
        mis = (new != old) & rebuildable
        print(f"  {k}: rebuildable {rebuildable.sum():,}, mismatches {mis.sum():,}; not rebuildable {(~rebuildable).sum():,}"
              f" (of which stored label missing {((~rebuildable) & (old < 0)).sum():,})")
        if k == "s0_mom" and mis.any():
            print(f"    max |r60| distance to +-5 among mismatches: {np.nanmax(np.abs(np.abs(r60[mis]) - S.MOM_THR)):.3g} bp")
    return rows


if __name__ == "__main__":
    for p in sys.argv[1:]:
        check(p)
