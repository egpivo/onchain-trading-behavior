# Descriptive EDA for the manuscript (no model, no test-period row). USDC/WETH 0.05%, fitted origins, stored sample.
# Groups: gap-closing rule applied to TRAINING rows only. Display: VALIDATION rows. Gap bins: training deciles of the scaled gap.
import json, pickle, numpy as np, pandas as pd
from pathlib import Path
from realdata.conditional_policy.stage1a import run as RN
H = Path("."); F = pd.read_parquet(RN.FRAME, columns=["origin", "win", "GAP", "gap_bp", "dir", "solver", "ts"])
R = pickle.load(open(H/"inputs/conditional_policy/stage1a/run/refit_DIR.pkl", "rb")); keep = R["ctx"]["keep"]
K = F.loc[keep & (F.win.to_numpy() <= 1)].copy(); assert K.win.max() <= 1
K["closes"] = np.where(K["dir"].to_numpy() == 1, K.gap_bp.to_numpy() < 0, K.gap_bp.to_numpy() > 0)
tr, va = K[K.win == 0], K[K.win == 1]
big = tr[np.abs(tr.GAP) >= 1.0]; n = big.groupby("origin").size(); sh = big.groupby("origin").closes.mean(); elig = n[n >= 20].index
marked = set(sh[elig][sh[elig] >= 0.80].index); other = set(tr.origin.unique()) - marked
edges = np.quantile(tr.GAP.to_numpy(), np.linspace(0, 1, 11)); mid = [float(np.median(tr.GAP[(tr.GAP >= edges[i]) & (tr.GAP <= edges[i + 1])])) for i in range(10)]
def prof(d):
    b = np.clip(np.searchsorted(edges[1:-1], d.GAP.to_numpy(), "right"), 0, 9); g = pd.DataFrame({"b": b, "y": d["dir"].to_numpy()}).groupby("b").y.agg(["mean", "size"]).reindex(range(10))
    return dict(buy_share=g["mean"].tolist(), n=g["size"].fillna(0).astype(int).tolist())
out = dict(pool="USDC/WETH 0.05%", fitted_origins=int(K.origin.nunique()), training_rows=int(len(tr)), validation_rows=int(len(va)), training_origins=int(tr.origin.nunique()),
           eligible_training=int(len(elig)), marked_training=int(len(marked)), gap_decile_edges=edges.tolist(), gap_decile_median=mid,
           validation=dict(marked=prof(va[va.origin.isin(marked)]), other=prof(va[va.origin.isin(other)]), all=prof(va)),
           validation_origins=dict(marked=int(va.origin[va.origin.isin(marked)].nunique()), other=int(va.origin[va.origin.isin(other)].nunique())),
           validation_rows_by_group=dict(marked=int(va.origin.isin(marked).sum()), other=int(va.origin.isin(other).sum())),
           closing_share_hist=dict(edges=np.linspace(0, 1, 21).tolist(), counts=np.histogram(sh[elig].to_numpy(), bins=np.linspace(0, 1, 21))[0].tolist()),
           closing_share_quantiles=sh[elig].quantile([.1, .25, .5, .75, .9]).round(3).to_dict(), max_ts=int(F.ts[keep & (F.win.to_numpy() <= 1)].max()))
json.dump(out, open(H/"outputs/eda/eda_motivation.json", "w"), indent=1); print(json.dumps(out))
