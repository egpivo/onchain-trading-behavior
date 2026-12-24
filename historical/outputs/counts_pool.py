"""Descriptive counts for one pool (P2_EXPLORATORY_SPEC.md section 5). No model is fitted or scored. Study window only.
usage: cd <code root> && CP1A_FRAME=<frame> PYTHONPATH=. python counts_pool.py POOL RUN_DIR OUT_DIR [PARENTS EVENTS]"""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from realdata.conditional_policy.stage1a import run as RN
pool, run_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); A = "DIR"; T1 = 1790812800
F = pd.read_parquet(RN.FRAME, columns=None); assert F.ts.max() < T1; edges = RN.train_edges(F, A)
R = pickle.load(open(run_dir / f"refit_{A}.pkl", "rb")); D, meta, ctx = RN.prepare(F, A, RN.Spec("primary"), edges, fixed=R["ctx"]); keep = ctx["keep"]
Fk = F.loc[keep, ["h", "origin", "win", "gap_bp", "GAP", "dir"]].reset_index(drop=True); fit_idx = D.sets["wexp_fit"]
fr = Fk.iloc[fit_idx].assign(o=D.o[fit_idx]); fr["closes"] = np.where(fr["dir"].to_numpy() == 1, fr.gap_bp.to_numpy() < 0, fr.gap_bp.to_numpy() > 0)
big = fr[np.abs(fr.GAP) >= 1.0]; n = big.groupby("o").size(); sh = big.groupby("o").closes.mean(); elig = n >= 20
res = dict(pool=pool, fitted_origins=int(D.n_o), origins_with_fitting_rows=int(fr.o.nunique()), fitting_rows=int(len(fr)), fitting_rows_absgap_ge_1=int(len(big)),
           origins_with_any_large_gap_swap=int(len(n)), eligible_ge20=int(elig.sum()), marked=int((elig & (sh >= 0.80)).sum()),
           eligible_not_marked=int((elig & (sh < 0.80)).sum()), closing_share_among_eligible_quantiles=sh[elig].quantile([.1, .25, .5, .75, .9]).round(3).to_dict(),
           marked_share_of_fitted=float((elig & (sh >= 0.80)).sum() / D.n_o))
sc = Fk.loc[Fk.win == 2, ["h", "origin"]]; sc.to_parquet(out / f"scoring_{pool}.parquet"); res.update(scoring_rows=int(len(sc)), scoring_origins=int(sc.origin.nunique()), scoring_transactions=int(sc.h.nunique()))
if len(sys.argv) > 4:
    P = pq.read_table(sys.argv[4], columns=["h", "ts", "n_swaps_pool"], filters=[("ts", "<", T1)]).to_pandas().merge(F[["h", "solver"]], on="h", how="left")
    P = P[P.solver.fillna(False).astype(bool) == False]; multi = P.n_swaps_pool > 1
    ev = pq.read_table(sys.argv[5], columns=["ev", "h", "amount0"]).to_pandas(); ev = ev[(ev.ev == "Swap") & ev.h.isin(set(P.h[multi]))]
    one = ev.amount0.str.startswith("-").groupby(ev.h.to_numpy()).nunique() == 1
    res["multi_swap"] = dict(non_solver_parent_tx=int(len(P)), multi=int(multi.sum()), share_multi=float(multi.mean()), dist={str(k): int(v) for k, v in P.n_swaps_pool.clip(upper=5).value_counts().sort_index().items()},
                             multi_with_events=int(len(one)), share_one_direction=float(one.mean()) if len(one) else None)
(out / f"counts_{pool}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
