"""Shared signers and transactions on scoring rows across pools (section 5.2). usage: python counts_combine.py OUT_DIR"""
import json, sys, itertools
from pathlib import Path
import pandas as pd
out = Path(sys.argv[1]); P = ["P0", "P1", "P2", "P3", "P4"]; S = {p: pd.read_parquet(out / f"scoring_{p}.parquet") for p in P}
for p in P: S[p]["origin"] = S[p].origin.str.lower(); S[p]["h"] = S[p].h.astype(str).str.lower()
res = {"pairs": {}, "pools": {}}
for a, b in itertools.combinations(P, 2):
    oa, ob = set(S[a].origin), set(S[b].origin); ha, hb = set(S[a].h), set(S[b].h)
    res["pairs"][f"{a}-{b}"] = dict(shared_origins=len(oa & ob), shared_transactions=len(ha & hb))
for p in P:
    oo = set().union(*[set(S[q].origin) for q in P if q != p]); hh = set().union(*[set(S[q].h) for q in P if q != p])
    res["pools"][p] = dict(scoring_rows=int(len(S[p])), origins=int(S[p].origin.nunique()), origins_also_scored_elsewhere=int(len(set(S[p].origin) & oo)), rows_of_origins_scored_elsewhere=float(S[p].origin.isin(oo).mean()),
                           rows_whose_transaction_scored_elsewhere=float(S[p].h.isin(hh).mean()), transactions_scored_elsewhere=int(S[p].h.isin(hh).sum()))
allh = pd.concat([S[p].h for p in P]); vc = allh.value_counts(); res["all"] = dict(distinct_scoring_transactions=int(len(vc)), in_more_than_one_pool=int((vc > 1).sum()), share=float((vc > 1).mean()))
res["counts"] = {p: json.loads((out / f"counts_{p}.json").read_text()) for p in P}
(out / "counts.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("pairs", "pools", "all")}, indent=1))
