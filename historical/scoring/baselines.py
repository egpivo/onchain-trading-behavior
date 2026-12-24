# Pre-specified observable baselines (PROTOCOL_BASELINES_P0.md), authorized 2026-11-11.
# The class model (b1) is NOT refitted. Each baseline has the class model's exact structure
# (shared base + per-origin intercept + group-specific deviation g_k on within-origin centred states),
# but each origin's group is FIXED by an observable instead of learned.
# usage: CP1A_FRAME=<frame> python baselines.py <pool> <run_dir> <out.json>
import json, pickle, sys
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from realdata.conditional_policy.stage1a import run as RN, model as M, rules as RU

pool, run_dir, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
F = pd.read_parquet(RN.FRAME); a = "DIR"; edges = RN.train_edges(F, a)
R = pickle.load(open(run_dir / f"refit_{a}.pkl", "rb")); rf = R["refit"]
D, meta, ctx = RN.prepare(F, a, RN.Spec("primary"), edges, unlock=True, fixed=R["ctx"])
Fk = F.loc[ctx["keep"], ["usd", "gap_bp", "GAP", "dir"]].reset_index(drop=True); del F
fit_idx, test_idx = D.sets["wexp_fit"], D.sets["wres"]
d_re = M.gain(*RN.score(D, rf["b1"], rf["b0"], test_idx))
stored = json.load(open(run_dir / "wres_results.json"))[a]
assert abs(d_re - stored["D"]) < 1e-9, (d_re, stored["D"])

# ---------------- observable groups, from fitting-window rows only
o_fit = D.o[fit_idx]; fr = Fk.iloc[fit_idx].assign(o=o_fit)
med_usd = fr.groupby("o").usd.median()
# gap-closing: buying ETH (dir=1) closes the gap when the pool ETH price is below the CEX price (gap_bp < 0)
fr["closes"] = np.where(fr.dir.to_numpy() == 1, fr.gap_bp.to_numpy() < 0, fr.gap_bp.to_numpy() > 0)
big = fr[np.abs(fr.GAP) >= 1.0]; arb_n = big.groupby("o").size(); arb_share = big.groupby("o").closes.mean()
sign_check = float(fr.closes[np.abs(fr.GAP) >= 1.0].mean())        # should be > 0.5 if the sign convention is right

def groups(kind):
    g = np.full(D.n_o, -1)
    if kind == "B1_size2":
        g[med_usd.index] = (med_usd.to_numpy() > np.median(med_usd.to_numpy())).astype(int)
    elif kind == "B1_size4":
        g[med_usd.index] = np.searchsorted(np.quantile(med_usd.to_numpy(), [.25, .5, .75]), med_usd.to_numpy(), side="right")
    elif kind == "B2_arb":
        g[med_usd.index] = 0
        ok = arb_n.index[(arb_n >= 20).to_numpy() & (arb_share.reindex(arb_n.index) >= 0.80).to_numpy()]
        g[ok] = 1
    return g

class Fixed(M.Problem):
    """b1 structure with responsibilities fixed to a one-hot observable group (unseen origins: group shares)"""
    def __init__(self, grp, K, **kw):
        super().__init__(D, fit_idx, "b1", K=K, **kw); self.K = K
        self.sizes[3] = K * self.d * self.C1; self.sizes[4] = 0
        self.gk = grp[self.o]
    def fg(self, th):
        gam, alp, bet, g, _ = self.unpack(th); base = self.base(gam, alp, bet)
        eta = base + np.einsum("nd,ndc->nc", self.Xc, g[self.gk])
        ll, P = M._rowll(eta, self.y); G = self.Y1 - P
        pen = 0.5 * (self.lam_a * (alp ** 2).sum() + self.lam_b * (bet ** 2).sum() + self.lam_d * (g ** 2).sum())
        gg = np.stack([-(self.Xc[self.gk == k].T @ G[self.gk == k]) for k in range(self.K)]) + self.lam_d * g
        galp = -np.stack([np.bincount(self.o, G[:, c], self.n_o) for c in range(self.C1)], 1) + self.lam_a * alp
        return -ll.sum() + pen, np.concatenate([-G.sum(0), galp.ravel(), (-(self.X.T @ G) + self.lam_b * bet).ravel(), gg.ravel()])

def fit_fixed(kind):
    grp = groups(kind); K = int(grp.max()) + 1; b1 = rf["b1"]
    shares = np.bincount(grp[grp >= 0], minlength=K) / (grp >= 0).sum()
    pr = Fixed(np.maximum(grp, 0), K, lam_a=b1["lam_a"], lam_b=b1["lam_b"], lam_d=b1["lam_d"])
    th0 = pr.x0((rf["b0"]["gam"], rf["b0"]["alp"], rf["b0"]["bet"]), seed=0)[:sum(pr.sizes)]
    res = minimize(pr.fg, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=M.MAXITER, maxcor=M.MAXCOR, ftol=M.FTOL, gtol=M.GTOL))
    gam, alp, bet, g, _ = pr.unpack(res.x)
    r = np.tile(shares, (D.n_o, 1)); seen = grp >= 0; r[seen] = np.eye(K)[grp[seen]]
    Fb = dict(kind="b1", K=K, gam=gam, alp=alp, bet=bet, sbar=pr.sbar, g=g, gbar=np.zeros_like(g[0]), r=r)
    return Fb, grp, dict(converged=bool(res.success), nit=int(res.nit), group_origins=np.bincount(grp[seen], minlength=K).tolist())

y = D.y[test_idx].astype(int); s, c = RN.score(D, rf["b1"], rf["b0"], test_idx)
lo = M.boot_lo(s, c, 2000, 0.05, RU.seed_for("baselines", pool))[0]
def acc(Fm):
    ll = M.row_loglik(D, Fm, test_idx); p = np.where(y == 1, np.exp(ll), 1 - np.exp(ll))
    return dict(accuracy=float(((p > .5) == (y == 1)).mean()), brier=float(((p - y) ** 2).mean()))

def ari(a_, b_):
    from math import comb
    t = pd.crosstab(a_, b_).to_numpy(); n = t.sum()
    sij = sum(comb(int(x), 2) for x in t.ravel()); sa = sum(comb(int(x), 2) for x in t.sum(1)); sb = sum(comb(int(x), 2) for x in t.sum(0))
    e = sa * sb / comb(int(n), 2); return float((sij - e) / (0.5 * (sa + sb) - e))

cls_map = rf["b1"]["r"].argmax(1); seen_o = np.unique(D.o[fit_idx])
res = dict(pool=pool, test_rows=int(len(test_idx)), D_class=d_re, D_class_boot_lo=float(lo),
           gap_closing_share_when_absGAP_ge_1=sign_check, class_model=acc(rf["b1"]), baseline=acc(rf["b0"]), baselines={})
for kind in ("B1_size2", "B1_size4", "B2_arb"):
    Fb, grp, info = fit_fixed(kind)
    dB = M.gain(*RN.score(D, Fb, rf["b0"], test_idx))
    so = seen_o[grp[seen_o] >= 0]
    res["baselines"][kind] = dict(D=dB, ratio_to_D_class=dB / d_re, **acc(Fb), **info,
                                  crosstab_class_by_group=pd.crosstab(cls_map[so], grp[so]).to_numpy().tolist(), ARI=ari(cls_map[so], grp[so]))
    res["baselines"][kind]["reading"] = ("observable explains most (>=0.8 x D_class)" if dB >= 0.8 * d_re
                                         else "class model above observable (D_B below bootstrap lower bound)" if dB < lo else "inconclusive")
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))
