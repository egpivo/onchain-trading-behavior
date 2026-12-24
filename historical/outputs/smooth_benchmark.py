"""Test A development (issue #28), implementing analysis/test_a_dev/TEST_A_DEV_SPEC.md (frozen at 527c037, sha256 708e90fa...).
WETH/USDT 0.01%, TRAIN fits -> VAL scoring. Test outcomes are masked (asserted); no W_RES, no prospective data, no other pool.
Frozen engine (stage1a/model.py, run.py, rules.py) imported unchanged. Output: one aggregate JSON, no identifiers.
usage: python test_a_dev.py FRAME REFIT_PKL PRELOCK_JSON PER_ORIGIN_PARQUET OUT_JSON --loader SHIM_DIR"""
import argparse, hashlib, json, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln

from realdata.conditional_policy.stage1a import run as RN, model as M, rules as RU

SPEC_SHA = "708e90fae52696e7edfd8256f249dc12c9a152903965261a674fb550069ef007"
B, BOOT_SEED, LAM_A, LAM_D = 2000, 20261128, 3.0, 3.0
DF_GRID, LAM_GRID = (3, 4, 5), (0.3, 3.0)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Fixed(M.Problem):
    """the frozen Rule comparator: b1 structure with one-hot fixed groups (baselines.py), here on TRAIN estimation rows"""
    def __init__(self, D, idx, grp, K, **kw):
        super().__init__(D, idx, "b1", K=K, **kw); self.K = K
        self.sizes[3] = K * self.d * self.C1; self.sizes[4] = 0; self.gk = grp[self.o]

    def fg(self, th):
        gam, alp, bet, g, _ = self.unpack(th); base = self.base(gam, alp, bet)
        eta = base + np.einsum("nd,ndc->nc", self.Xc, g[self.gk]); ll, P = M._rowll(eta, self.y); G = self.Y1 - P
        pen = 0.5 * (self.lam_a * (alp ** 2).sum() + self.lam_b * (bet ** 2).sum() + self.lam_d * (g ** 2).sum())
        gg = np.stack([-(self.Xc[self.gk == k].T @ G[self.gk == k]) for k in range(self.K)]) + self.lam_d * g
        galp = -np.stack([np.bincount(self.o, G[:, c], self.n_o) for c in range(self.C1)], 1) + self.lam_a * alp
        return -ll.sum() + pen, np.concatenate([-G.sum(0), galp.ravel(), (-(self.X.T @ G) + self.lam_b * bet).ravel(), gg.ravel()])


class Smooth(M.Problem):
    """slopes on the selected centred-state coordinates vary smoothly with the origin's propensity: delta_o = sum_m S_m(p_o) Theta_m"""
    def __init__(self, D, idx, S, cols, lam_a, lam_b, lam_s):
        super().__init__(D, idx, "b1", K=1, lam_a=lam_a, lam_b=lam_b, lam_d=lam_s)
        assert self.C1 == 1
        self.cols = np.asarray(cols); self.Xs = self.Xc[:, self.cols]; self.Srow = S[self.o]
        self.K, self.d = S.shape[1], len(self.cols); self.sizes[3] = self.K * self.d * self.C1; self.sizes[4] = 0

    @staticmethod
    def add(G, Xs, Srow):
        return ((Srow @ G[:, :, 0]) * Xs).sum(1)[:, None]

    def fg(self, th):
        gam, alp, bet, G, _ = self.unpack(th); eta = self.base(gam, alp, bet) + self.add(G, self.Xs, self.Srow)
        ll, P = M._rowll(eta, self.y); R = self.Y1 - P
        pen = 0.5 * (self.lam_a * (alp ** 2).sum() + self.lam_b * (bet ** 2).sum() + self.lam_d * (G ** 2).sum())
        gG = (-((self.Srow * R[:, :1]).T @ self.Xs) + self.lam_d * G[:, :, 0])[:, :, None]
        galp = -np.stack([np.bincount(self.o, R[:, c], self.n_o) for c in range(self.C1)], 1) + self.lam_a * alp
        return -ll.sum() + pen, np.concatenate([-R.sum(0), galp.ravel(), (-(self.X.T @ R) + self.lam_b * bet).ravel(), gG.ravel()])


def lbfgs(pr, th0):
    t = time.time()
    res = minimize(pr.fg, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=M.MAXITER, maxcor=M.MAXCOR, ftol=M.FTOL, gtol=M.GTOL, maxfun=3 * M.MAXITER))
    return res, round(time.time() - t, 1)


def beta_binomial(x, n):
    """maximum marginal likelihood (mu, a) over origins with n >= 1"""
    k = n >= 1; x, n = x[k], n[k]
    nll = lambda v: -(betaln(x + np.exp(v[1]) / (1 + np.exp(-v[0])), n - x + np.exp(v[1]) / (1 + np.exp(v[0])))
                      - betaln(np.exp(v[1]) / (1 + np.exp(-v[0])), np.exp(v[1]) / (1 + np.exp(v[0])))).sum()
    r = minimize(nll, np.array([0.0, np.log(10.0)]), method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-10, maxiter=20000))
    mu, a = float(1 / (1 + np.exp(-r.x[0]))), float(np.exp(r.x[1]))
    return mu, a, bool(r.success), float(r.fun)


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("frame", "refit", "prelock", "per_origin", "out")]; ap.add_argument("--loader")
    a = ap.parse_args(); sys.path.insert(0, a.loader); from c import load
    spec_file = Path(__file__).resolve().parent / "TEST_A_DEV_SPEC.md"
    assert sha(spec_file) == SPEC_SHA, "specification differs from the frozen version"
    out = dict(spec_sha256=SPEC_SHA, script_sha256=sha(__file__), inputs={k: sha(getattr(a, k)) for k in ("frame", "refit", "prelock", "per_origin")},
               code={f: sha(Path(M.__file__).parent / f) for f in ("run.py", "model.py", "rules.py")}, workers=RN.WORKERS)
    R = load(a.refit); ctx = R["ctx"]; PL = json.load(open(a.prelock))["V2"]
    F = pd.read_parquet(a.frame)
    D, meta, _ = RN.prepare(F, "DIR", RN.Spec("primary"), None, unlock=False, fixed=ctx)
    assert not D.ymask[D.win == 2].any(), "test outcomes must be masked"
    Fk = F.loc[ctx["keep"], ["gap_bp", "GAP", "dir"]].reset_index(drop=True); del F
    tr, va = D.sets["train_fit"], D.sets["val"]
    out["rows"] = dict(n_origins=int(D.n_o), train_estimation_rows_capped=int(len(tr)), val_scoring_rows_uncapped=int(len(va)),
                       val_origins=int(len(np.unique(D.o[va]))))

    # ---- history (TRAIN estimation rows only)
    h = Fk.iloc[tr]; closes = np.where(h["dir"].to_numpy() == 1, h["gap_bp"].to_numpy() < 0, h["gap_bp"].to_numpy() > 0)
    q = np.abs(h["GAP"].to_numpy()) >= 1.0; o = D.o[tr]
    n_o = np.bincount(o[q], minlength=D.n_o).astype(float); x_o = np.bincount(o[q], closes[q].astype(float), D.n_o)
    mu, aa, ok_eb, nll = beta_binomial(x_o, n_o); p = (x_o + aa * mu) / (n_o + aa)
    grp = ((n_o >= 20) & (x_o >= 0.80 * n_o)).astype(int)
    out["history"] = dict(beta_binomial=dict(mu=mu, a=aa, converged=ok_eb, neg_loglik=nll), share_n0=float((n_o == 0).mean()),
                          share_n_lt_20=float((n_o < 20).mean()), n_quantiles=np.quantile(n_o, [.1, .25, .5, .75, .9]).tolist(),
                          p_quantiles=np.quantile(p, [.05, .25, .5, .75, .95]).tolist(), raw_share_quantiles_n_ge_20=np.quantile((x_o / np.maximum(n_o, 1))[n_o >= 20], [.05, .25, .5, .75, .95]).tolist(),
                          rule_marked=int(grp.sum()), rule_unmarked=int((grp == 0).sum()))

    # ---- frozen-protocol TRAIN fits in the pool (baseline, K2, K3) + integrity gates
    P = RN.Pool(D, Path(tempfile.mkdtemp()) / "D.pkl")
    try:
        b0 = P.run([("train_fit", "b0", 1, LAM_A, 1.0, 0, None)])[0]
        g1 = float(M.row_loglik(D, b0, va).sum()); ref = PL["lam_a_val_loglik"]["3.0"]
        cand = {c["K"]: c for c in PL["candidates"] if c["lam_d"] == LAM_D and c["K"] in (2, 3)}
        tasks = [("train_fit", "b1", K, LAM_A, LAM_D, s["seed"], RN.init_of(b0)) for K in (2, 3) for s in cand[K]["seeds"]]
        fits = P.run(tasks)
    finally:
        P.close()
    best = {}
    for K in (2, 3):
        fk = [f for f in fits if f["K"] == K]; cos, ari, ok = RU.stability(fk); best[K] = ok[0] if ok else min(fk, key=lambda f: f["obj"])
    gates = dict(G1_baseline_val_loglik=dict(replay=g1, prelock=ref, bitwise=g1 == ref, abs_diff=abs(g1 - ref)))
    for K in (2, 3):
        dv = M.gain(*RN.score(D, best[K], b0, va)); gates[f"G2_K{K}_delta_val"] = dict(replay=dv, prelock=cand[K]["delta_val"], bitwise=dv == cand[K]["delta_val"], abs_diff=abs(dv - cand[K]["delta_val"]))
    gates["G3_converged"] = dict(b0=b0["converged"], **{f"K{K}_best": best[K]["converged"] for K in (2, 3)})
    out["gates"] = gates
    if not (gates["G1_baseline_val_loglik"]["abs_diff"] < 1e-6 and all(gates[f"G2_K{K}_delta_val"]["abs_diff"] < 1e-9 for K in (2, 3))):
        out["status"] = "STOPPED_AT_INTEGRITY_GATE"; Path(a.out).write_text(json.dumps(out, indent=1, default=float)); print("STOPPED: gates"); sys.exit(2)

    # ---- per-origin VAL log-likelihoods for every model on the same rows
    ov = D.o[va]; c = np.bincount(ov, minlength=D.n_o).astype(float)
    def per_origin(ll):
        return np.bincount(ov, ll, D.n_o)
    LL = {"shared": per_origin(M.row_loglik(D, b0, va)), "K2": per_origin(M.row_loglik(D, best[2], va)), "K3": per_origin(M.row_loglik(D, best[3], va))}
    fitinfo = {"shared": dict(obj=b0["obj"], converged=b0["converged"], nit=b0["nit"], params_delta=0),
               "K2": dict(obj=best[2]["obj"], converged=best[2]["converged"], nit=best[2]["nit"], params_delta=2 * 7 + 1, pi=best[2]["pi"].tolist()),
               "K3": dict(obj=best[3]["obj"], converged=best[3]["converged"], nit=best[3]["nit"], params_delta=3 * 7 + 2, pi=best[3]["pi"].tolist())}

    # Rule (frozen comparator structure, TRAIN-history groups, frozen initialisation convention)
    pr = Fixed(D, tr, grp, 2, lam_a=LAM_A, lam_b=RU.LAM_B, lam_d=LAM_D)
    res, secs = lbfgs(pr, pr.x0(RN.init_of(b0), seed=0)[:sum(pr.sizes)]); gam, alp, bet, g, _ = pr.unpack(res.x)
    Fr = dict(kind="b1", K=2, gam=gam, alp=alp, bet=bet, sbar=pr.sbar, g=g, gbar=np.zeros_like(g[0]), r=np.eye(2)[grp])
    LL["rule"] = per_origin(M.row_loglik(D, Fr, va)); fitinfo["rule"] = dict(obj=float(res.fun), converged=bool(res.success), nit=int(res.nit), secs=secs, params_delta=14)

    # Smooth-Gap / Smooth-All grids
    jg = D.feature_names.index("GAP"); xc_va = D.Z[va]; grid = {}
    for name, cols in (("smooth_gap", [jg]), ("smooth_all", list(range(D.Z.shape[1])))):
        rows = []
        for df in DF_GRID:
            kn = np.quantile(p, np.linspace(0.05, 0.95, df + 1)); Bs = M.ns_basis(p, kn); Bs = (Bs - Bs.mean(0)) / Bs.std(0)
            S = np.column_stack([np.ones(D.n_o), Bs])
            for lam in LAM_GRID:
                pr = Smooth(D, tr, S, cols, LAM_A, RU.LAM_B, lam); th0 = pr.x0(RN.init_of(b0), seed=0)[:sum(pr.sizes)]
                i0 = sum(pr.sizes[:3]); th0[i0:i0 + pr.sizes[3]] = 0.0
                res, secs = lbfgs(pr, th0); gam, alp, bet, G, _ = pr.unpack(res.x)
                base = gam[None, :] + alp[ov] + D.Xb[va] @ bet
                eta = base + Smooth.add(G, (xc_va - pr.sbar[ov])[:, pr.cols], S[ov]); ll = M._rowll(eta, D.y[va])[0]
                L = per_origin(ll)
                rows.append(dict(df=df, lam=lam, obj=float(res.fun), converged=bool(res.success), nit=int(res.nit), secs=secs,
                                 params_delta=int(S.shape[1] * len(cols)), val_loglik=float(L.sum()), val_gain_vs_shared=float((L - LL["shared"]).sum() / c.sum()), _L=L))
        sel = max(rows, key=lambda r: r["val_loglik"]); LL[name] = sel["_L"]
        fitinfo[name] = {k: v for k, v in sel.items() if k != "_L"}
        grid[name] = [{k: v for k, v in r.items() if k != "_L"} for r in rows]
    out["fits"] = fitinfo; out["smooth_grid"] = grid

    # ---- paired operator-clustered bootstrap on identical rows (one draw set for everything)
    po = pd.read_parquet(a.per_origin); m = dict(zip(po["origin"], po["operator"])); ops = np.array([m[x] for x in ctx["origins"]], dtype=object)
    keep = c > 0; codes, uniq = pd.factorize(ops[keep]); G_ = len(uniq)
    Cop = np.bincount(codes, c[keep], G_); Lop = {k: np.bincount(codes, v[keep], G_) for k, v in LL.items()}
    rng = np.random.default_rng(BOOT_SEED); W = np.stack([np.bincount(rng.integers(0, G_, G_), minlength=G_) for _ in range(B)]).astype(float)
    ci = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    def contrast(x, y):
        d = Lop[x] - Lop[y]; v = d / Cop
        sw = (W @ d) / (W @ Cop); oe = (W @ v) / W.sum(1)
        return dict(swap_weighted=float(d.sum() / Cop.sum()), swap_weighted_ci95=ci(sw), operator_equal=float(v.mean()), operator_equal_ci95=ci(oe), _sw=sw, _oe=oe)
    pairs = [("K3", "smooth_gap"), ("smooth_gap", "rule"), ("K3", "smooth_all"), ("smooth_all", "smooth_gap"), ("K3", "K2"), ("K3", "rule"),
             ("K2", "smooth_gap"), ("K2", "rule"), ("smooth_all", "rule")] + [(k, "shared") for k in ("rule", "smooth_gap", "smooth_all", "K2", "K3")]
    C = {f"{x}-{y}": contrast(x, y) for x, y in pairs}
    clos = {}
    for w in ("sw", "oe"):
        num, den = C["smooth_gap-rule"]["_" + w], C["K3-rule"]["_" + w]; pt_n = C["smooth_gap-rule"]["swap_weighted" if w == "sw" else "operator_equal"]
        pt_d = C["K3-rule"]["swap_weighted" if w == "sw" else "operator_equal"]; dl = ci(den)
        stable = pt_d > 0 and dl[0] > 0.25 * pt_d
        clos["swap_weighted" if w == "sw" else "operator_equal"] = dict(point=float(pt_n / pt_d) if pt_d != 0 else None, ci95=ci(num / den) if stable else None,
                                                                       denominator=float(pt_d), denominator_ci95=dl, share_denominator_le_0=float((den <= 0).mean()), stable=bool(stable))
        n2, d2 = C["smooth_all-rule"]["_" + w], den
        clos[("swap_weighted" if w == "sw" else "operator_equal") + "_smooth_all"] = dict(point=float(C["smooth_all-rule"]["swap_weighted" if w == "sw" else "operator_equal"] / pt_d) if pt_d != 0 else None,
                                                                                         ci95=ci(n2 / d2) if stable else None, stable=bool(stable))
    out["contrasts"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in C.items()}
    out["closure"] = clos; out["bootstrap"] = dict(B=B, seed=BOOT_SEED, cluster="operator proxy (stored mapping)", clusters=int(G_), rows=int(c.sum()))

    def read(sw, oe):
        lo_s, lo_o = sw["swap_weighted_ci95"][0], oe["operator_equal_ci95"][0]
        f = lambda pt, lo, hi: ("positive residual, practically material point estimate" if pt >= 0.010 and lo > 0 else
                                "residual below materiality (upper bound < 0.010)" if hi < 0.010 else "not classified")
        return dict(swap_weighted=f(sw["swap_weighted"], lo_s, sw["swap_weighted_ci95"][1]), operator_equal=f(oe["operator_equal"], lo_o, oe["operator_equal_ci95"][1]))
    r = read(out["contrasts"]["K3-smooth_gap"], out["contrasts"]["K3-smooth_gap"])
    cl = clos["swap_weighted"]
    r["smooth_gap_recovers_most"] = bool(cl["stable"] and cl["point"] is not None and cl["point"] >= 0.80 and out["contrasts"]["K3-smooth_gap"]["swap_weighted_ci95"][1] < 0.010)
    r["swap_vs_operator_differ"] = r["swap_weighted"] != r["operator_equal"]
    out["reading"] = r; out["status"] = "DONE"; out["label"] = "DEVELOPMENT evidence on VAL (already used for latent-K selection and for Smooth tuning); not confirmation"
    Path(a.out).write_text(json.dumps(out, indent=1, default=float)); print("DONE", json.dumps(r))


if __name__ == "__main__":
    main()
