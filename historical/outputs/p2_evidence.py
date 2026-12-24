"""WETH/USDT 0.01% exploratory evidence package (P2_EXPLORATORY_SPEC.md, frozen at aa3a918). One run. Frozen V1 code imported, never edited.
usage: cd <code root> && CP1A_FRAME=inputs/frames/P2_frame.parquet CP1A_WORKERS=6 PYTHONPATH=. python p2_evidence.py RUN_DIR OUT_DIR"""
import hashlib, json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.optimize import minimize
from realdata.conditional_policy.stage1a import run as RN, model as M, rules as RU

PUBLIC = {'0xef1c6e67703c7bd7107eed8303fbe6ec2554bf6b', '0x76d631990d505e4e5b432eedb852a60897824d68', '0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad', '0x66a9893cc07d91d95644aedd05d03f95e1dba8af',
          '0x4c82d1fbfe28c977cbb58d8c7ff8fcf9f70a2cca', '0x23617e59a5925b2a4bf75d73ff6711cd0b29de85', '0xe592427a0aece92de3edee1f18e0157c05861564', '0x68b3465833fb72a70ecdf485e0e4c7bd8665fc45',
          '0x111111125421ca6dc452d289314280a0f8842a65', '0xdef1c0ded9bec7f1a1670819833240f027b25eff', '0x9008d19f58aabd9ed0d60971565aa8510560ab41', '0x00000011f84b9aa48e5f8aa8b9897600006289be',
          '0x0000000015757c461808ea25eb309638b62681cf', '0x6000da47483062a0d734ba3dc7576ce6a0b645c4', '0x1111111254eeb25477b68fb85ed929f73a960582'}
A = "DIR"; TAUS = (0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70); NB = 2000; T1 = 1790812800
STORED_D, STORED_RULE = 0.11761099241936901, 0.06444368511086254
PARENTS = Path("inputs/inputs/P2/parents.parquet"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class Fixed(M.Problem):
    """the class model's structure with each origin's group fixed (baselines.py, unchanged logic)"""
    def __init__(self, D, fit_idx, grp, K, **kw):
        super().__init__(D, fit_idx, "b1", K=K, **kw); self.K = K
        self.sizes[3] = K * self.d * self.C1; self.sizes[4] = 0; self.gk = grp[self.o]

    def fg(self, th):
        gam, alp, bet, g, _ = self.unpack(th); base = self.base(gam, alp, bet)
        eta = base + np.einsum("nd,ndc->nc", self.Xc, g[self.gk])
        ll, P = M._rowll(eta, self.y); G = self.Y1 - P
        pen = 0.5 * (self.lam_a * (alp ** 2).sum() + self.lam_b * (bet ** 2).sum() + self.lam_d * (g ** 2).sum())
        gg = np.stack([-(self.Xc[self.gk == k].T @ G[self.gk == k]) for k in range(self.K)]) + self.lam_d * g
        galp = -np.stack([np.bincount(self.o, G[:, c], self.n_o) for c in range(self.C1)], 1) + self.lam_a * alp
        return -ll.sum() + pen, np.concatenate([-G.sum(0), galp.ravel(), (-(self.X.T @ G) + self.lam_b * bet).ravel(), gg.ravel()])


def fit_rule(D, fit_idx, grp, b0, lam_a, lam_b, lam_d):
    K = int(grp.max()) + 1; seen = grp >= 0; shares = np.bincount(grp[seen], minlength=K) / seen.sum()
    pr = Fixed(D, fit_idx, np.maximum(grp, 0), K, lam_a=lam_a, lam_b=lam_b, lam_d=lam_d)
    th0 = pr.x0((b0["gam"], b0["alp"], b0["bet"]), seed=0)[:sum(pr.sizes)]
    res = minimize(pr.fg, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=M.MAXITER, maxcor=M.MAXCOR, ftol=M.FTOL, gtol=M.GTOL))
    gam, alp, bet, g, _ = pr.unpack(res.x); r = np.tile(shares, (D.n_o, 1)); r[seen] = np.eye(K)[grp[seen]]
    return dict(kind="b1", K=K, gam=gam, alp=alp, bet=bet, sbar=pr.sbar, g=g, gbar=np.zeros_like(g[0]), r=r), dict(converged=bool(res.success), nit=int(res.nit), group_origins=np.bincount(grp[seen], minlength=K).tolist())


def contrast(la, lb, o, n_o, op, seed):
    """paired contrast with origin- and operator-clustered SE and 95% percentile bootstrap intervals"""
    s = np.bincount(o, la - lb, n_o); c = np.bincount(o, minlength=n_o).astype(float); out = dict(D=M.gain(s, c), rows=int(c.sum()))
    so = np.bincount(op, s); co = np.bincount(op, c)
    for nm, (ss, cc) in (("origin", (s, c)), ("operator", (so, co))):
        _, b = M.boot_lo(ss, cc, NB, 0.025, seed); out[nm] = dict(clusters=int((cc > 0).sum()), se=M.cluster_se(ss, cc), ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))], share_boot_le_0=float((b <= 0).mean()))
    return out, s, c


def main(run_dir, out):
    run_dir, out = Path(run_dir), Path(out); out.mkdir(parents=True, exist_ok=False); t0 = time.time()
    RES = dict(spec_commit="aa3a918", spec_sha256="af180a0735856c35cd5e7ac1c9c50d23c60e2f74cc4b0d3339dea3e9799efd63", started=RN.utc(), status="exploratory",
               sha256={str(p): sha(p) for p in (RN.FRAME, run_dir / "refit_DIR.pkl", PARENTS, Path(__file__))}, v1_code_sha256=RN.code_hash())
    F = pd.read_parquet(RN.FRAME); assert F.ts.max() < T1; edges = RN.train_edges(F, A)
    R = pickle.load(open(run_dir / f"refit_{A}.pkl", "rb")); rf = R["refit"]; la = R["la"]; sel = R["sel"]; assert sel == dict(K=3, lam_d=3.0) and la == 3.0, (sel, la)
    D, meta, ctx = RN.prepare(F, A, RN.Spec("primary"), edges, unlock=True, fixed=R["ctx"]); keep = ctx["keep"]
    fit_idx, test_idx = D.sets["wexp_fit"], D.sets["wres"]; o = D.o[test_idx]; y = D.y[test_idx].astype(int); n_o = D.n_o
    d_re = M.gain(*RN.score(D, rf["b1"], rf["b0"], test_idx)); RES["check_class_gain"] = dict(stored=STORED_D, recomputed=d_re, ok=bool(abs(d_re - STORED_D) < 1e-9))
    assert RES["check_class_gain"]["ok"], RES["check_class_gain"]
    # ---- observable groups (fitting rows only), as baselines.py
    Fk = F.loc[keep, ["h", "usd", "gap_bp", "GAP", "dir", "origin", "win"]].reset_index(drop=True)
    fr = Fk.iloc[fit_idx].assign(o=D.o[fit_idx]); fr["closes"] = np.where(fr["dir"].to_numpy() == 1, fr.gap_bp.to_numpy() < 0, fr.gap_bp.to_numpy() > 0)
    big = fr[np.abs(fr.GAP) >= 1.0]; arb_n = big.groupby("o").size(); arb_share = big.groupby("o").closes.mean()
    grp = np.full(n_o, -1); grp[np.unique(fr.o.to_numpy())] = 0; ok = arb_n.index[(arb_n >= 20).to_numpy() & (arb_share.reindex(arb_n.index) >= 0.80).to_numpy()]; grp[ok] = 1
    b1 = rf["b1"]; rule, rinfo = fit_rule(D, fit_idx, grp, rf["b0"], b1["lam_a"], b1["lam_b"], b1["lam_d"])
    d_rule = M.gain(*RN.score(D, rule, rf["b0"], test_idx)); RES["check_rule_gain"] = dict(stored=STORED_RULE, recomputed=d_rule, ok=bool(abs(d_rule - STORED_RULE) < 1e-6), **rinfo)
    log("checks", json.dumps(RES["check_class_gain"]), json.dumps(RES["check_rule_gain"]))
    if not RES["check_rule_gain"]["ok"]:
        (out / "p2_evidence.json").write_text(json.dumps(dict(RES, stopped="rule comparator did not reproduce"), indent=1)); log("STOPPED"); sys.exit(2)
    # ---- operators (development-pool rule, this pool)
    T = pq.read_table(PARENTS, columns=["h", "tx_to", "ts"], filters=[("ts", "<", T1)]).to_pandas()[["h", "tx_to"]]
    Kf = Fk.loc[Fk.win <= 1, ["h", "origin"]].merge(T, on="h", how="left"); del T
    main_to = Kf.groupby("origin").tx_to.agg(lambda s: s.value_counts().index[0] if s.notna().any() else None); cnt = main_to[~main_to.isin(PUBLIC)].value_counts()
    fitted = list(ctx["origins"]); opn = pd.Series({a: ("c:" + t if (t is not None and t not in PUBLIC and cnt.get(t, 0) >= 2) else a) for a, t in main_to.items()}).reindex(fitted)
    opn = opn.fillna(pd.Series(fitted, index=fitted)); op_code, op_names = pd.factorize(opn.to_numpy()); vc = pd.Series(op_code).value_counts()
    RES["operators"] = dict(addresses=len(fitted), operators=int(len(op_names)), merged_groups=int((vc >= 2).sum()), largest=[int(x) for x in vc.head(12).to_list()], groups_ge10=int((vc >= 10).sum()))
    # ---- K = 2 (the original validated candidate; six seeds; frozen stability rule)
    P = RN.Pool(D, out / "_design.pkl")
    f2 = P.run([("wexp_fit", "b1", 2, la, 3.0, RU.seed_for(A, "wexp", 2, 3.0, s), RN.init_of(rf["b0"])) for s in range(RU.N_SEEDS)]); P.close()
    cos, ari, okf = RU.stability(f2); k2 = okf[0] if okf else min(f2, key=lambda f: f["obj"]); st = M.class_stats(k2); row = dict(K=2, cos=cos, ari=ari, n_converged=len(okf), **st); ok3, fail3 = RU.structural_ok(row)
    j = list(ctx["used"]).index("GAP")
    RES["k2"] = dict(row, structural_ok=ok3, failed=fail3, seeds=RN.seeds_info(f2), lam_a=la, lam_d=3.0, class_term_gap=(k2["g"][:, j, 0] + k2["gbar"][j, 0]).tolist(),
                     crosstab_k2_by_rule=pd.crosstab(k2["r"].argmax(1)[grp >= 0], grp[grp >= 0]).to_numpy().tolist(), crosstab_k2_by_k3=pd.crosstab(k2["r"].argmax(1), b1["r"].argmax(1)).to_numpy().tolist())
    log("k2", json.dumps({k: RES["k2"][k] for k in ("cos", "ari", "n_converged", "pi", "map_origins", "structural_ok", "failed")}))
    with open(out / "k2_fit.pkl", "wb") as f:
        pickle.dump(k2, f, protocol=5)
    # ---- row log-likelihoods, contrasts
    Ms = dict(intercept=rf["mint"], shared=rf["b0"], richer=rf["b0p"], rule=rule, k2=k2, k3=b1); LL = {k: M.row_loglik(D, v, test_idx) for k, v in Ms.items()}
    per = pd.DataFrame(dict(origin=fitted, operator=opn.to_numpy(), group=grp, k3_class=b1["r"].argmax(1), k2_class=k2["r"].argmax(1)))
    def cmp(a, b, LLx=LL):
        r, s, c = contrast(LLx[a], LLx[b], o, n_o, op_code, RU.seed_for("tung_p2", a, b)); per[f"s_{a}_minus_{b}"] = s; per["rows"] = c; return r
    RES["contrasts"] = {f"{a}_minus_{b}": cmp(a, b) for a, b in (("k3", "rule"), ("k3", "shared"), ("k3", "richer"), ("rule", "shared"), ("richer", "shared"), ("k2", "rule"), ("k2", "shared"), ("k3", "k2"))}
    RES["ratio_k2_to_k3_advantage_over_rule"] = RES["contrasts"]["k2_minus_rule"]["D"] / RES["contrasts"]["k3_minus_rule"]["D"]
    s = per["s_k3_minus_rule"].to_numpy(); c = per["rows"].to_numpy(); order = vc.index.to_list(); dl = {}
    for nm, drop in (("largest", order[:1]), ("three_largest", order[:3]), ("all_ge10_addresses", [k for k in order if vc[k] >= 10])):
        m = ~np.isin(op_code, drop); dl[nm] = dict(D=M.gain(s[m], c[m]), rows=int(c[m].sum()), operators_dropped=len(drop))
    RES["k3_minus_rule_leave_out"] = dl
    so = np.bincount(op_code, np.abs(s)); RES["k3_minus_rule_concentration"] = dict(neff_operators_by_rows=float(np.bincount(op_code, c).sum() ** 2 / (np.bincount(op_code, c) ** 2).sum()), largest_operator_row_share=float(np.bincount(op_code, c).max() / c.sum()),
                                                                                    largest_operator_share_of_abs_score=float(so.max() / so.sum()))
    log("contrasts", json.dumps({k: (round(v["D"], 5), [round(x, 5) for x in v["origin"]["ci95"]], [round(x, 5) for x in v["operator"]["ci95"]]) for k, v in RES["contrasts"].items()}))
    # ---- thresholds
    acc = {}
    for k, ll in LL.items():
        p1 = np.where(y == 1, np.exp(ll), 1 - np.exp(ll))
        acc[k] = dict(accuracy={f"{t:.2f}": float(((p1 >= t) == (y == 1)).mean()) for t in TAUS}, log_loss=float(-ll.mean()), brier=float(((p1 - y) ** 2).mean()), p_quantiles=dict(zip(("q05", "q25", "q50", "q75", "q95"), np.quantile(p1, [.05, .25, .5, .75, .95]).tolist())))
    RES["thresholds"] = dict(models=acc, buy_rate=float(y.mean()), majority_accuracy=float(max(y.mean(), 1 - y.mean())), taus=TAUS)
    dj = lambda x: x.tolist() if hasattr(x, "tolist") else str(x)
    per.to_parquet(out / "per_origin_sections_1_to_3.parquet"); (out / "p2_evidence_sections_1_to_3.json").write_text(json.dumps(RES, indent=1, default=dj)); log("sections 1 to 3 saved")
    # ---- prior-swap size
    ns = ~F.solver.to_numpy(bool) & (F.usd.to_numpy(float) > 0) & F.origin.isin(set(fitted)).to_numpy()
    G = F.loc[ns, ["origin", "b", "ti", "usd"]].copy(); G["lu"] = np.log(G.usd.to_numpy(float)); G = G.sort_values(["origin", "b", "ti"], kind="stable")
    G["psz"] = G.groupby("origin", sort=False).lu.transform(lambda v: v.shift(1).rolling(20, min_periods=1).median())
    F["PSZ"] = np.nan; F.loc[G.index, "PSZ"] = G.psz.to_numpy(); del G
    kt = keep & (F.win.to_numpy() == 0); fill = float(np.nanmedian(F.PSZ.to_numpy()[kt])); miss = keep & ~np.isfinite(F.PSZ.to_numpy())
    RES["psz"] = dict(fill_value=fill, kept_rows_without_previous_swap=int(miss.sum()), share=float(miss.sum() / keep.sum()), share_in_scoring_rows=float((miss & (F.win.to_numpy() == 2)).sum() / (keep & (F.win.to_numpy() == 2)).sum()))
    F.loc[miss, "PSZ"] = fill
    spec = RN.Spec("psz", features=tuple(RU.FEATURES) + ("PSZ",), primary_rows=True)
    D2, meta2, ctx2 = RN.prepare(F, A, spec, edges, unlock=True, primary_keep=keep)
    same = bool((ctx2["keep"] == keep).all() and list(ctx2["origins"]) == fitted); RES["psz"].update(used=ctx2["used"], dropped=ctx2["dropped"], same_rows_and_origins=same)
    if "PSZ" not in ctx2["used"] or not same:
        RES["psz"]["stopped"] = "PSZ dropped by the screen or the sample changed"; log("PSZ section stopped", json.dumps(RES["psz"]))
    else:
        D2.cap = D.cap.copy(); D2.sets = RN.index_sets(D2); assert all(np.array_equal(D2.sets[k], D.sets[k]) for k in ("wexp_fit", "wres")) and np.array_equal(D2.o, D.o) and np.array_equal(D2.y, D.y)
        P2 = RN.Pool(D2, out / "_design_psz.pkl"); b0s = P2.run([("wexp_fit", "b0", 1, la, 1.0, 0, None)])[0]
        f3 = P2.run([("wexp_fit", "b1", 3, la, 3.0, RU.seed_for(A, "psz", "wexp", s), RN.init_of(b0s)) for s in range(RU.N_SEEDS)]); P2.close()
        cos3, ari3, ok3f = RU.stability(f3); k3s = ok3f[0] if ok3f else min(f3, key=lambda f: f["obj"]); st3 = M.class_stats(k3s)
        rule_s, rinfo_s = fit_rule(D2, fit_idx, grp, b0s, la, RU.LAM_B, 3.0); jp = list(ctx2["used"]).index("PSZ"); jg = list(ctx2["used"]).index("GAP")
        LL2 = dict(shared_psz=M.row_loglik(D2, b0s, test_idx), rule_psz=M.row_loglik(D2, rule_s, test_idx), k3_psz=M.row_loglik(D2, k3s, test_idx), shared=LL["shared"], k3=LL["k3"], rule=LL["rule"])
        RES["psz"].update(b0=dict(converged=b0s["converged"], nit=b0s["nit"]), k3=dict(cos=cos3, ari=ari3, n_converged=len(ok3f), **st3, seeds=RN.seeds_info(f3), class_term_gap=(k3s["g"][:, jg, 0] + k3s["gbar"][jg, 0]).tolist(),
                                                                                    class_term_psz=(k3s["g"][:, jp, 0] + k3s["gbar"][jp, 0]).tolist(), ari_with_stored_k3=float(RN.R1.ari(k3s["r"].argmax(1), b1["r"].argmax(1)))), rule=rinfo_s,
                          contrasts={f"{a}_minus_{b}": cmp(a, b, LL2) for a, b in (("k3_psz", "shared_psz"), ("k3_psz", "rule_psz"), ("rule_psz", "shared_psz"), ("shared_psz", "shared"), ("k3_psz", "k3"), ("rule_psz", "rule"))})
        accs = {}
        for k in ("shared_psz", "rule_psz", "k3_psz"):
            p1 = np.where(y == 1, np.exp(LL2[k]), 1 - np.exp(LL2[k])); accs[k] = dict(accuracy_050=float(((p1 >= .5) == (y == 1)).mean()), log_loss=float(-LL2[k].mean()), brier=float(((p1 - y) ** 2).mean()))
        RES["psz"]["scores"] = accs
        log("psz", json.dumps({k: (round(v["D"], 5), [round(x, 5) for x in v["origin"]["ci95"]], [round(x, 5) for x in v["operator"]["ci95"]]) for k, v in RES["psz"]["contrasts"].items()}))
    per.to_parquet(out / "per_origin.parquet"); RES["runtime_s"] = round(time.time() - t0, 1); RES["finished"] = RN.utc()
    (out / "p2_evidence.json").write_text(json.dumps(RES, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))); (out / "DONE").write_text("done"); log("DONE", RES["runtime_s"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
