"""WETH/USDT 0.01% economic diagnostics (P2_ECONOMIC_SPEC.md, frozen at 4e19bd4). Descriptive, one pass, no latent fit.
usage: cd <code root> && CP1A_FRAME=inputs/frames/P2_frame.parquet PYTHONPATH=.:<output dir> python p2_economics.py RUN_DIR K2_PKL OUT_DIR"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from realdata.conditional_policy.stage1a import run as RN, model as M, rules as RU
import p2_evidence as PE

A = "DIR"; T1 = 1790812800
SIGNED = [-np.inf, -5, -2, -1, 0, 1, 2, 5, np.inf]; SLAB = ["<=-5", "(-5,-2]", "(-2,-1]", "(-1,0)", "(0,1)", "[1,2)", "[2,5)", ">=5"]
ABSE = [0, 1, 2, 5, np.inf]; ALAB = ["<1", "[1,2)", "[2,5)", ">=5"]


def q(x, ps=(.1, .25, .5, .75, .9)):
    x = np.asarray(x, float); return {str(p): float(np.quantile(x, p)) for p in ps} if len(x) else None


def main(run_dir, k2_pkl, out):
    run_dir, out = Path(run_dir), Path(out); out.mkdir(parents=True, exist_ok=False); t0 = time.time()
    RES = dict(spec_commit="4e19bd4", status="exploratory", started=RN.utc(), sha256={str(p): PE.sha(p) for p in (RN.FRAME, run_dir / "refit_DIR.pkl", Path(k2_pkl), Path(__file__))})
    F = pd.read_parquet(RN.FRAME); assert F.ts.max() < T1; edges = RN.train_edges(F, A)
    R = pickle.load(open(run_dir / f"refit_{A}.pkl", "rb")); rf = R["refit"]; b1 = rf["b1"]; k2 = pickle.load(open(k2_pkl, "rb"))
    D, meta, ctx = RN.prepare(F, A, RN.Spec("primary"), edges, unlock=True, fixed=R["ctx"]); keep = ctx["keep"]; fit_idx, test_idx = D.sets["wexp_fit"], D.sets["wres"]; n_o = D.n_o
    o = D.o[test_idx]; y = D.y[test_idx].astype(int); N = len(test_idx)
    d_re = M.gain(*RN.score(D, b1, rf["b0"], test_idx)); assert abs(d_re - PE.STORED_D) < 1e-9
    Fk = F.loc[keep, ["h", "gap_bp", "GAP", "dir", "origin", "win"]].reset_index(drop=True)
    fr = Fk.iloc[fit_idx].assign(o=D.o[fit_idx]); fr["closes"] = np.where(fr["dir"].to_numpy() == 1, fr.gap_bp.to_numpy() < 0, fr.gap_bp.to_numpy() > 0)
    big = fr[np.abs(fr.GAP) >= 1.0]; n_big = np.bincount(big.o.to_numpy(), minlength=n_o); q_big = np.bincount(big.o.to_numpy(), big.closes.to_numpy().astype(float), n_o) / np.maximum(n_big, 1)
    grp = np.zeros(n_o, int); grp[(n_big >= 20) & (q_big >= 0.80)] = 1
    rule, rinfo = PE.fit_rule(D, fit_idx, grp, rf["b0"], b1["lam_a"], b1["lam_b"], b1["lam_d"]); d_rule = M.gain(*RN.score(D, rule, rf["b0"], test_idx))
    RES["checks"] = dict(class_gain=d_re, rule_gain=d_rule, rule_ok=bool(abs(d_rule - PE.STORED_RULE) < 1e-6), marked=int(grp.sum())); PE.log("checks", json.dumps(RES["checks"]))
    assert RES["checks"]["rule_ok"] and grp.sum() == 451
    # operators
    T = pq.read_table(PE.PARENTS, columns=["h", "tx_to", "ts"], filters=[("ts", "<", T1)]).to_pandas()[["h", "tx_to"]]
    Kf = Fk.loc[Fk.win <= 1, ["h", "origin"]].merge(T, on="h", how="left"); del T
    main_to = Kf.groupby("origin").tx_to.agg(lambda s: s.value_counts().index[0] if s.notna().any() else None); cnt = main_to[~main_to.isin(PE.PUBLIC)].value_counts(); fitted = list(ctx["origins"])
    opn = pd.Series({a: ("c:" + t if (t is not None and t not in PE.PUBLIC and cnt.get(t, 0) >= 2) else a) for a, t in main_to.items()}).reindex(fitted); opn = opn.fillna(pd.Series(fitted, index=fitted))
    op = pd.factorize(opn.to_numpy())[0]; opr = op[o]
    LL = dict(int=M.row_loglik(D, rf["mint"], test_idx), shared=M.row_loglik(D, rf["b0"], test_idx), rule=M.row_loglik(D, rule, test_idx), k2=M.row_loglik(D, k2, test_idx), k3=M.row_loglik(D, b1, test_idx))
    d2 = LL["k2"] - LL["rule"]; d3 = LL["k3"] - LL["rule"]; ds = LL["shared"] - LL["int"]
    RES["totals"] = dict(N=N, k2_minus_rule=float(d2.mean()), k3_minus_rule=float(d3.mean()), shared_minus_int=float(ds.mean()), k3_minus_shared=float((LL["k3"] - LL["shared"]).mean()))
    tk = Fk.iloc[test_idx]; gbp = tk.gap_bp.to_numpy(float); G = tk.GAP.to_numpy(float); closes = np.where(y == 1, gbp < 0, gbp > 0); nz = gbp != 0; lg = np.abs(G) >= 1
    jg = list(ctx["used"]).index("GAP"); steep2 = int(np.argmin(k2["g"][:, jg, 0] + k2["gbar"][jg, 0])); c2 = k2["r"].argmax(1); r2max = k2["r"].max(1)
    cg3 = b1["g"][:, jg, 0] + b1["gbar"][jg, 0]; order3 = np.argsort(cg3); lab3 = {int(order3[0]): "A", int(order3[1]): "B", int(order3[2]): "C"}; r3 = b1["r"]
    has_test = np.bincount(o, minlength=n_o) > 0
    # ---- A
    def cat(i):
        if c2[i] == steep2 and grp[i] == 1: return "steep, marked"
        if c2[i] != steep2: return "other, marked" if grp[i] == 1 else "other, unmarked"
        if n_big[i] < 20: return "steep, unmarked: ineligible"
        return "steep, unmarked: close (0.70-0.80)" if q_big[i] >= .70 else ("steep, unmarked: below (0.50-0.70)" if q_big[i] >= .50 else "steep, unmarked: far below (<0.50)")
    cats = np.array([cat(i) for i in range(n_o)], object); A_ = {}
    def grp_row(m):
        rm = m[o]
        return dict(addresses=int(m.sum()), n_large_gap=q(n_big[m]), closing_share_fit=q(q_big[m & (n_big > 0)]), k2_membership=q(r2max[m]), k2_membership_above_0_9=float((r2max[m] > .9).mean()) if m.any() else None,
                    with_test_swaps=int((m & has_test).sum()), operators_with_test=int(len(np.unique(op[m & has_test]))), test_swaps=int(rm.sum()), test_swap_share=float(rm.mean()),
                    largest_operator_share_of_group_swaps=float(np.bincount(opr[rm]).max() / max(rm.sum(), 1)) if rm.any() else None,
                    test_closing_share_large_gap=float(closes[rm & lg & nz].mean()) if (rm & lg & nz).sum() else None, test_large_gap_swaps=int((rm & lg & nz).sum()),
                    test_closing_share_all=float(closes[rm & nz].mean()) if (rm & nz).sum() else None,
                    k2_minus_rule_contribution=float(d2[rm].sum() / N), k2_minus_rule_mean=float(d2[rm].mean()) if rm.any() else None,
                    k3_minus_rule_contribution=float(d3[rm].sum() / N), shared_minus_int_contribution=float(ds[rm].sum() / N))
    for c in ["steep, marked", "steep, unmarked: ineligible", "steep, unmarked: close (0.70-0.80)", "steep, unmarked: below (0.50-0.70)", "steep, unmarked: far below (<0.50)", "other, unmarked", "other, marked"]:
        A_[c] = grp_row(cats == c)
    A_["steep, unmarked: all"] = grp_row((c2 == steep2) & (grp == 0)); A_["all"] = grp_row(np.ones(n_o, bool))
    RES["A"] = A_; RES["A_k2_steep_class"] = dict(index=steep2, addresses=int((c2 == steep2).sum()), unmarked=int(((c2 == steep2) & (grp == 0)).sum()))
    # ---- B
    def conc(d, m):
        s = np.bincount(opr[m], d[m]); s = s[np.bincount(opr[m]) > 0]; ab = np.abs(s)
        return dict(operators=int(len(s)), largest_share_abs=float(ab.max() / ab.sum()) if ab.sum() else None, neff_abs=float(ab.sum() ** 2 / (ab ** 2).sum()) if ab.sum() else None, share_operators_positive=float((s > 0).mean()))
    def region(m):
        m = m & nz; W3 = r3[o]
        r = dict(swaps=int(m.sum()), share_of_swaps=float(m.mean()), operators=int(len(np.unique(opr[m]))), closing_share=float(closes[m].mean()),
                 closing_by_rule={("marked" if g else "unmarked"): (float(closes[m & (grp[o] == g)].mean()) if (m & (grp[o] == g)).sum() else None) for g in (1, 0)},
                 swaps_by_rule={("marked" if g else "unmarked"): int((m & (grp[o] == g)).sum()) for g in (1, 0)},
                 closing_by_k2={("steep" if c == steep2 else "other"): (float(closes[m & (c2[o] == c)].mean()) if (m & (c2[o] == c)).sum() else None) for c in (0, 1)},
                 closing_by_k3={lab3[k]: float((W3[m, k] * closes[m]).sum() / W3[m, k].sum()) for k in range(3)}, weighted_swaps_by_k3={lab3[k]: float(W3[m, k].sum()) for k in range(3)},
                 buy_share=float(y[m].mean()), k2_minus_rule=dict(mean=float(d2[m].mean()), contribution=float(d2[m].sum() / N)), k3_minus_rule=dict(mean=float(d3[m].mean()), contribution=float(d3[m].sum() / N)),
                 shared_minus_int=dict(mean=float(ds[m].mean()), contribution=float(ds[m].sum() / N)), concentration_k3_minus_rule=conc(d3, m))
        return r
    sb = np.digitize(gbp, SIGNED[1:-1], right=True); sb = np.where(gbp >= 0, np.digitize(gbp, [1, 2, 5]) + 4, np.digitize(gbp, [-5, -2, -1], right=True))
    assert sb.min() >= 0 and sb.max() <= 7
    RES["B_signed"] = {SLAB[i]: region(sb == i) for i in range(8)}; ab = np.digitize(np.abs(gbp), [1, 2, 5]); RES["B_abs"] = {ALAB[i]: region(ab == i) for i in range(4)}
    RES["B_meta"] = dict(zero_gap_swaps=int((~nz).sum()), gap_bp_quantiles=q(gbp, (.01, .05, .25, .5, .75, .95, .99)), abs_gap_bp_quantiles=q(np.abs(gbp), (.25, .5, .75, .9, .99)), fee_reference_bp=1.0,
                         all=region(np.ones(N, bool)), scaled_gap_ge1_share=float(lg.mean()))
    # ---- C
    Wf = r3[D.o[fit_idx]]; Wt = r3[o]; pi = np.asarray(b1["pi"])
    comp = {lab3[k]: dict(address_share=float(pi[k]), map_addresses=int((r3.argmax(1) == k).sum()), fit_swap_share=float(Wf[:, k].sum() / len(fit_idx)), test_swap_share=float(Wt[:, k].mean()),
                          addresses_with_test=int(((r3.argmax(1) == k) & has_test).sum()), operators_with_test=int(len(np.unique(op[(r3.argmax(1) == k) & has_test])))) for k in range(3)}
    tf = R["ctx"]["transform"]; k4 = np.asarray(tf.k4[jg]); zs = float(tf.zs[jg]); grid = np.linspace(k4[0], k4[-1], 81); h = 1e-4
    def slope(bet):
        def sh(zg):
            x = np.tile(tf.med, (len(zg), 1)); x[:, jg] = tf.med[jg] + np.asarray(zg) * tf.iqr[jg]; return tf.basis(x) @ bet[:, 0]
        s = (sh(grid + h) - sh(grid - h)) / (2 * h) * zs; med = float((sh(np.array([k4[2] + h])) - sh(np.array([k4[2] - h])))[0] / (2 * h) * zs)
        return dict(at_median=med, min=float(s.min()), max=float(s.max()), mean=float(s.mean()))
    s0 = slope(rf["b0"]["bet"]); s1 = slope(b1["bet"]); tot = {lab3[k]: s1["at_median"] + float(cg3[k]) for k in range(3)}
    wfit = np.array([comp[lab3[k]]["fit_swap_share"] for k in range(3)]); wtest = np.array([comp[lab3[k]]["test_swap_share"] for k in range(3)]); tv = np.array([tot[lab3[k]] for k in range(3)])
    RES["C"] = dict(composition=comp, baseline_gap_response=s0, class_model_shared_part=s1, class_total_at_median=tot,
                    average_class_response=dict(address_weighted=float((pi * tv).sum()), fit_swap_weighted=float((wfit * tv).sum()), test_swap_weighted=float((wtest * tv).sum())),
                    shared_state_gain=dict(total=float(ds.mean()), by_class={lab3[k]: dict(contribution=float((Wt[:, k] * ds).sum() / N), mean=float((Wt[:, k] * ds).sum() / Wt[:, k].sum())) for k in range(3)},
                                           by_rule={("marked" if g else "unmarked"): dict(contribution=float(ds[grp[o] == g].sum() / N), mean=float(ds[grp[o] == g].mean())) for g in (1, 0)},
                                           by_k2={("steep" if c == steep2 else "other"): dict(contribution=float(ds[c2[o] == c].sum() / N), mean=float(ds[c2[o] == c].mean())) for c in (0, 1)}),
                    class_gain_by_class={lab3[k]: dict(contribution=float((Wt[:, k] * (LL["k3"] - LL["shared"])).sum() / N), mean=float((Wt[:, k] * (LL["k3"] - LL["shared"])).sum() / Wt[:, k].sum())) for k in range(3)})
    prof = {}
    for i in range(8):
        m = (sb == i) & nz; cell = dict(pooled=dict(buy_share=float(y[m].mean()), swaps=int(m.sum())))
        for k in range(3):
            w = Wt[m, k]; nop = int(len(np.unique(opr[m][w > .5]))); ok = bool(w.sum() >= 1000 and nop >= 20)
            cell[lab3[k]] = dict(weighted_swaps=float(w.sum()), operators=nop, supported=ok, buy_share=float((w * y[m]).sum() / w.sum()) if ok else None)
        prof[SLAB[i]] = cell
    RES["C"]["direction_by_gap_and_class"] = prof
    RES["runtime_s"] = round(time.time() - t0, 1); (out / "p2_economics.json").write_text(json.dumps(RES, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))); (out / "DONE").write_text("done"); PE.log("DONE", RES["runtime_s"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
