"""Stage 1a pipeline (P0 only; compute host). Frozen by the Stage 1a freeze commit; executed from a `git archive` of that commit.

  python -m realdata.conditional_policy.stage1a.run OUT prelock   V1 TRAIN fits, V2 VAL selection, V3 W_EXP refits, W_EXP-only secondaries,
                                                                  TRAIN / VAL attrition and the level typology. W_RES action values are never
                                                                  loaded: every design built before the lock masks them (y = -1 -> excluded).
  python -m realdata.conditional_policy.stage1a.run OUT wres      the one-time W_RES session. It creates OUT/WRES.lock with O_EXCL (refuses if
                                                                  the lock exists), then scores every frozen quantity once.
  ... wres --infra-rerun "REASON"                                 the single identical re-run allowed after a documented infrastructure failure
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from realdata.conditional_policy import preflight as PF
from realdata.conditional_policy import stage1_rules as R1
from realdata.conditional_policy.stage1a import model as M
from realdata.conditional_policy.stage1a import rules as RU
from realdata.conditional_policy.stage1a import typology as TY

H = Path("inputs")
FRAME = Path(os.environ.get("CP1A_FRAME", str(H / "conditional_policy/stage1a/frame/stage1a_frame.parquet")))
ACTIONS = ("DIR", "SIZE", "BID")
WORKERS = int(os.environ.get("CP1A_WORKERS", "8"))
SEEN_COLS = ("GAP", "RS", "RM", "VOL", "BF", "DEPTH1", "IMP", "IMP_ASYM")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def jdump(obj, path):
    def enc(x):
        if hasattr(x, "tolist"):
            return x.tolist()
        if isinstance(x, (set, frozenset)):
            return sorted(x)
        return str(x)
    Path(path).write_text(json.dumps(obj, indent=1, default=enc))


def code_hash():
    here = Path(__file__).parent
    return {p.name: sha_file(p) for p in sorted(list(here.glob("*.py")) + [here.parent / "preflight.py", here.parent / "stage1_rules.py"])}


# ---------------------------------------------------------------- actions
def action_code(F, action, edges):
    if action == "DIR":
        return F["dir"].to_numpy(np.int64), np.ones(len(F), bool)
    if action == "SIZE":
        x = F["usd"].to_numpy(float); ok = np.isfinite(x) & (x > 0)
    else:
        x = F["bid_gwei"].to_numpy(float); ok = F["typed"].to_numpy(bool) & np.isfinite(x) & (x >= 0)
    return np.where(ok, PF.right_inclusive(x, edges, ok), -1), ok


def train_edges(F, action):
    """TRAIN quartile edges from the action marginal only (non-solver TRAIN rows with a valid value); duplicate edges collapse"""
    if action == "DIR":
        return None
    tr = (F.win.to_numpy() == 0) & ~F.solver.to_numpy(bool)
    x = F["usd"].to_numpy(float) if action == "SIZE" else F["bid_gwei"].to_numpy(float)
    ok = tr & np.isfinite(x) & ((x > 0) if action == "SIZE" else (F.typed.to_numpy(bool) & (x >= 0)))
    return np.unique(np.quantile(x[ok], [0.25, 0.5, 0.75]))


def cap_flags(ident, ts, seed):
    """<= CAP_PER_ORIGIN_MONTH rows per origin x UTC month: seeded random subsample; the same rule in every window"""
    key = pd.Series(ident).astype(str).to_numpy() + "|" + pd.to_datetime(ts, unit="s", utc=True).strftime("%Y-%m").to_numpy()
    u = np.random.default_rng(seed).random(len(ident))
    return pd.Series(u).groupby(key).rank(method="first").to_numpy() <= RU.CAP_PER_ORIGIN_MONTH


# ---------------------------------------------------------------- populations and designs
class Spec:
    def __init__(self, name, features=RU.FEATURES, bf_col="BF", anchor="L1", solver=False, identity="origin", miss_ind=False, primary_rows=False):
        self.name, self.features, self.bf_col, self.anchor = name, tuple(features), bf_col, anchor
        self.solver, self.identity, self.miss_ind, self.primary_rows = solver, identity, miss_ind, primary_rows

    def col(self, f):
        c = self.bf_col if f == "BF" else f
        return c + "_seen" if self.anchor == "SEEN" and f in SEEN_COLS else c


def fname(name):
    return name.replace("/", "_")


def secondary_specs():
    out = {"bf_any": Spec("bf_any", bf_col="BF_any"), "miss_ind": Spec("miss_ind", miss_ind=True), "i1": Spec("i1", identity="i1"),
           "seen": Spec("seen", anchor="SEEN"), "solver": Spec("solver", solver=True)}
    for k, (how, cols) in RU.OMIT_VARIANTS.items():
        feats = [f for f in RU.FEATURES if f not in cols] if how == "drop" else list(RU.FEATURES) + list(cols)
        out["omit" + k] = Spec("omit" + k, features=feats, primary_rows=True)
    return out


def candidate_rows(F, action, spec, edges):
    """population rows before the origin rule: window, valid action, solver rule, anchor, complete state (or the indicator variant)"""
    y, valid = action_code(F, action, edges)
    rows = (F.win.to_numpy() >= 0) & valid & (F.solver.to_numpy(bool) if spec.solver else ~F.solver.to_numpy(bool))
    if spec.anchor == "SEEN":
        rows &= F.public.to_numpy(bool)
    S = F[[spec.col(f) for f in spec.features]].to_numpy(float)
    if spec.miss_ind:
        other = [j for j, f in enumerate(spec.features) if f not in ("GAP", "RS", "RM")]
        rows &= np.all(np.isfinite(S[:, other]), 1)
    else:
        rows &= np.all(np.isfinite(S), 1)
    return y, rows, S


def prepare(F, action, spec, edges, unlock=False, fixed=None, only_origins=None, primary_keep=None):
    """Design for one action x spec. fixed: transform / feature set / withheld set reused from a prepared design.
    only_origins: build the design for exactly these origins (origin-disjoint calibration). primary_keep: restrict rows (omitted-state variants)."""
    y, rows, S = candidate_rows(F, action, spec, edges)
    if spec.primary_rows and primary_keep is not None:
        rows &= primary_keep
    win = F.win.to_numpy(); ident = (F["i1"] if spec.identity == "i1" else F["origin"]).to_numpy(object)
    n_tr = pd.Series(ident[rows & (win == 0)]).value_counts(); repeat = set(n_tr.index[n_tr >= RU.MIN_TRAIN_ROWS])
    if only_origins is not None:
        fit_orig = sorted(set(only_origins)); held = set()
    else:
        held = fixed["withheld"] if fixed is not None else (RU.withheld(repeat) if spec.name == "primary" else set())   # primary_rows variants inherit the primary's exclusion
        fit_orig = sorted(repeat - held)
    keep = rows & pd.Series(ident).isin(fit_orig).to_numpy()
    if not keep.any() or not (rows & (win == 0)).any():
        return None, dict(spec=spec.name, action=action, n_origins=0, candidate_rows=int(rows.sum()), repeat_origins=len(repeat)), None
    feats = list(spec.features); tr = rows & (win == 0)
    Strain = S[tr]
    if spec.miss_ind:
        Strain = np.where(np.isfinite(Strain), Strain, np.nanmedian(Strain, 0)[None, :])
    if fixed is None:                                                     # collinearity screen: TRAIN state rows only, never actions
        rho = pd.DataFrame(Strain, columns=feats).rank().corr().abs().to_numpy(); drop = []
        order = [f for f in RU.COLLINEARITY_PRIORITY if f in feats] + [f for f in feats if f not in RU.COLLINEARITY_PRIORITY]
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                if a not in drop and b not in drop and rho[feats.index(a), feats.index(b)] > RU.SPEARMAN_MAX:
                    drop.append(b)
        used = [f for f in feats if f not in drop]
        tf = M.Transform(Strain[:, [feats.index(f) for f in used]], used)
    else:
        drop, used, tf = fixed["dropped"], fixed["used"], fixed["transform"]
    j = [feats.index(f) for f in used]; Sk = S[keep][:, j]
    if spec.miss_ind:
        miss = np.column_stack([~np.isfinite(S[keep][:, feats.index("GAP")]),
                                ~np.isfinite(S[keep][:, feats.index("RS")]) | ~np.isfinite(S[keep][:, feats.index("RM")])]).astype(float)
        Sk = np.where(np.isfinite(Sk), Sk, np.nanmedian(Strain[:, j], 0)[None, :])
    Xb, Xp, Z = tf.basis(Sk), tf.basis(Sk, plus=True), tf.zlin(Sk)
    if spec.miss_ind:
        miss -= miss[win[keep] == 0].mean(0); Xb = np.column_stack([Xb, miss]); Xp = np.column_stack([Xp, miss])
    oi = pd.Series(ident[keep]).map({a: i for i, a in enumerate(fit_orig)}).to_numpy(np.int64)
    wk = win[keep]; yk = y[keep].copy()
    if not unlock:
        yk[wk == 2] = -1
    cap = cap_flags(ident[keep], F.ts.to_numpy()[keep], RU.seed_for("cap", action, spec.name))
    C = len(edges) + 1 if edges is not None else 2
    D = M.Design(np.maximum(yk, 0), oi, Xb, Xp, Z, wk, cap, C); D.ymask = yk >= 0
    mi = pd.to_datetime(F.ts.to_numpy()[keep], unit="s", utc=True); D.mpar = ((mi.year * 12 + mi.month) % 2).to_numpy(); D.sets = index_sets(D)
    D.feature_names = list(used) + (["MISS_GAP", "MISS_RSRM"] if spec.miss_ind else [])
    meta = dict(spec=spec.name, action=action, features=feats, used=used, dropped=drop, C=C, edges=None if edges is None else [float(e) for e in edges],
                candidate_rows=int(rows.sum()), repeat_origins=len(repeat), withheld_origins=len(held & repeat), n_origins=len(fit_orig),
                rows=int(keep.sum()), rows_by_window={w: int((wk == w).sum()) for w in (0, 1, 2)},
                fit_rows_capped={w: int(((wk == w) & cap).sum()) for w in (0, 1)}, cap_seed=RU.seed_for("cap", action, spec.name))
    ctx = dict(transform=tf, used=used, dropped=drop, withheld=held & repeat, origins=fit_orig, keep=keep)
    return D, meta, ctx


def index_sets(D):
    fit = D.cap & D.ymask
    return {"train_fit": np.flatnonzero(fit & (D.win == 0)), "wexp_fit": np.flatnonzero(fit & (D.win <= 1)),
            "val": np.flatnonzero(D.ymask & (D.win == 1)), "wres": np.flatnonzero(D.ymask & (D.win == 2)),
            "wres_capped": np.flatnonzero(D.ymask & D.cap & (D.win == 2)),
            "wexp_half0": np.flatnonzero(fit & (D.win <= 1) & (D.mpar == 0)), "wexp_half1": np.flatnonzero(fit & (D.win <= 1) & (D.mpar == 1))}


# ---------------------------------------------------------------- parallel fitting
_D = None


def _init(path):
    global _D
    with open(path, "rb") as f:
        _D = pickle.load(f)


def _task(args):
    idx_name, kind, K, lam_a, lam_d, seed, init = args
    t = time.time(); f = M.fit(_D, _D.sets[idx_name], kind, K=K, lam_a=lam_a, lam_b=RU.LAM_B, lam_d=lam_d, seed=seed, init=init)
    f["secs"] = round(time.time() - t, 1); f["idx"] = idx_name
    return f


def _null_task(args):
    """one parametric-null replicate: actions drawn from the W_EXP B0 for every W_EXP fitting row and W_RES row; B0 and B1 refit"""
    rep, b0, la, K, ld, action = args; D = _D; idx = np.concatenate([D.sets["wexp_fit"], D.sets["wres"]])
    eta = b0["gam"][None, :] + b0["alp"][D.o[idx]] + D.Xb[idx] @ b0["bet"]
    P = np.exp(np.column_stack([np.zeros(len(idx)), eta])); P /= P.sum(1, keepdims=True)
    rng = np.random.default_rng(RU.seed_for(action, "null", rep))
    y0 = D.y.copy(); D.y = y0.copy(); D.y[idx] = (P.cumsum(1) > rng.random(len(idx))[:, None]).argmax(1)
    try:
        nb0 = M.fit(D, D.sets["wexp_fit"], "b0", lam_a=la, lam_b=RU.LAM_B, init=(b0["gam"], b0["alp"], b0["bet"]))
        nb1 = min((M.fit(D, D.sets["wexp_fit"], "b1", K=K, lam_a=la, lam_b=RU.LAM_B, lam_d=ld, seed=RU.seed_for(action, "null", rep, s),
                         init=(nb0["gam"], nb0["alp"], nb0["bet"])) for s in range(RU.NULL_SEEDS)), key=lambda f: f["obj"])
        return M.gain(*M.per_origin(D, D.sets["wres"], M.row_loglik(D, nb1, D.sets["wres"]), M.row_loglik(D, nb0, D.sets["wres"])))
    finally:
        D.y = y0


class Pool:
    def __init__(self, D, path):
        with open(path, "wb") as f:
            pickle.dump(D, f, protocol=5)
        env = dict(os.environ); os.environ["VECLIB_MAXIMUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"
        self.ex = ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=_init, initargs=(str(path),))
        os.environ.clear(); os.environ.update(env); self.path = Path(path)

    def run(self, tasks, fn=_task):
        return list(self.ex.map(fn, tasks))

    def close(self):
        self.ex.shutdown(); self.path.unlink(missing_ok=True)


def alpha_cov(D, f, idx, la):
    """per-origin covariance of alpha_o: inverse of sum_i (diag P_i - P_i P_i') + lambda_alpha I over the fit rows (other parameters fixed)"""
    o = D.o[idx]; eta = f["gam"][None, :] + f["alp"][o] + D.Xb[idx] @ f["bet"]; _, P = M._rowll(eta, D.y[idx]); C1 = P.shape[1]
    Hm = np.zeros((D.n_o, C1, C1))
    for a in range(C1):
        for b in range(C1):
            Hm[:, a, b] = np.bincount(o, (P[:, a] * (a == b)) - P[:, a] * P[:, b], D.n_o)
    return f["alp"], np.linalg.inv(Hm + la * np.eye(C1)[None])


def init_of(f):
    return (f["gam"], f["alp"], f["bet"])


def score(D, fa, fb, idx):
    return M.per_origin(D, idx, M.row_loglik(D, fa, idx), M.row_loglik(D, fb, idx))


def seeds_info(fits):
    return [dict(seed=f["seed"], obj=f["obj"], converged=f["converged"], nit=f["nit"], secs=f["secs"]) for f in fits]


def cand_row(D, fits, b0, K, ld):
    cos, ari, ok = RU.stability(fits); best = ok[0] if ok else min(fits, key=lambda f: f["obj"])
    s, c = score(D, best, b0, D.sets["val"]); st = M.class_stats(best)
    row = dict(K=K, lam_d=ld, delta_val=M.gain(s, c), se_val=M.cluster_se(s, c), cos=cos, ari=ari, n_converged=len(ok), **st, seeds=seeds_info(fits))
    row["admissible"], row["failed"] = RU.admissible(row)
    return row


# ---------------------------------------------------------------- the C3 core (shared by the real pipeline and the synthetic size study)
def v123(D, P, tag):
    """V1 TRAIN fits (B0 lambda_alpha grid -> VAL log score; M_int; B0+; B1 grid), V2 admissibility and selection on VAL, V3 W_EXP refits"""
    b0s = P.run([("train_fit", "b0", 1, la, 1.0, 0, None) for la in RU.LAM_A_GRID])
    val_ll = [float(M.row_loglik(D, f, D.sets["val"]).sum()) for f in b0s]; ia = int(np.argmax(val_ll)); la, b0 = RU.LAM_A_GRID[ia], b0s[ia]
    mint, b0p = P.run([("train_fit", "int", 1, la, 1.0, 0, None), ("train_fit", "b0p", 1, la, 1.0, 0, init_of(b0))])
    fits = P.run([("train_fit", "b1", K, la, ld, RU.seed_for(tag, "train", K, ld, s), init_of(b0)) for K in RU.K_SET for ld in RU.LAM_D_GRID for s in range(RU.N_SEEDS)])
    rows = [cand_row(D, [f for f in fits if f["K"] == K and f["lam_d"] == ld], b0, K, ld) for K in RU.K_SET for ld in RU.LAM_D_GRID]
    sel = RU.select_spec(rows); sel = None if sel is None else dict(K=sel["K"], lam_d=sel["lam_d"])
    v2 = dict(lam_a_val_loglik=dict(zip(map(str, RU.LAM_A_GRID), val_ll)), lam_a=la, candidates=rows, selected=sel,
              D_state_val=M.gain(*score(D, b0, mint, D.sets["val"])), D_b0plus_vs_b0_val=M.gain(*score(D, b0p, b0, D.sets["val"])),
              train_fits=dict(b0=seeds_info(b0s), mint=seeds_info([mint]), b0p=seeds_info([b0p])))
    rb0 = P.run([("wexp_fit", "b0", 1, la, 1.0, 0, init_of(b0))])[0]
    rint, rb0p = P.run([("wexp_fit", "int", 1, la, 1.0, 0, None), ("wexp_fit", "b0p", 1, la, 1.0, 0, init_of(rb0))])
    refit = dict(b0=rb0, b0p=rb0p, mint=rint); v3 = dict(fits=seeds_info([rb0, rb0p, rint]))
    if sel is not None:
        rf = P.run([("wexp_fit", "b1", sel["K"], la, sel["lam_d"], RU.seed_for(tag, "wexp", sel["K"], sel["lam_d"], s), init_of(rb0)) for s in range(RU.N_SEEDS)])
        cos, ari, ok = RU.stability(rf); best = ok[0] if ok else min(rf, key=lambda f: f["obj"]); st = M.class_stats(best)
        row = dict(K=sel["K"], cos=cos, ari=ari, n_converged=len(ok), **st); ok3, fail3 = RU.structural_ok(row)
        v3["b1"] = dict(row, structural_ok=ok3, failed=fail3, seeds=seeds_info(rf)); refit["b1"] = best
    cpu = sum(f["secs"] for f in b0s + [mint, b0p, rb0, rint, rb0p] + fits) + sum(x["secs"] for x in v3.get("b1", {}).get("seeds", []))
    return v2, v3, refit, la, sel, cpu


def v4(D, P, refit, la, sel, stable, tag, support_ok):
    """the locked-window C3 evaluation on D.sets['wres']: D, bootstrap lower bound, D_state, B1 vs B0+, and the parametric null when needed"""
    r = dict(D_state=M.gain(*score(D, refit["b0"], refit["mint"], D.sets["wres"])), D_b0plus_vs_b0=M.gain(*score(D, refit["b0p"], refit["b0"], D.sets["wres"])))
    if sel is None or "b1" not in refit:
        r["C3"] = dict(status="FAIL", failed=["no_admissible_K"]); return r
    s, c = score(D, refit["b1"], refit["b0"], D.sets["wres"]); dlt = M.gain(s, c)
    lo, boot = M.boot_lo(s, c, RU.N_BOOT, RU.ALPHA_ONE_SIDED, RU.seed_for(tag, "boot"))
    inp = dict(support_ok=support_ok, completed=True, delta=dlt, ci_lo=lo, delta_state=r["D_state"],
               delta_b0plus=M.gain(*score(D, refit["b1"], refit["b0p"], D.sets["wres"])), stable=bool(stable), null_max=None)
    st, fails = RU.c3_status(inp)
    if fails == ["null_missing"]:
        nl = P.run([(rep, refit["b0"], la, sel["K"], sel["lam_d"], tag) for rep in range(RU.N_NULL)], fn=_null_task)
        inp["null_max"] = float(max(nl)); r["null"] = nl; st, fails = RU.c3_status(inp)
    r.update(D=dlt, D_se=M.cluster_se(s, c), D_rel=dlt / r["D_state"] if r["D_state"] else None,
             boot_q=dict(zip(("q_lo", "q05", "q50", "q95"), np.quantile(boot, [RU.ALPHA_ONE_SIDED, 0.05, 0.5, 0.95]).tolist())),
             C3=dict(status=st, failed=fails, inputs=inp), class_content=dict(g=refit["b1"]["g"], pi=refit["b1"]["pi"]))
    if "wres_capped" in D.sets:
        r["D_capped"] = M.gain(*score(D, refit["b1"], refit["b0"], D.sets["wres_capped"]))
    return r


# ---------------------------------------------------------------- pre-lock: V1-V3, secondaries, typology
def prelock_action(F, action, out, edges):
    t0 = time.time(); D, meta, ctx = prepare(F, action, Spec("primary"), edges); P = Pool(D, out / f"_design_{action}.pkl")
    v2, v3, refit, la, sel, cpu = v123(D, P, action); rb0 = refit["b0"]
    h0, h1 = P.run([("wexp_half0", "b0", 1, la, 1.0, 0, init_of(rb0)), ("wexp_half1", "b0", 1, la, 1.0, 0, init_of(rb0))])
    alphas = dict(alpha=alpha_cov(D, rb0, D.sets["wexp_fit"], la), alpha_half0=alpha_cov(D, h0, D.sets["wexp_half0"], la), alpha_half1=alpha_cov(D, h1, D.sets["wexp_half1"], la))
    P.close()
    with open(out / f"refit_{action}.pkl", "wb") as f:
        pickle.dump(dict(refit=refit, ctx=ctx, meta=meta, la=la, sel=sel, **alphas), f, protocol=5)
    res = dict(meta=meta, V2=v2, V3=v3, attrition={w: attrition(F, action, edges, ctx, w) for w in (0, 1)},
               runtime_s=round(time.time() - t0, 1), cpu_fit_s=round(cpu + h0["secs"] + h1["secs"], 1))
    jdump(res, out / f"prelock_{action}.json"); print(utc(), action, "prelock", res["runtime_s"], "s; selected", sel, flush=True)


def secondary_fit(F, action, out, edges, spec, R):
    la, sel = R["la"], R["sel"]
    D, meta, ctx = prepare(F, action, spec, edges, primary_keep=R["ctx"]["keep"])
    if D is None or meta["n_origins"] < RU.MIN_CLASS_ORIGINS or len(D.sets["wexp_fit"]) == 0:
        return dict(meta=meta, status="NOT_ESTIMABLE", reason=f"{meta['n_origins']} origins")
    windows = ("train_fit", "wexp_fit") if spec.primary_rows else ("wexp_fit",); seeds = RU.OMIT_SEEDS if spec.primary_rows else RU.N_SEEDS
    P = Pool(D, out / f"_design_{action}_{fname(spec.name)}.pkl"); fits = {}
    for w in windows:
        b0, mint = P.run([(w, "b0", 1, la, 1.0, 0, None), (w, "int", 1, la, 1.0, 0, None)]); fits[w] = dict(b0=b0, mint=mint)
        if sel is not None:
            rf = P.run([(w, "b1", sel["K"], la, sel["lam_d"], RU.seed_for(action, spec.name, w, s), init_of(b0)) for s in range(seeds)])
            cos, ari, ok = RU.stability(rf); fits[w]["b1"] = ok[0] if ok else min(rf, key=lambda f: f["obj"])
            fits[w]["stab"] = dict(cos=cos, ari=ari, n_converged=len(ok), seeds=seeds_info(rf))
    P.close()
    with open(out / f"secondary_{action}_{fname(spec.name)}.pkl", "wb") as f:
        pickle.dump(dict(fits=fits, ctx=ctx, meta=meta), f, protocol=5)
    r = dict(meta=meta, status="FITTED", stab={w: v.get("stab") for w, v in fits.items()})
    if "train_fit" in fits:
        r["val_loglik_b0"] = float(M.row_loglik(D, fits["train_fit"]["b0"], D.sets["val"]).sum())
        if "b1" in fits["train_fit"]:
            r["D_val"] = M.gain(*score(D, fits["train_fit"]["b1"], fits["train_fit"]["b0"], D.sets["val"]))
    return r


def prelock(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if (out / "WRES.lock").exists():
        raise SystemExit("W_RES already opened: pre-lock stages cannot be re-run")
    F = pd.read_parquet(FRAME); edges = {a: train_edges(F, a) for a in ACTIONS}
    log = dict(frame_sha256=sha_file(FRAME), code_sha256=code_hash(), started_utc=utc(), workers=WORKERS,
               edges={a: None if e is None else [float(x) for x in e] for a, e in edges.items()})
    jdump(log, out / "prelock_log.json")
    for a in ACTIONS:
        prelock_action(F, a, out, edges[a])
    sec = {}
    for a in ACTIONS:
        with open(out / f"refit_{a}.pkl", "rb") as f:
            R = pickle.load(f)
        sec[a] = {name: secondary_fit(F, a, out, edges[a], spec, R) for name, spec in secondary_specs().items()}
        jdump(sec, out / "prelock_secondaries.json"); print(utc(), a, "secondaries fitted", flush=True)
    jdump(TY.run(out, ACTIONS), out / "typology.json")
    log.update(finished_utc=utc(), runtime_s=round(time.time() - t0, 1),
               outputs={p.name: sha_file(p) for p in sorted(out.glob("*.json")) if p.name != "prelock_log.json"})
    jdump(log, out / "prelock_log.json")


# ---------------------------------------------------------------- the one-time W_RES session
def take_lock(out, infra_reason=None):
    lock, hist = out / "WRES.lock", out / "WRES_LOCK_HISTORY.json"; h = json.loads(hist.read_text()) if hist.exists() else []
    if infra_reason is None:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    else:
        if any(e.get("infra_rerun") for e in h):
            raise SystemExit("the single infrastructure re-run has already been used")
        if not lock.exists():
            raise SystemExit("no prior W_RES session")
        fd = os.open(lock, os.O_WRONLY | os.O_APPEND)
    e = dict(opened_utc=utc(), pid=os.getpid(), code_sha256=code_hash(), frame_sha256=sha_file(FRAME), infra_rerun=infra_reason)
    os.write(fd, (json.dumps(e) + "\n").encode()); os.close(fd); h.append(e); hist.write_text(json.dumps(h, indent=1))


def wres(out, infra_reason=None):
    out = Path(out); assert (out / "prelock_log.json").exists() and "finished_utc" in json.loads((out / "prelock_log.json").read_text()), "pre-lock incomplete"
    take_lock(out, infra_reason); t0 = time.time()
    F = pd.read_parquet(FRAME); edges = {a: train_edges(F, a) for a in ACTIONS}
    res = dict(started_utc=utc(), frame_sha256=sha_file(FRAME), code_sha256=code_hash())
    for a in ACTIONS:
        with open(out / f"refit_{a}.pkl", "rb") as f:
            R = pickle.load(f)
        pre = json.loads((out / f"prelock_{a}.json").read_text())
        D, meta, _ = prepare(F, a, Spec("primary"), edges[a], unlock=True, fixed=R["ctx"])
        rf, la, sel = R["refit"], R["la"], R["sel"]; ra = dict(meta=meta, selected=sel, lam_a=la)
        ra["support"] = support_check(F, a, edges[a], R["ctx"])
        P = Pool(D, out / f"_design_{a}_wres.pkl")
        ra.update(v4(D, P, rf, la, sel, pre["V3"].get("b1", {}).get("structural_ok", False), a, ra["support"]["W_RES"]["estimable"])); P.close()
        if "class_content" in ra:
            ra["class_content"]["features"] = meta["used"]
        ra["C2"] = c2(F, a, edges[a])
        ra["secondaries"] = secondary_scores(F, a, out, edges[a], R)
        ra["attrition_wres"] = attrition(F, a, edges[a], R["ctx"], 2)
        res[a] = ra; jdump(res, out / "wres_results.json"); print(utc(), a, "W_RES scored", ra["C3"]["status"], flush=True)
    res.update(finished_utc=utc(), runtime_s=round(time.time() - t0, 1)); jdump(res, out / "wres_results.json")
    (out / "WRES_OUTPUT_SHA256.txt").write_text(sha_file(out / "wres_results.json") + "  wres_results.json\n")


def support_check(F, action, edges, ctx):
    """Stage 0 support rule (preflight.support / estimable) on S_c cells of the fitted-origin primary rows, per window (states only)"""
    keep = ctx["keep"]; okc = (F.s0_gap.to_numpy() >= 0) & (F.s0_mom.to_numpy() >= 0) & (F.s0_vol.to_numpy() >= 0)
    sc = F.s0_gap.to_numpy() * 100 + F.s0_mom.to_numpy() * 10 + F.s0_vol.to_numpy(); o = pd.factorize(F.origin.to_numpy(object))[0]; out = {}
    for name, w in (("TRAIN", 0), ("VAL", 1), ("W_RES", 2)):
        m = keep & okc & (F.win.to_numpy() == w); sup = PF.support(o[m], sc[m]); out[name] = PF.estimable(sup, int(sup["eligible"].sum()))
    return out


def c2(F, action, edges):
    """C2: the Stage 0 statistic and code (preflight.cmi_test, B = 199) on W_RES non-solver rows with a complete Stage 0 S_c state at L1;
    strata = cell x UTC month; primary and with the top-5 supported origins removed; Stage 0 support / estimability"""
    y, valid = action_code(F, action, edges)
    m = (F.win.to_numpy() == 2) & valid & ~F.solver.to_numpy(bool) & (F.s0_gap.to_numpy() >= 0) & (F.s0_mom.to_numpy() >= 0) & (F.s0_vol.to_numpy() >= 0)
    sc = (F.s0_gap.to_numpy() * 100 + F.s0_mom.to_numpy() * 10 + F.s0_vol.to_numpy())[m]; o = pd.factorize(F.origin.to_numpy(object)[m])[0]; a = y[m]
    mon = pd.factorize(pd.to_datetime(F.ts.to_numpy()[m], unit="s", utc=True).strftime("%Y-%m"))[0]; out = {}
    for name, drop in (("primary", 0), ("drop_top5", PF.TOP_DROP)):
        oo, ss, aa, mm = o, sc, a, mon
        if drop:
            sup0 = PF.support(oo, ss); top = pd.Series(oo[sup0["supported"]]).value_counts().index[:drop].to_numpy(); k = ~np.isin(oo, top)
            oo, ss, aa, mm = oo[k], ss[k], aa[k], mm[k]
        sup = PF.support(oo, ss); e = PF.estimable(sup, int(sup["eligible"].sum())); sp = sup["supported"]; r = dict(e, tokens=int(len(oo)))
        if e["estimable"]:
            r["cmi"] = PF.cmi_test(ss[sp], oo[sp], {action: aa[sp]}, ss[sp] * (int(mm.max()) + 1) + mm[sp], PF.N_PERM, RU.seed_for(action, "c2", drop))[action]
        out[name] = r
    p, d = out["primary"], out["drop_top5"]
    if p["estimable"] and d["estimable"]:
        st = R1.c2_status(dict(support_ok=True, completed=True, obs=p["cmi"]["cmi"], null_q99=p["cmi"]["null_q99"], excess_over_H=p["cmi"]["excess_over_h"],
                               obs_drop5=d["cmi"]["cmi"], null_q99_drop5=d["cmi"]["null_q99"], excess_over_H_drop5=d["cmi"]["excess_over_h"]))
    else:
        st = ("INCONCLUSIVE", ["support"])
    out["status"] = dict(status=st[0], failed=st[1])
    return out


def secondary_scores(F, action, out, edges, R):
    res = {}
    for name, spec in secondary_specs().items():
        p = out / f"secondary_{action}_{fname(spec.name)}.pkl"
        if not p.exists():
            res[name] = dict(status="NOT_ESTIMABLE"); continue
        with open(p, "rb") as f:
            S = pickle.load(f)
        D, meta, _ = prepare(F, action, spec, edges, unlock=True, fixed=S["ctx"], primary_keep=R["ctx"]["keep"])
        fw = S["fits"]["wexp_fit"]; r = dict(meta=meta, D_state=M.gain(*score(D, fw["b0"], fw["mint"], D.sets["wres"])),
                                             wres_loglik_b0=float(M.row_loglik(D, fw["b0"], D.sets["wres"]).sum()))
        if "b1" in fw:
            s, c = score(D, fw["b1"], fw["b0"], D.sets["wres"]); r.update(D=M.gain(s, c), D_se=M.cluster_se(s, c), stab=fw.get("stab"))
        res[name] = r
    res["origin_disjoint"] = disjoint(F, action, edges, R)
    return res


def disjoint(F, action, edges, R):
    """withheld origins: alpha by ridge MLE at the selected lambda_alpha with the common parameters, Delta and pi frozen (their W_EXP rows),
    then r from the same rows; scored on their W_RES rows"""
    ctx = R["ctx"]; held = sorted(ctx["withheld"])
    if not held or "b1" not in R["refit"]:
        return dict(status="NOT_EVALUATED")
    D, meta, _ = prepare(F, action, Spec("primary"), edges, unlock=True, fixed=ctx, only_origins=held)
    b0 = calibrate(D, R["refit"]["b0"], R["la"]); b1 = calibrate(D, R["refit"]["b1"], R["la"])
    s, c = score(D, b1, b0, D.sets["wres"])
    return dict(meta=meta, D=M.gain(s, c), D_se=M.cluster_se(s, c), origins_scored=int((c > 0).sum()))


def calibrate(D, Ff, la):
    idx = D.sets["wexp_fit"]; o = D.o[idx]; y = D.y[idx]; C1 = D.C - 1; base = Ff["gam"][None, :] + D.Xb[idx] @ Ff["bet"]
    out = dict(Ff, alp=np.zeros((D.n_o, C1)))
    G = None
    if Ff["kind"] == "b1":
        sb, cnt = D.origin_means(idx); gfull = Ff["g"] + Ff["gbar"][None]; G = [(D.Z[idx] - sb[o]) @ gfull[k] for k in range(Ff["K"])]
        out.update(sbar=sb, cnt=cnt)
    for oi in np.unique(o):
        m = o == oi

        def f(a):
            if G is None:
                return -M._rowll(base[m] + a[None, :], y[m])[0].sum() + 0.5 * la * (a ** 2).sum()
            L = np.array([M._rowll(base[m] + a[None, :] + G[k][m], y[m])[0].sum() for k in range(Ff["K"])])
            return -float(np.logaddexp.reduce(L + np.log(Ff["pi"]))) + 0.5 * la * (a ** 2).sum()
        out["alp"][oi] = minimize(f, np.zeros(C1), method="L-BFGS-B").x
    if G is not None:
        ell = np.stack([np.bincount(o, M._rowll(base + out["alp"][o] + G[k], y)[0], D.n_o) for k in range(Ff["K"])], 1)
        A = ell + np.log(Ff["pi"]); out["r"] = np.exp(A - np.logaddexp.reduce(A, axis=1)[:, None])
    return out


def attrition(F, action, edges, ctx, window):
    """rows remaining after each population step, by UTC month and (where actions are visible) by action category"""
    w = F.win.to_numpy() == window; y, valid = action_code(F, action, edges); solver = F.solver.to_numpy(bool)
    core = np.all(np.isfinite(F[[c for c in ctx["used"] if c != "BF"]].to_numpy(float)), 1)
    bf = np.isfinite(F.BF.to_numpy(float)) if "BF" in ctx["used"] else np.ones(len(F), bool)
    org = F.origin.isin(ctx["origins"]).to_numpy()
    steps = dict(all=w, valid_action=w & valid, non_solver=w & valid & ~solver, state_without_bf=w & valid & ~solver & core,
                 bf_primary_tier=w & valid & ~solver & core & bf, fitted_origins=w & valid & ~solver & core & bf & org)
    month = pd.to_datetime(F.ts.to_numpy(), unit="s", utc=True).strftime("%Y-%m").to_numpy()
    tier = F.bf_tier.to_numpy(object)
    return dict(totals={k: int(m.sum()) for k, m in steps.items()},
                by_month={k: pd.Series(month[m]).value_counts().sort_index().to_dict() for k, m in steps.items()},
                by_action_category={k: pd.Series(y[m]).value_counts().sort_index().to_dict() for k, m in steps.items() if k != "all"},
                bf_tier_of_state_rows=pd.Series(tier[steps["state_without_bf"]]).value_counts().to_dict(),
                origin_retention_q=dict(zip(("q10", "q50", "q90"), np.quantile(
                    (pd.Series(F.origin.to_numpy(object)[steps["bf_primary_tier"]]).value_counts() /
                     pd.Series(F.origin.to_numpy(object)[steps["state_without_bf"]]).value_counts()).dropna().to_numpy(), [0.1, 0.5, 0.9]).tolist())
                if steps["bf_primary_tier"].any() else None))


if __name__ == "__main__":
    out_dir, cmd = Path(sys.argv[1]), sys.argv[2]
    if cmd == "prelock":
        prelock(out_dir)
    elif cmd == "wres":
        wres(out_dir, sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--infra-rerun" else None)
    else:
        raise SystemExit("usage: run.py OUT {prelock|wres}")
