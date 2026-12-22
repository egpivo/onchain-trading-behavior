"""Parity of latent_response_logit.states with the historical V1 code (run locally, not in CI).

Usage: python scripts/parity_historical.py HIST_ROOT
HIST_ROOT holds the historical `realdata/` tree whose preflight.py, stage1a/frame.py,
stage1a/run.py and stage1b/frame_pool.py have the SHA-256 values listed in states.py. Needs
pandas and pyarrow in addition to the package dependencies. Compares every ported function on
synthetic inputs (gaps and stale prices included) and writes tests/fixtures/states_golden.json
from the historical outputs.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT))
EXPECT = {"realdata/conditional_policy/preflight.py": "4929f91edcc40f02a8e1181300a3bd018b648f33af59149e7e16651ead35edb5",
          "realdata/conditional_policy/stage1a/frame.py": "9c3618ee828ac77229c34addaf0f3e769d223bf1d2e4cffe4c412cb81fb6c6fe",
          "realdata/conditional_policy/stage1a/run.py": "8294fdb58b5836d81f2e4c0f524ce36d9ba269bd0aad8feae12a4a77e595d652",
          "realdata/conditional_policy/stage1b/frame_pool.py": "2830426142a17403cddcad6adc8f15832dff2cef3c3e64806fe87f17abcb0f08"}
for p, h in EXPECT.items():
    assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h, p

import pandas as pd  # noqa: E402
import realdata.conditional_policy.preflight as PF  # noqa: E402
import realdata.conditional_policy.stage1a.frame as F1  # noqa: E402
import realdata.conditional_policy.stage1b.frame_pool as FP  # noqa: E402
import realdata.conditional_policy.stage1a.run as RUN  # noqa: E402
import realdata.conditional_policy.stage1_rules as R1  # noqa: E402
import realdata.conditional_policy.stage1a.rules as RU  # noqa: E402
from realdata.n0.construct_opportunities import asof_age  # noqa: E402

from latent_response_logit import states as S  # noqa: E402

rng = np.random.default_rng(7); ok = []


def same(name, a, b):
    a, b = np.asarray(a), np.asarray(b)
    eq = a.shape == b.shape and (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" or b.dtype.kind == "f" else np.array_equal(a, b))
    ok.append((name, bool(eq))); print(("OK  " if eq else "FAIL"), name)


# synthetic Binance closes with missing seconds and long gaps
T0 = 1_750_000_000; n = 20_000
es = T0 + np.sort(rng.choice(n, int(n * 0.8), replace=False)); es = es[(es < T0 + 9000) | (es > T0 + 9060)]
ec = 2500 * np.exp(np.cumsum(rng.normal(0, 3e-4, len(es))))
qs = T0 + np.sort(rng.choice(n, int(n * 0.6), replace=False)); qc = 1 + rng.normal(0, 2e-4, len(qs))
tau = np.r_[T0 + rng.integers(0, n + 400, 5000), T0 + np.arange(9000, 9130), T0 + 5, T0 + 300, T0 + 301, T0 + 302]

same("asof", S.asof(es, ec, tau, 2)[0], asof_age(es, ec, tau, 2)[0])
same("asof_age", S.asof(es, ec, tau, 2)[1], asof_age(es, ec, tau, 2)[1])
Rh = PF.Reference(es, ec, qs, qc); Rn = S.Reference(es, ec, qs, qc)
for i, nm in enumerate(("ref", "r60", "rv300")):
    same(f"Reference.state.{nm}", Rn.state(tau)[i], Rh.state(tau)[i])


class _Cx(FP.CexQ):
    def __init__(self, R): self.R = R; self.es, self.ec, self.qs, self.qc = R.es, R.ec, R.qs, R.qc


cxh = _Cx(Rh)
for quote in ("USDC", "USDT"):
    h = cxh.at_q(tau, quote); m = S.cex_returns(Rn, tau, quote)
    for i, nm in enumerate(("ref", "r12", "rm", "r60", "rv300")):
        same(f"cex_returns[{quote}].{nm}", m[nm], h[i])
    px = m["ref"] * np.exp(rng.normal(0, 8e-4, len(tau)))
    hs = F1.state_block(px, h); ns = S.scaled_state(px, m)
    for k in ("gap_bp", "GAP", "RS", "RM", "VOL", "rv300", "r60"):
        same(f"scaled_state[{quote}].{k}", ns[k], hs[k])
    bt = np.sort(T0 + rng.choice(n, 1500, replace=False)); epx = 2500 * np.exp(rng.normal(0, 1e-3, 1500))
    hg = FP.coarse_state(cxh, bt, epx, tau, quote); ng = S.coarse_state(Rn, bt, epx, tau, quote)
    for i, nm in enumerate(("g", "r60", "rv")):
        same(f"coarse_state[{quote}].{nm}", ng[i], hg[i])

edge = np.array([-np.inf, -20.0000001, -20, -19.9999999, -5.0000001, -5, -4.9999999, 0, 4.9999999, 5, 5.0000001,
                 19.9999999, 20, 20.0000001, np.inf, np.nan, 9.97278912181958, 16.67886318202182, 9.9727891, 16.679])
xs = np.r_[edge, rng.normal(0, 25, 3000)]
same("gap_level", S.gap_level(xs), PF.gap_level(xs)); same("mom_level", S.mom_level(xs), PF.mom_level(xs))
same("vol_level", S.vol_level(np.abs(xs)), PF.right_inclusive(np.abs(xs), PF.VOL_EDGES))
V = S.V1
same("frozen constants", [S.GAP_NEUTRAL, S.GAP_HI, S.MOM_THR, *S.VOL_EDGES, S.MIN_ORIGIN, S.MIN_CELL, S.K_SHARED, S.MIN_SHARED_CELLS, V["n_perm"], V["top_drop"],
                          V["publish_s"], V["eth_stale_s"], V["q_stale_s"], V["sig_floor_bp"], V["estimable_supported_share"],
                          V["estimable_comparable_origins"], V["c2_materiality"], V["c2_seed_base"]],
     [PF.GAP_NEUTRAL, PF.GAP_HI, PF.MOM_THR, *PF.VOL_EDGES, PF.MIN_ORIGIN, PF.MIN_CELL, PF.K_SHARED, PF.MIN_SHARED_CELLS, PF.N_PERM, PF.TOP_DROP,
      PF.PUBLISH_S, PF.ETH_STALE, PF.Q_STALE, F1.SIG_FLOOR, PF.RULE["estimable_supported_share"],
      PF.RULE["estimable_comparable_origins"], R1.C2_MATERIALITY, RU.SEED])
same("frame.py timing constants", [F1.PUBLISH_S, F1.ETH_STALE, F1.Q_STALE], [PF.PUBLISH_S, PF.ETH_STALE, PF.Q_STALE])
same("seed_for", [S.seed_for("DIR", "c2", d) for d in (0, 5)], [RUN.RU.seed_for("DIR", "c2", d) for d in (0, 5)])

# synthetic frame for support / CMI / C2
N = 60_000; no = 400
F = pd.DataFrame({"origin": rng.choice([f"0x{i:040x}" for i in range(no)], N, p=rng.dirichlet(np.ones(no) * .3)),
                  "win": rng.choice([0, 1, 2], N, p=[.4, .2, .4]), "solver": rng.random(N) < .05,
                  "s0_gap": rng.choice([-1, 0, 1, 2, 3, 4], N, p=[.02, .05, .2, .45, .23, .05]), "s0_mom": rng.choice([-1, 0, 1, 2], N, p=[.02, .3, .4, .28]),
                  "s0_vol": rng.choice([-1, 0, 1, 2], N, p=[.01, .3, .33, .36]), "ts": T0 + rng.integers(0, 86400 * 200, N)})
F["dir"] = (rng.random(N) < .45 + .1 * (F.s0_gap.to_numpy() > 2)).astype(np.int64)
sc, comp = S.cell_code(F.s0_gap, F.s0_mom, F.s0_vol)
o = pd.factorize(F.origin.to_numpy(object))[0]
same("factorize", S.factorize(F.origin.to_numpy(object)), o)
sh, sn = PF.support(o[comp], sc[comp]), S.support(o[comp], sc[comp])
for k in ("eligible", "supported", "shared_cells", "observed_cells", "eligible_origins", "comparable"):
    same(f"support.{k}", sn[k], sh[k])
same("estimable", list(S.estimable(sn, int(sn["eligible"].sum())).values()), list(PF.estimable(sh, int(sh["eligible"].sum())).values()))
a = F.dir.to_numpy(); strata = sc[comp] * 7 + rng.integers(0, 7, comp.sum())
th = PF.cmi_test(sc[comp], o[comp], {"DIR": a[comp]}, strata, 9, 11)["DIR"]; tn = S.cmi_test(sc[comp], o[comp], {"DIR": a[comp]}, strata, 9, 11)["DIR"]
same("cmi_test", [tn[k] for k in sorted(th)], [th[k] for k in sorted(th)])
ch = RUN.c2(F, "DIR", None)
cn = S.c2("DIR", a, np.ones(N, bool), F.win, F.solver, F.s0_gap, F.s0_mom, F.s0_vol, F.origin.to_numpy(object), F.ts)
same("c2.status", [cn["status"]["status"], *cn["status"]["failed"]], [ch["status"]["status"], *ch["status"]["failed"]])
for smp in ("primary", "drop_top5"):
    same(f"c2.{smp}.support", [cn[smp][k] for k in ("supported_share_of_eligible", "comparable_origins", "estimable", "tokens")],
         [ch[smp][k] for k in ("supported_share_of_eligible", "comparable_origins", "estimable", "tokens")])
    if "cmi" in ch[smp]:
        same(f"c2.{smp}.cmi", [cn[smp]["cmi"][k] for k in sorted(ch[smp]["cmi"])], [ch[smp]["cmi"][k] for k in sorted(ch[smp]["cmi"])])

def jl(x):
    """JSON-ready copy: arrays to lists, non-finite floats to None."""
    if isinstance(x, (set, frozenset)):
        x = sorted(x)
    x = np.asarray(x)
    if x.dtype.kind == "f":
        return [None if not np.isfinite(v) else float(v) for v in x.ravel()] if x.ndim else (None if not np.isfinite(x) else float(x))
    return x.tolist()


# golden fixture: historical outputs on small fixed inputs
gold = {"edge_inputs": [None if not np.isfinite(v) else float(v) for v in edge],
        "gap_level": PF.gap_level(edge).tolist(), "mom_level": PF.mom_level(edge).tolist(),
        "vol_level": PF.right_inclusive(np.abs(edge), PF.VOL_EDGES).tolist()}
gold["reference"] = {"es": es[:4000].tolist(), "ec": ec[:4000].tolist(), "qs": qs[:3000].tolist(), "qc": qc[:3000].tolist()}
Rs = PF.Reference(es[:4000], ec[:4000], qs[:3000], qc[:3000]); tt = T0 + np.arange(0, 4200, 41)
gold["tau"] = tt.tolist()
for quote in ("USDC", "USDT"):
    h = _Cx(Rs).at_q(tt, quote)
    gold[f"cex_{quote}"] = {nm: jl(h[i]) for i, nm in enumerate(("ref", "r12", "rm", "r60", "rv300"))}
    px = h[0] * np.exp(np.sin(np.arange(len(tt))) * 1e-3)
    gold[f"scaled_{quote}"] = {"px": jl(px), **{k: jl(v) for k, v in F1.state_block(px, h).items()}}
bt = np.sort(T0 + rng.choice(4200, 400, replace=False)); epx = 2500 * np.exp(rng.normal(0, 1e-3, 400))
gold["coarse_in"] = {"bt": bt.tolist(), "epx": jl(epx)}
for quote in ("USDC", "USDT"):
    gold[f"coarse_{quote}"] = [jl(x) for x in FP.coarse_state(_Cx(Rs), bt, epx, tt, quote)]

# small C2 frame: estimable in both samples, a tie at the 5th-largest origin, train and solver rows to exclude
cnt = [120] * 4 + [100, 100] + list(rng.integers(40, 70, 64)); oid = np.repeat(np.arange(70), cnt); m = len(oid)
G = pd.DataFrame({"origin": np.char.add("o", oid.astype(str)).astype(object), "win": 2, "solver": False,
                  "s0_gap": rng.choice([2, 3], m), "s0_mom": 1, "s0_vol": rng.choice([0, 1], m),
                  "ts": 1_767_225_600 + rng.integers(0, 86400 * 90, m)})
G.loc[rng.random(m) < .02, "s0_gap"] = -1
G["dir"] = (rng.random(m) < .3 + .4 * (oid % 3 == 0)).astype(np.int64)
extra = G.sample(500, random_state=1).assign(win=0); sol = G.sample(300, random_state=2).assign(solver=True)
G = pd.concat([G, extra, sol], ignore_index=True).sample(frac=1, random_state=3).reset_index(drop=True)
gold["c2_frame"] = {c: G[c].tolist() for c in G.columns}
gc = RUN.c2(G, "DIR", None)
same("c2[small].estimable", [gc["primary"]["estimable"], gc["drop_top5"]["estimable"]], [True, True])
gold["c2_out"] = {"status": gc["status"]["status"], "failed": list(gc["status"]["failed"]),
                  **{smp: {**{k: jl(gc[smp][k]) for k in ("supported_share_of_eligible", "comparable_origins", "estimable", "tokens")},
                           "cmi": {k: jl(v) for k, v in gc[smp].get("cmi", {}).items()}} for smp in ("primary", "drop_top5")}}
T = G[(G.win == 2) & ~G.solver].reset_index(drop=True); tsc, tok = S.cell_code(T.s0_gap, T.s0_mom, T.s0_vol)
to = pd.factorize(T.origin.to_numpy(object))[0][tok]; tsc = tsc[tok]
hs = PF.support(to, tsc); gold["support_out"] = {k: jl(hs[k]) for k in ("eligible", "supported", "shared_cells", "observed_cells", "eligible_origins", "comparable")}
mon = pd.to_datetime(T.ts[tok], unit="s").dt.strftime("%Y-%m").factorize()[0]
gold["cmi_test_out"] = {k: jl(v) for k, v in PF.cmi_test(tsc, to, {"DIR": T.dir.to_numpy()[tok]}, tsc * 3 + mon, 19, 11)["DIR"].items()}
# boundary frame (SIZE action): origins at 29 / 30 rows, one origin with 30 rows but an invalid action,
# blocks of 4 / 5 rows, cells with 9 / 10 origins, and exactly 54 comparable origins, so that removing
# the top 5 leaves 49 and the drop-top-5 sample is not estimable
r2 = np.random.default_rng(29); rows = []
def add(o, cell, k, usd=None):
    for _ in range(k):
        rows.append((f"b{o}", cell, r2.lognormal(8, 1.5) if usd is None else usd))
for o in range(54):
    for cell in (212, 311, 301): add(o, cell, 10)
for o in range(5): add(o, 212, 20)                      # top-5 origins
add(54, 212, 10); add(54, 311, 10); add(54, 301, 9)       # 29 rows: not eligible
add(55, 212, 10); add(55, 311, 10); add(55, 301, 9); add(55, 301, 1, np.nan)   # 30 rows, 29 valid
for o in range(10): add(o, 202, 5)                        # cell 202: 10 origins with a 5-row block -> shared
for o in range(10, 19): add(o, 201, 5)                    # cell 201: 9 origins -> not shared
add(19, 202, 4)                                           # a 4-row block: not a block
add(20, 312, 4); add(20, 311, 1, 0.0)                     # usd 0: invalid
mb = len(rows); cell = np.array([c for _, c, _ in rows])
B = pd.DataFrame({"origin": np.array([o for o, _, _ in rows], object), "win": 2, "solver": False,
                  "s0_gap": cell // 100, "s0_mom": cell // 10 % 10, "s0_vol": cell % 10,
                  "ts": 1_767_225_600 + r2.integers(0, 86400 * 90, mb), "usd": [u for _, _, u in rows], "dir": 0})
tr = B.sample(400, random_state=4).assign(win=0, usd=lambda d: r2.lognormal(8, 1.5, len(d)))
B = pd.concat([B, tr], ignore_index=True).sample(frac=1, random_state=5).reset_index(drop=True)
eb = RUN.train_edges(B, "SIZE"); bc = RUN.c2(B, "SIZE", eb)
ub = B.usd.to_numpy(float); okb = np.isfinite(ub) & (ub > 0)
nb2 = S.c2("SIZE", S.right_inclusive(ub, S.train_edges(ub, (B.win.to_numpy() == 0) & ~B.solver.to_numpy(bool) & okb), okb), okb,
           B.win, B.solver, B.s0_gap, B.s0_mom, B.s0_vol, B.origin.to_numpy(object), B.ts)
same("boundary.edges", S.train_edges(ub, (B.win.to_numpy() == 0) & okb), eb)
same("boundary.status", [nb2["status"]["status"], *nb2["status"]["failed"]], [bc["status"]["status"], *bc["status"]["failed"]])
for smp in ("primary", "drop_top5"):
    same(f"boundary.{smp}", [nb2[smp][k] for k in ("supported_share_of_eligible", "comparable_origins", "estimable", "tokens")],
         [bc[smp][k] for k in ("supported_share_of_eligible", "comparable_origins", "estimable", "tokens")])
same("boundary.design", [bc["primary"]["estimable"], bc["drop_top5"]["estimable"], bc["primary"]["comparable_origins"]], [True, False, 54])
gold["boundary_frame"] = {c: jl(B[c].to_numpy()) if c == "usd" else B[c].tolist() for c in B.columns}
gold["boundary_out"] = {"edges": jl(eb), "status": bc["status"]["status"], "failed": list(bc["status"]["failed"]),
                        **{smp: {k: jl(bc[smp][k]) for k in ("supported_share_of_eligible", "comparable_origins", "estimable", "tokens")}
                           for smp in ("primary", "drop_top5")}, "cmi": {k: jl(v) for k, v in bc["primary"]["cmi"].items()}}
gold["seed_for"] = {str(d): RU.seed_for("DIR", "c2", d) for d in (0, 5)}
out = Path(__file__).parents[1] / "tests/fixtures/states_golden.json"; out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(gold, separators=(",", ":")))
print(f"\n{sum(x for _, x in ok)}/{len(ok)} checks equal; fixture -> {out}")
sys.exit(0 if all(x for _, x in ok) else 1)
