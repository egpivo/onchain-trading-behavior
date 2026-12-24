# read-only extraction from stored fits (parameters only; no data rows, no fitting): total GAP response by class, per pool.
# Same construction as gap_response_curve.py (P0): shared spline slope + class term (gbar + g_k), logit per 1 training SD of GAP.
import json, pickle, sys, numpy as np
from pathlib import Path
H = Path("."); RUNS = {"P0": H/"inputs/conditional_policy/stage1a/run", "P1": H/"runs/P1", "P2": H/"runs/P2", "P4": H/"runs/P4"}
out = {}
for p, rd in RUNS.items():
    d = pickle.load(open(rd/"refit_DIR.pkl", "rb")); b1 = d["refit"]["b1"]; tf = d["ctx"]["transform"]; used = list(d["ctx"]["used"]); j = used.index("GAP")
    def shared(zg):
        x = np.tile(tf.med, (len(zg), 1)); x[:, j] = tf.med[j] + np.asarray(zg) * tf.iqr[j]
        return tf.basis(x) @ b1["bet"][:, 0]
    k = np.asarray(tf.k4[j]); zs = float(tf.zs[j]); h = 1e-4; grid = np.linspace(k[0], k[-1], 81)
    slope = (shared(grid + h) - shared(grid - h)) / (2 * h) * zs; cls = b1["g"][:, j, 0] + b1["gbar"][j, 0]; pi = np.asarray(b1["pi"]); r = np.asarray(b1["r"]); mp = np.bincount(r.argmax(1), minlength=len(pi))
    med = float((shared(np.array([k[2] + h])) - shared(np.array([k[2] - h])))[0] / (2 * h) * zs)
    out[p] = dict(K=int(len(pi)), pi=pi.tolist(), map_origins=mp.tolist(), class_term=cls.tolist(), centred_g=(cls - (pi * cls).sum()).tolist(), shared_slope_median=med, shared_slope_avg_1_99=float(slope.mean()),
                  shared_slope_min=float(slope.min()), shared_slope_max=float(slope.max()), total_median=(med + cls).tolist(), total_avg_1_99=(slope.mean() + cls).tolist(),
                  total_min=(slope.min() + cls).tolist(), total_max=(slope.max() + cls).tolist(), knots_sd=((k - k[2]) / zs).tolist(), gap_iqr=float(tf.iqr[j]), gap_med=float(tf.med[j]), zs=zs)
print(json.dumps(out, indent=1)); json.dump(out, open(H/"outputs/gap_response_pools.json", "w"), indent=1)
