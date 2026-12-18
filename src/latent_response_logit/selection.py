"""Model-selection and admissibility rules for the latent-class model.

Copied from the frozen V1 rules (V1 research code @8ec82dc:
realdata/conditional_policy/stage1a/rules.py and stage1_rules.py). Thresholds and
logic are unchanged; only the module boundary is new.
"""
from __future__ import annotations

import itertools

import numpy as np

SEED = 20261029
K_SET = (2, 3, 4, 5)
LAM_A_GRID = (0.3, 1.0, 3.0)
LAM_B = 1e-3
LAM_D_GRID = (0.3, 3.0)
N_SEEDS = 6
N_BOOT = 400
ALPHA_ONE_SIDED = 0.05 / 3  # Bonferroni over three outcomes (direction, trade size, priority-fee bid)
STAB_COS, STAB_ARI, MIN_CLASS_MASS, MIN_DISCRIM = 0.80, 0.60, 0.05, 0.70
MIN_CLASS_ORIGINS, MIN_CLASS_EFF_ROWS = 30, 20_000
CAP_PER_ORIGIN_MONTH = 500


def match_classes(ga, gb):
    """Match class slope vectors (K x d) of two fits by the permutation maximising mean cosine.

    Returns (perm, per-class cosine)."""
    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    K = len(ga)
    best = max(itertools.permutations(range(K)), key=lambda p: sum(cos(ga[k], gb[p[k]]) for k in range(K)))
    return best, np.array([cos(ga[k], gb[best[k]]) for k in range(K)])


def ari(a, b):
    """Adjusted Rand index of two label vectors."""
    a, b = np.asarray(a), np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    t = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(t, (ai, bi), 1)
    c2 = lambda x: x * (x - 1) / 2  # noqa: E731
    s = c2(t).sum(); sa = c2(t.sum(1)).sum(); sb = c2(t.sum(0)).sum(); e = sa * sb / c2(len(a))
    return float((s - e) / (0.5 * (sa + sb) - e)) if 0.5 * (sa + sb) != e else 1.0


def admissible(row):
    """One (K, lam_d) candidate evaluated on validation data. Returns (ok, failed checks)."""
    checks = (("gain", row["delta_val"] > 0), ("converged", row["n_converged"] >= (N_SEEDS + 1) // 2),
              ("mass", row["min_mass"] >= MIN_CLASS_MASS), ("class_origins", min(row["map_origins"]) >= MIN_CLASS_ORIGINS),
              ("class_eff_rows", min(row["eff_rows"]) >= MIN_CLASS_EFF_ROWS), ("stab_cos", row["cos"] >= STAB_COS),
              ("stab_ari", row["ari"] >= STAB_ARI), ("discrim", row["discrim"] >= MIN_DISCRIM))
    fails = [k for k, ok in checks if not ok]
    return not fails, fails


def select_spec(rows):
    """Smallest admissible K whose validation gain is within one cluster SE of the best admissible gain;
    within that K, the larger lam_d. None if nothing is admissible."""
    adm = [r for r in rows if admissible(r)[0]]
    if not adm:
        return None
    best = max(adm, key=lambda r: r["delta_val"])
    band = [r for r in adm if r["delta_val"] >= best["delta_val"] - best["se_val"]]
    k = min(r["K"] for r in band)
    return max((r for r in band if r["K"] == k), key=lambda r: r["lam_d"])


def stability(fits):
    """Best two converged seeds by objective: min matched cosine over classes and ARI of MAP labels."""
    ok = sorted([f for f in fits if f["converged"]], key=lambda f: f["obj"])
    if len(ok) < 2:
        return 0.0, 0.0, ok
    a, b = ok[0], ok[1]; K = a["K"]
    _, cs = match_classes(a["g"].reshape(K, -1), b["g"].reshape(K, -1))
    has = a["cnt"] > 0
    return float(cs.min()), ari(a["r"][has].argmax(1), b["r"][has].argmax(1)), ok
