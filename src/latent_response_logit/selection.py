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
    ga, gb = np.asarray(ga, float), np.asarray(gb, float)
    if ga.ndim != 2 or ga.shape != gb.shape or len(ga) == 0:
        raise ValueError(f"class slope arrays must be non-empty K x d of equal shape, got {ga.shape} and {gb.shape}")
    K = len(ga)
    best = max(itertools.permutations(range(K)), key=lambda p: sum(cos(ga[k], gb[p[k]]) for k in range(K)))
    return best, np.array([cos(ga[k], gb[best[k]]) for k in range(K)])


def ari(a, b):
    """Adjusted Rand index of two label vectors."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"label vectors must be 1-D of equal length, got {a.shape} and {b.shape}")
    if len(a) == 0:
        raise ValueError("ARI is undefined for empty label vectors")
    if len(a) == 1:
        return 1.0  # one item: both partitions are identical
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    t = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(t, (ai, bi), 1)
    c2 = lambda x: x * (x - 1) / 2  # noqa: E731
    s = c2(t).sum(); sa = c2(t.sum(1)).sum(); sb = c2(t.sum(0)).sum(); e = sa * sb / c2(len(a))
    return float((s - e) / (0.5 * (sa + sb) - e)) if 0.5 * (sa + sb) != e else 1.0


_SCALARS = ("delta_val", "min_mass", "cos", "ari", "discrim")
_LISTS = ("map_origins", "eff_rows")


def check_candidate(row):
    """Reject a candidate whose metrics are missing, non-finite or malformed (it is not silently
    treated as failing or passing)."""
    missing = [k for k in ("K", "n_converged") + _SCALARS + _LISTS if k not in row]
    if missing:
        raise ValueError(f"candidate is missing metrics: {missing}")
    if int(row["K"]) != row["K"] or row["K"] < 2:
        raise ValueError(f"K must be an integer >= 2, got {row['K']}")
    if int(row["n_converged"]) != row["n_converged"] or not 0 <= row["n_converged"] <= N_SEEDS:
        raise ValueError(f"n_converged must be an integer in 0..{N_SEEDS}, got {row['n_converged']}")
    bad = [k for k in _SCALARS if not np.isfinite(float(row[k]))]
    if bad:
        raise ValueError(f"non-finite metrics: {bad}")
    for k in _LISTS:
        v = np.asarray(row[k], float)
        if v.ndim != 1 or len(v) != row["K"] or not np.isfinite(v).all():
            raise ValueError(f"{k} must hold exactly K={row['K']} finite per-class values, got {len(np.atleast_1d(v))}")


def admissible(row):
    """One (K, lam_d) candidate evaluated on validation data. Returns (ok, failed checks)."""
    check_candidate(row)
    checks = (("gain", row["delta_val"] > 0), ("converged", row["n_converged"] >= (N_SEEDS + 1) // 2),
              ("mass", row["min_mass"] >= MIN_CLASS_MASS), ("class_origins", min(row["map_origins"]) >= MIN_CLASS_ORIGINS),
              ("class_eff_rows", min(row["eff_rows"]) >= MIN_CLASS_EFF_ROWS), ("stab_cos", row["cos"] >= STAB_COS),
              ("stab_ari", row["ari"] >= STAB_ARI), ("discrim", row["discrim"] >= MIN_DISCRIM))
    fails = [k for k, ok in checks if not ok]
    return not fails, fails


def select_spec(rows):
    """Smallest admissible K whose validation gain is within one cluster SE of the best admissible gain;
    within that K, the larger lam_d. None if nothing is admissible."""
    for r in rows:
        if not (np.isfinite(r.get("se_val", np.nan)) and r["se_val"] >= 0):
            raise ValueError(f"se_val must be finite and >= 0, got {r.get('se_val')}")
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
    if b["K"] != K:
        raise ValueError(f"fits have different K ({K} and {b['K']})")
    if np.size(a["g"]) != np.size(b["g"]) or np.size(a["g"]) % K:
        raise ValueError("class slope arrays differ in size or are not divisible by K")
    if np.shape(a["r"]) != np.shape(b["r"]) or np.shape(a["r"])[1:] != (K,) or np.shape(a["cnt"]) != (np.shape(a["r"])[0],):
        raise ValueError("membership arrays r and counts cnt must match across fits (n_o x K, n_o)")
    if not (np.asarray(a["cnt"]) > 0).any():
        raise ValueError("no address has fitting rows")
    _, cs = match_classes(a["g"].reshape(K, -1), b["g"].reshape(K, -1))
    has = a["cnt"] > 0
    return float(cs.min()), ari(a["r"][has].argmax(1), b["r"][has].argmax(1)), ok
