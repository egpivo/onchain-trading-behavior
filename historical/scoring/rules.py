"""Stage 1a frozen constants and decision rules (pure functions). Thresholds are the draft's (CP_MODEL_PROTOCOL_DRAFT.md §6,
CP_BENCHMARK_AND_IDENTIFICATION.md §3, CP_REPLICATION_PROTOCOL_DRAFT.md §4) and are fixed by the Stage 1a freeze commit."""
from __future__ import annotations

import numpy as np

from realdata.conditional_policy import stage1_rules as R1

SEED = 20261029
K_SET = (2, 3, 4, 5)
LAM_A_GRID = (0.3, 1.0, 3.0)
LAM_B = 1e-3
LAM_D_GRID = (0.3, 3.0)
N_SEEDS = 6
N_NULL, NULL_SEEDS = 19, 2
N_BOOT = 400
ALPHA_ONE_SIDED = 0.05 / 3                     # Bonferroni over DIR, SIZE, BID
C3_REL_MIN = R1.C3_REL_MIN                     # D >= 0.10 x D_state
STAB_COS, STAB_ARI, MIN_CLASS_MASS, MIN_DISCRIM = R1.STAB_COS, R1.STAB_ARI, R1.MIN_CLASS_MASS, R1.MIN_DISCRIM
MIN_CLASS_ORIGINS, MIN_CLASS_EFF_ROWS = 30, 20_000
MIN_TRAIN_ROWS = 30                            # repeat origin: >= 30 complete-case TRAIN rows in the action's population
CAP_PER_ORIGIN_MONTH = 500                     # fitting cap; primary held-out evaluation is UNCAPPED
DISJOINT_SHARE = 0.20                          # origin-disjoint withheld share (sha256(salt || address) order)
FEATURES = ("GAP", "RS", "RM", "VOL", "BF", "DEPTH1", "IMP", "IMP_ASYM")
COLLINEARITY_PRIORITY = ("GAP", "RS", "RM", "VOL", "BF", "IMP", "DEPTH1", "IMP_ASYM")
SPEARMAN_MAX = 0.90
CALENDAR = ("HS1", "HC1", "HS2", "HC2", "WKND")
OMIT_VARIANTS = {"-LIQ": ("drop", ("DEPTH1", "IMP", "IMP_ASYM")), "-CEX-short": ("drop", ("RS", "RM")),
                 "-FEE/VOL": ("drop", ("BF", "VOL")), "+CAL": ("add", CALENDAR)}
OMIT_SEEDS = 2
PRIMARY_BF_TIER = "VERIFIED_LINK_AND_EIP1559"
SENSITIVITY_BF_TIERS = ("VERIFIED_LINK_AND_EIP1559", "VERIFIED_EIP1559", "EXACT_DIRECT_UNLINKED", "EXACT_COMPUTED_FROM_PARENT")


def seed_for(*parts):
    """deterministic seed offset from labels (no Python hash randomisation)"""
    import hashlib
    return SEED + int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) % 1_000_000


def admissible(row):
    """row: one (K, lam_d) candidate on VAL. Every check of CP_BENCHMARK_AND_IDENTIFICATION.md §3; returns (ok, failed checks)"""
    checks = (("gain", row["delta_val"] > 0), ("converged", row["n_converged"] >= (N_SEEDS + 1) // 2),
              ("mass", row["min_mass"] >= MIN_CLASS_MASS), ("class_origins", min(row["map_origins"]) >= MIN_CLASS_ORIGINS),
              ("class_eff_rows", min(row["eff_rows"]) >= MIN_CLASS_EFF_ROWS), ("stab_cos", row["cos"] >= STAB_COS),
              ("stab_ari", row["ari"] >= STAB_ARI), ("discrim", row["discrim"] >= MIN_DISCRIM))
    fails = [k for k, ok in checks if not ok]
    return not fails, fails


def structural_ok(row):
    """V3 re-check on the W_EXP refit (no held-out gain available): every admissibility check except `gain`"""
    ok, fails = admissible({**row, "delta_val": 1.0})
    return ok, fails


def select_spec(rows):
    """smallest admissible K whose D_VAL is within one origin-cluster SE of the best admissible D_VAL; within that K, the larger
    lam_delta among its admissible rows inside the band (parsimony). None if nothing is admissible."""
    adm = [r for r in rows if admissible(r)[0]]
    if not adm:
        return None
    best = max(adm, key=lambda r: r["delta_val"])
    band = [r for r in adm if r["delta_val"] >= best["delta_val"] - best["se_val"]]
    k = min(r["K"] for r in band)
    return max((r for r in band if r["K"] == k), key=lambda r: r["lam_d"])


def c3_status(r):
    """(a) ci_lo > 0, (b) D >= 0.10 D_state, (c) D > null max, (d) D(B1 vs B0+) > 0, (e) admissible in V2 and V3.
    The parametric null (c) is computed only when (a), (b), (d), (e) pass: otherwise the claim fails whatever (c) gives, and (c) is
    reported as NOT_RUN. support_ok / completed give INCONCLUSIVE as in the draft."""
    if not r["support_ok"]:
        return "INCONCLUSIVE", ["support"]
    if not r["completed"]:
        return "INCONCLUSIVE", ["incomplete"]
    pre = (("ci_lo", r["ci_lo"] > 0), ("relative", r["delta_state"] > 0 and r["delta"] >= C3_REL_MIN * r["delta_state"]),
           ("b0plus", r["delta_b0plus"] > 0), ("stable", bool(r["stable"])))
    fails = [k for k, ok in pre if not ok]
    if fails:
        return "FAIL", fails + ["null:NOT_RUN"]
    if r.get("null_max") is None:
        return "INCONCLUSIVE", ["null_missing"]
    return ("PASS", []) if r["delta"] > r["null_max"] else ("FAIL", ["null"])


def stability(fits):
    """best two converged seeds by objective: per-class matched cosine (min over classes) and ARI of MAP labels (origins with rows)"""
    ok = sorted([f for f in fits if f["converged"]], key=lambda f: f["obj"])
    if len(ok) < 2:
        return 0.0, 0.0, ok
    a, b = ok[0], ok[1]; K = a["K"]
    perm, cs = R1.match_classes(a["g"].reshape(K, -1), b["g"].reshape(K, -1))
    has = a["cnt"] > 0
    return float(cs.min()), R1.ari(a["r"][has].argmax(1), b["r"][has].argmax(1)), ok


def withheld(origins):
    """the frozen origin-disjoint set: the DISJOINT_SHARE of origins with the smallest sha256(salt || address)"""
    import hashlib
    o = sorted(set(origins), key=lambda a: hashlib.sha256(f"{SEED}{a}".encode()).hexdigest())
    return set(o[:int(np.floor(DISJOINT_SHARE * len(o)))])
