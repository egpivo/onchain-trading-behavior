"""Read manuscript values from the released result files and compare them with the printed values.

Usage:
    python scripts/manuscript_values.py HF_DIR
where HF_DIR is a local copy of the Hugging Face dataset (only the JSON files under results/ are read), e.g.
    hf download onchain-trading-research/onchain-trading-behavior-data --repo-type dataset \
        --include "results/scores/*" --local-dir HF_DIR

Each check names a manuscript table or figure, the released file, the key path inside it, and the value as
printed in the manuscript, compared after rounding the stored value to the printed number of decimals.

This is anchor-value verification: it shows that the printed values are the stored results. It is not an
independent numerical reproduction: it reads stored outputs only, and fits, rescores and recomputes nothing.
It covers anchor values of every table and figure with data, not every cell; docs/REPRODUCTION.md has the
complete mapping. Exit status 1 if any value disagrees or is missing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

S = "results/scores/"
WRES = S + "test_period/results/{}/wres_results.json"
MON = S + "monthly/test_period_by_month/{}.json"
P2E = S + "weth_usdt_001_followups/p2/run1/p2_evidence.json"
PRE = S + "test_period/preserved/{}/prelock_DIR.json"
DEV = S + "test_period/preserved/development_pool/run/prelock_DIR.json"
CHECKS = [
    # (manuscript item, released file, key path, value as printed, decimals printed)
    ("Figure 1", S + "descriptive/eda_motivation.json", "eligible_training", 1063, 0),
    ("Figure 1", S + "descriptive/eda_motivation.json", "marked_training", 331, 0),
    ("Table 2", WRES.format("P2"), "DIR.D", 0.118, 3),
    ("Table 2", WRES.format("P2"), "DIR.D_se", 0.010, 3),
    ("Table 2", WRES.format("P2"), "DIR.boot_q.q_lo", 0.095, 3),
    ("Table 2", S + "test_period/baselines/baselines_P2.json", "baselines.B2_arb.ratio_to_D_class", 0.55, 2),
    ("Table 3 / Figure 4", MON.format("P1"), "full.class_minus_shared.operator.ci95.0", 0.041, 3),
    ("Table 3 / Figure 4", MON.format("P1"), "full.class_minus_shared.operator.ci95.1", 0.119, 3),
    ("Table 3 / Figure 4", P2E, "contrasts.k3_minus_shared.operator.ci95.0", 0.091, 3),
    ("Table 3 / Figure 4", P2E, "contrasts.k3_minus_shared.operator.ci95.1", 0.157, 3),
    ("Table 3 / Figure 4", MON.format("P2"), "full.class_minus_shared.operator_equal.D", 0.032, 3),
    ("Table 3 / Figure 4", MON.format("P2"), "full.class_minus_richer.D", 0.116, 3),
    ("Table 3 / Figure 4", MON.format("P4"), "full.class_minus_richer.operator_equal.D", -0.052, 3),
    ("Figure 3 / Table 4", S + "descriptive/gap_response_pools.json", "P0.total_median.1", -3.39, 2),
    ("Table 4", S + "descriptive/gap_response_pools.json", "P4.total_median.0", -9.64, 2),
    ("Table 4", S + "descriptive/gap_response_pools.json", "P4.total_min.0", -10.00, 2),
    ("Table 5", P2E, "contrasts.k3_minus_rule.D", 0.053, 3),
    ("Table 5", P2E, "contrasts.k2_minus_rule.D", 0.042, 3),
    ("Table 6", S + "weth_usdt_001_followups/p2/econ1/p2_economics.json", "B_signed.<=-5.share_of_swaps", 0.14, 2),
    ("Section 3.5 / Figure 5", S + "monthly/oct_nov_extension/P2_2026-10.json", "contrasts.class_minus_shared.D", 0.057, 3),
    ("Table 7", WRES.format("P2"), "DIR.attrition_wres.totals.all", 3747579, 0),
    ("Table 7", WRES.format("P2"), "DIR.attrition_wres.totals.non_solver", 3717732, 0),
    ("Table 7", WRES.format("P2"), "DIR.attrition_wres.totals.state_without_bf", 2895416, 0),
    ("Table 7", WRES.format("P2"), "DIR.attrition_wres.totals.fitted_origins", 698355, 0),
    ("Table 7", DEV, "attrition.0.totals.all", 3294134, 0),
    ("Table 7", DEV, "attrition.0.totals.bf_primary_tier", 824108, 0),
    ("Table 7", DEV, "attrition.0.totals.fitted_origins", 285791, 0),
    ("Table 8", S + "weth_usdt_001_followups/p2/counts/counts_P1.json", "eligible_ge20", 2916, 0),
    ("Table 8 / Table 12", S + "test_period/preserved/cross_pool.json", "n_fitted.P2", 3849, 0),
    ("Table 9", S + "weth_usdt_001_followups/p2/counts/counts_P2.json", "multi_swap.share_multi", 0.023, 3),
    ("Table 10", PRE.format("P2"), "V2.candidates[K=3,lam_d=3].delta_val", 0.126, 3),
    ("Table 10", PRE.format("P2"), "V2.candidates[K=3,lam_d=3].se_val", 0.012, 3),
    ("Table 10", PRE.format("P2"), "V2.candidates[K=4,lam_d=3].eff_rows.min", 109389, 0),
    ("Table 10", PRE.format("P3"), "V2.candidates[K=2,lam_d=3].delta_val", 0.033, 3),
    ("Table 10", PRE.format("P3"), "V2.candidates[K=5,lam_d=3].eff_rows.min", 2290, 0),
    ("Table 11", S + "smooth_benchmark/test_a_dev_P2.json", "contrasts.K3-smooth_gap.swap_weighted", 0.018, 3),
    ("Table 13", S + "class_c/step3c_results.json", "overall.opposition_C_minus_A", 1.39, 2),
    ("Table 14", WRES.format("P0"), "DIR.secondaries.origin_disjoint.D", 0.123, 3),
]


def get(obj, path: str):
    """Dotted key path. An integer part indexes a list; `name[k=v,...]` picks the one list element whose fields
    equal the given numbers; a final `min` takes the minimum of a list. A dict holding a scalar `D` yields it."""
    for part in path.split("."):
        if "[" in part and part.endswith("]"):
            name, sel = part[:-1].split("[", 1)
            want = {k: float(v) for k, v in (x.split("=") for x in sel.split(","))}
            hits = [e for e in obj[name] if all(float(e.get(k, "nan")) == v for k, v in want.items())]
            if len(hits) != 1:
                raise KeyError(f"{part}: {len(hits)} matches")
            obj = hits[0]
        elif part == "min" and isinstance(obj, list):
            obj = min(obj)
        elif isinstance(obj, list):
            obj = obj[int(part)]
        elif isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            raise KeyError(part)
    if isinstance(obj, dict) and "D" in obj and not isinstance(obj["D"], dict):
        obj = obj["D"]
    return obj


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__); return 2
    root, bad = Path(argv[0]), 0
    for item, f, key, printed, dec in CHECKS:
        try:
            v = get(json.loads((root / f).read_text()), key)
            ok = round(float(v), dec) == round(float(printed), dec)
            msg = f"{float(v):.{dec + 1}f}" if dec else f"{v:,.0f}" if isinstance(v, float) else f"{v:,}"
        except (OSError, KeyError, IndexError, ValueError, TypeError) as e:
            ok, msg = False, f"MISSING ({type(e).__name__}: {e})"
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'}  {item:<22} {f.removeprefix(S)} :: {key} = {msg}  (printed {printed})")
    print(f"{len(CHECKS) - bad} of {len(CHECKS)} values agree")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
