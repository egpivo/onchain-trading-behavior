"""Read manuscript values from the released result files and compare them with the printed values.

Usage:
    python scripts/manuscript_values.py HF_DIR
where HF_DIR is a local copy of the Hugging Face dataset (only the JSON files under results/ are read), e.g.
    hf download onchain-trading-research/onchain-trading-behavior-data --repo-type dataset \
        --include "results/scores/*" --local-dir HF_DIR

Each check names a manuscript table or figure, the released file, the key path inside it, and the value as
printed in the manuscript (at its printed precision). The script reads stored outputs only: it fits nothing
and recomputes nothing. It covers one or more anchor values per table and figure, not every cell; see
docs/REPRODUCTION.md for the complete mapping. Exit status 1 if any value disagrees or is missing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

S = "results/scores/"
WRES = S + "test_period/results/{}/wres_results.json"
CHECKS = [
    # (item, file, key path, printed value, decimals)
    ("Figure 1", S + "descriptive/eda_motivation.json", "training_rows", 285791, 0),
    ("Table 2", WRES.format("P2"), "DIR.D", 0.1176, 4),
    ("Table 2", WRES.format("P2"), "DIR.D_se", 0.0105, 4),
    ("Table 2", WRES.format("P2"), "DIR.boot_q.q_lo", 0.0953, 4),
    ("Table 2", S + "test_period/baselines/baselines_P2.json", "baselines.B2_arb.ratio_to_D_class", 0.548, 3),
    ("Table 3", S + "monthly/test_period_by_month/P2.json", "full.class_minus_shared.operator_equal.D", 0.0316, 4),
    ("Table 3 / Table 2", WRES.format("P2"), "DIR.D_capped", 0.116, 3),
    ("Figure 3 / Table 4", S + "descriptive/gap_response_pools.json", "P0.total_median.1", -3.39, 2),
    ("Table 4", S + "descriptive/gap_response_pools.json", "P4.total_median.0", -9.64, 2),
    ("Table 4", S + "descriptive/gap_response_pools.json", "P4.total_min.0", -10.00, 2),
    ("Table 5", S + "weth_usdt_001_followups/p2/run1/p2_evidence.json", "contrasts.k3_minus_rule.D", 0.0532, 4),
    ("Table 5", S + "weth_usdt_001_followups/p2/run1/p2_evidence.json", "contrasts.k2_minus_rule.D", 0.0424, 4),
    ("Table 6", S + "weth_usdt_001_followups/p2/econ1/p2_economics.json", "B_signed.<=-5.share_of_swaps", 0.141, 3),
    ("Figure 5", S + "monthly/oct_nov_extension/P2_2026-10.json", "contrasts.class_minus_shared.D", 0.0565, 4),
    ("Table 8", S + "weth_usdt_001_followups/p2/counts/counts_P1.json", "eligible_ge20", 2916, 0),
    ("Table 8 / Table 12", S + "test_period/preserved/cross_pool.json", "n_fitted.P2", 3849, 0),
    ("Table 9", S + "weth_usdt_001_followups/p2/counts/counts_P2.json", "multi_swap.share_multi", 0.0230, 4),
    ("Table 11", S + "smooth_benchmark/test_a_dev_P2.json", "contrasts.K3-smooth_gap.swap_weighted", 0.0176, 4),
    ("Table 13", S + "class_c/step3c_results.json", "overall.opposition_C_minus_A", 1.39, 2),
    ("Table 14", WRES.format("P0"), "DIR.secondaries.origin_disjoint.D", 0.1232, 4),
]


def get(obj, path: str):
    """Dotted key path; integer parts index lists; a part may itself contain '-' or '<='."""
    for part in path.split("."):
        if isinstance(obj, list):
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
            msg = f"{float(v):.{max(dec, 1)}f}" if dec else f"{v}"
        except (OSError, KeyError, IndexError, ValueError, TypeError) as e:
            ok, msg = False, f"MISSING ({type(e).__name__}: {e})"
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'}  {item:<18} {f.removeprefix(S)} :: {key} = {msg}  (printed {printed})")
    print(f"{len(CHECKS) - bad} of {len(CHECKS)} values agree")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
