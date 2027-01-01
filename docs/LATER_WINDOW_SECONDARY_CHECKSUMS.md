# Later window: secondary-model scoring checksums (addendum)

**Status: added to the formal analysis on 2027-01-01 (owner decision).** This addendum records the checksums of the window scoring code for the two secondary models of the approved test plan v1.0: K = 2 and the gap-closing rule (B2_arb). It supplements `docs/LATER_WINDOW_FREEZE_CHECKSUMS.md` (Section 2), which recorded both fits but no window scoring code at the freeze. Nothing in that record changes. The four core models, the core scoring code and the collector stay exactly as frozen there.

| Item | State |
|---|---|
| Secondary scoring code written | 2027-01-01 14:26 UTC, research commit `21642a5ee5de9cc1230cd67f7c78d0b4b09d9ab6` |
| Window opened | 2027-01-01 00:00 UTC (plan Section 2) |
| First collection of window data | scheduled for 2027-01-02 03:00 UTC. No data from the window had been collected when the code was written or when the owner decided to include it |
| Owner decision to include the secondary comparisons | 2027-01-01, about 14:50 UTC, by Wen-Ting: implement the secondary scoring exactly as plan v1.0 defines it and include it in the formal analysis, with these checksums public before any window data are collected |
| This file merged into the public record | PENDING: passes when this pull request is merged |

**Timing, stated plainly.** Plan Section 3 requires the secondary models' specification, inputs, scoring code and fits to be final, with checksums in the public record, "before any data from the window are collected". The code was written after the window opened (00:00 UTC) and after the core freeze record, but before any window data were collected. If this file is not on main before the first collection, both comparisons are reported as unavailable, with that reason (plan Section 3).

Test plan: `docs/LATER_WINDOW_TEST_PLAN.md` version 1.0, merged in #7 (merge commit `05a04fa7c3617ada063df9e54c43e1a6729a9372`), SHA-256 `7d49f1fa2627805804e5ad70f740a5673fde2fc333fff2e7f173b8dfb70fcf64`.

## 1. Fits (reused unchanged; plan Section 3)

| Model | File | SHA-256 | Status |
|---|---|---|---|
| K = 2 | `k2_fit.pkl` (stored fit, not refitted; public release `34e4b54a`) | `002a36ddd2b4ae90aed4b315ee0afa9d935df0a804f00c7394f413117f3ccc9c` | same file and hash as in the freeze record; no refit |
| Gap-closing rule (B2_arb) | `b2_arb_fit.pkl` (the single refit of 2026-12-30 from `historical/scoring/baselines.py` at `f14121a`) | `1050446c37b00a529f991af7180d79633e18cdd371a4daa1cd8908b7e4ffa693` | same file and hash as in the freeze record; no refit |

No fit was run, no parameter was added and no threshold was chosen. The B2_arb reproduction check is the one recorded in the freeze record (gain 0.0644457 against the archived 0.0644436851, within 0.0005). It was not rerun.

**Authorization of the gap-closing rule: PARTIAL.** The refit was authorized on 2026-12-30 and the rule was confirmed by the co-author on 2026-12-30. Both authors' approval of this candidate is not recorded, and the checklist item `p2-secondary` is unconfirmed.

## 2. What the code computes (plan Section 4)

"Class model minus each eligible secondary model on the same scoring rows, reported as secondary comparisons."

- **Rows:** the rows the core scoring code scored, rebuilt with the same design functions. The run stops if the row count, the operator count or the frame hash differs from the core record.
- **Log scores:** per swap, with the frozen V1 row log-likelihood, for the class model and for each secondary fit (both are V1 class-structure objects with two groups; the gap-closing rule's groups are fixed).
- **Contrast:** the paired difference in log score, with every swap weighted equally.
- **Interval:** 95%, from the operator bootstrap of plan Section 4 (stored V1 operator mapping, 2,000 draws, seed 20261128). The draws are those of the core contrasts.
- **No reading:** the 0.010 reading and the conclusion table apply to the two main contrasts only. The secondary comparisons do not affect the main conclusion.
- **Eligibility:** a required input for each model, either eligible (with its record) or unavailable (with the reason). The code never decides it.

Before unpickling, each fit's SHA-256 is compared with the value above. Each fit is then cross-checked against the frozen class model: origin order (bit-identical address centers), penalties and shapes, and for the gap-closing rule the refit, frame and origin-order hashes, the group sizes 3,398 / 451 and the recorded reproduction check.

The core scoring output is unchanged. With the real frozen models on a synthetic frame, the core output is byte-identical at the frozen commit's core code and at `21642a5` (SHA-256 `d753f2c8ff2a8e454655cc4fb160241df538cd783b157b8c4d4a32b49d3620e0`). No core file changed. No window data, original test-period rows or October–November directions were read in writing or checking this code, and nothing real was scored. Evidence record SHA-256: `3407cffdab9539e48ca37a8f50c806ed53e2971d3258d9fe0c1046fd06004a5d`.

## 3. Code

Research code repository `egpivo/onchain-trading-behavior-research` (to be released after scoring, plan Section 7), commit `21642a5ee5de9cc1230cd67f7c78d0b4b09d9ab6`. The secondary scoring code imports only files already listed in Section 5 of the freeze record, at the same hashes. Python 3.13; numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, pyarrow 26.0.0 (`requirements/analysis.lock.txt`, unchanged).

Scoring code:
```
906aa11f4d1fdff6ef82fff617b0dacc79d6d497473373d2b9297166cc927b85  prospective/secondary/__init__.py
c83903480b90e6f1a140da3e860c32f1a25d34ac832463888c28d6855506fbe3  prospective/secondary/artifacts.py
7a10715fa905f9405987ccb402662b6be294a712e1caf4b8bf430dcaf26ab05f  prospective/secondary/pipeline.py
2c7b28d53506e6d77f741f91d1cfc7da081e6c32cbc2709eb3b577a12fc5f765  prospective/secondary/score.py
```

Tests and evidence script (synthetic data only):
```
4dc515e9bb8c5ea104cf603e89bc4f0c8d11cc0dff1f575fe54cbaf7536b1b93  prospective/secondary/_synth.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  prospective/secondary/evidence/__init__.py
bfd15bc7934f6c09178a32c680055f79cb51ef500301c9d904cee0f798c6ff9c  prospective/secondary/evidence/secondary_evidence.py
682bf9ac8b81e10aa186b1754d4e555fd85d1c7433b484b33ee46facd2b0f0c6  prospective/secondary/test_artifacts.py
e3b6c39e45c5993309c6885a74fc91ad8869e1a6d743d60e084bdc9a8adbf7c5  prospective/secondary/test_pipeline.py
85a0392c0cfd5edd3382473590d9ef1d15bb61562b5afbea5031ce9cd1785159  prospective/secondary/test_score.py
```

These hashes are unchanged in later research commits, which change only documentation and evidence records.
