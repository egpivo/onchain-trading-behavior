# Later window: freeze checksums

**Status: FROZEN on 2027-01-01 (owner-led).** The four core models (Section 1) and the scoring code at research commit `4d76dc96119ac71af3f38f31a3c176b0814069ae` (Section 5), including the collector, are frozen, and their checksums are recorded here. The freeze was recorded by Wen-Ting under the approved test plan v1.0 (Section 7: the freeze is Wen-Ting's). Data collection for 2027-01-01 onward starts only after this record is on main.

| Gate | State |
|---|---|
| Core models frozen (decision A, recorded by the owner) | PASSED, 2027-01-01 |
| Scoring code and collector frozen at `4d76dc9` | PASSED, 2027-01-01 |
| This file merged into the public record | PENDING: passes when this pull request is merged |
| Collection of window data authorized | CLOSED: a separate step after this record is on main; no data from the window have been collected |

Recorded open item that does not block the freeze: the co-author's agreement to the largest-operator ranking (Section 3) is not yet recorded.

Test plan: `docs/LATER_WINDOW_TEST_PLAN.md` version 1.0, merged in #7 (merge commit `05a04fa7c3617ada063df9e54c43e1a6729a9372`, 2026-12-31 17:00 UTC), SHA-256 `7d49f1fa2627805804e5ad70f740a5673fde2fc333fff2e7f173b8dfb70fcf64`.

Window: WETH/USDT 0.01%, 2027-01-01 00:00 UTC to 2027-03-31 23:59:59 UTC. It is extended once, to 2027-06-30, only if the support check fails (plan Section 2). No data from the window are collected before this file is in the public record.

## 1. Core models (plan Section 3)

| Model | File | SHA-256 | Status |
|---|---|---|---|
| Class model (K = 3) and shared-response model | `refit_DIR.pkl` (stored V1 fit, not refitted; public release `34e4b54a`) | `dd2a290084562a83d366d9b88a6c215645e2581d4248a0a404d7825afde43544` | frozen (2027-01-01) |
| Smooth-Gap | `smooth_gap_fit.pkl` (refitted once on 2026-12-30; 3 df, penalty 3.0) | `2828f781cf3e98f3185afd6aa70847d3b72f25378cea07f4014bbf6e71f9bd83` | frozen (2027-01-01) |
| Smooth-All | `smooth_all_fit.pkl` (refitted once on 2026-12-30; 3 df, penalty 3.0) | `8e5b2f9c4e315e91f701881c1ec5658738bf7905027bafdbe31418d0e9c26fcd` | frozen (2027-01-01) |
| Section 3 quantities, stored with the four | `section3_quantities.json` | `a0ea0926faea0207dc25274daa7d614e2faa22693b2963df77ccbda0a862805c` | frozen (2027-01-01) |

Fitting data: the V1 fitting rows (`wexp_fit`) of the V1 WETH/USDT 0.01% frame, SHA-256 `192acd659d01b886b7ac15d1b414f97c0b6b6f3c74c66c2669eb35e017f4e817`. The data run through December 2025 only.

These four entries were checked again on 2027-01-01. Their full SHA-256 values match the candidate copy, a fresh download from the candidate store, the store's file records and the scoring code's pinned values. The check is recorded in `prospective/freeze_entries/B2_CORE_FOUR_FINAL_ENTRIES.md` at research commit `4d76dc9`. On 2027-01-01 the owner recorded these four files and the Section 3 quantities as final (decision A), with no refit, and they are frozen with the SHA-256 values above.

Operator mapping (stored V1 mapping, plan Section 4): `per_origin.parquet`, SHA-256 `b8411205d9580d0dd6c1f52faeec5303ae6ecbd3723a5795d281adb206472fd0`. It has 1,677 operators, and only the columns origin and operator are used.

## 2. Secondary models (plan Section 3)

| Model | File | SHA-256 | Status |
|---|---|---|---|
| K = 2 | `k2_fit.pkl` (stored fit, not refitted; public release `34e4b54a`) | `002a36ddd2b4ae90aed4b315ee0afa9d935df0a804f00c7394f413117f3ccc9c` | fit recorded; **no window scoring code at the freeze: not frozen for the window, reported as unavailable** |
| Gap-closing rule (B2_arb) | `b2_arb_fit.pkl` (the single refit of 2026-12-30 from `historical/scoring/baselines.py` at `f14121a`; reused, not refitted again) | `1050446c37b00a529f991af7180d79633e18cdd371a4daa1cd8908b7e4ffa693` | fit recorded; **no window scoring code at the freeze: not frozen for the window, reported as unavailable** |

Gap-closing rule, reproduction check on the original V1 test swaps (698,355), run once on 2026-12-30:
- gain over the shared-response model: 0.0644457 nats per swap;
- archived value: 0.0644436851;
- difference: 0.0000020, within the tolerance of 0.0005;
- groups: 3,398 unmarked and 451 marked, as archived.

This is a check that the published code reproduces the archived result. It is not a model selection or tuning step. Validation record SHA-256: `1960182c796740d61daed8f3f7e7344dbf3790e3b786d1c6c77138d0f738ef56`.

Neither secondary model had window scoring code at the freeze. Their comparisons are therefore reported as unavailable, with this reason (plan Section 3).

**Addendum (2027-01-01).** Window scoring code for both secondary models was written later the same day, before any window data were collected, and the owner decided to include the secondary comparisons. Its checksums are in [`LATER_WINDOW_SECONDARY_CHECKSUMS.md`](LATER_WINDOW_SECONDARY_CHECKSUMS.md). The text above is kept as recorded at the freeze. If that addendum is not in the public record before the first window collection, the statement above applies.

## 3. Rules recorded before the freeze (not part of the two main contrasts)

The specifications below were recorded on 2027-01-01 in a specification record that resolves each open item against the plan first and the V1 code second. They are implemented at research commit `4d76dc9`. The code hashes are in Section 5.

| Rule | Plan reference | Recorded specification | Code |
|---|---|---|---|
| Largest operator, for "both contrasts without the largest operator" | Section 4 | Rank operators by scored swaps over the window actually scored (3 or 6 months). Count on the scored rows' operator labels only, after the window is built and before any direction is read. Exclude one operator, identified once, from both contrasts and both weightings. Ties go by descending count, then ascending stored operator code. Use fresh draws (2,000, seed 20261128) over the remaining operators. Report estimates and 95% intervals only, with no reading-table verdict, plus the excluded operator's share of scored swaps | `prospective/scorer/largest_operator.py`, called from `score.py` |
| Class C exploratory tests | Section 5 | Class C is the K = 3 class with the largest total gap response (stored class counts 568 / 3,022 / 259). Weights are the stored class C memberships. The cells are gap ≥ +5 bp and gap ≤ −5 bp. A cell needs at least 1,000 weighted swaps and at least 20 operators, where an operator counts if it has a swap in the cell from an address with membership above 0.5. A cell without support is marked insufficient support, and no spread that needs it is reported. If the lagged baseline lacks support, no timing difference is reported. The recurrence check uses all scored swaps and the lagged gap. The timing test uses the common sample (all pool prices available, every exchange close within 2 s), is read on G_NEW with S1 shown beside it, and uses shared draws. The routing test uses scored swaps that are the only Uniswap v3 swap of their transaction, with the lagged gap. Intervals use the operator draws of Section 4 (2,000, seed 20261128). A draw that leaves a supported cell empty stops the run | `prospective/scorer/classc.py`, `realdata/conditional_policy/t0/timing.py` |
| Shuffled-direction pipeline test | Section 7 | A real-data run on October–November 2026, which is outside the original test period. Directions are permuted uniformly within each UTC calendar month, across all addresses and operators, on all rows read. Seed 20261231, with one identical repeat, and the four core models. Outputs are sealed and not opened before the window is scored. The pass criteria are non-numerical: completion, gates, schema, finiteness, byte-identical repeats and frame consistency | `prospective/shuffled_direction/` (harness, scheme, specification file) |

Class C results are exploratory and do not affect the two main contrasts of Section 4. Class C has not yet been run on real data. Its real-data inputs (transaction legs and 1-second exchange prices) need a historical re-collection of October–November 2026, which has not been done. The shuffled-direction run therefore did not compute class C.

## 4. Pre-freeze checks (already done, no window data)

- The model files in Sections 1 and 2 were downloaded again on 2027-01-01 from the candidate store, and their SHA-256 values matched. The operator mapping is not in that store and was not downloaded again; its SHA-256 was checked when the scoring code loaded it. A load-only check with the scoring code below passed, and nothing was scored.
- October–November 2026 (already scored): the design used for the later window gives the same scored rows, in the same order, with bitwise-identical state matrices, missingness and operator mapping as the path that produced the recorded October–November scores.
- Shuffled-direction run (Section 3), 2027-01-01, run once on the analysis machine. Code: research commit `8aa9bdc99923d270313e10ed4a4fa872892c5cc7`, whose tree is identical to `4d76dc9`. Input frame: the recorded October–November 2026 monthly frame, SHA-256 `9fe0b68d277778ce00b81cb0c553b8fcfc769d212c052093104a06deb96a50b0`, unchanged after the run. Only rows from 2026-10-01 to before 2026-12-01 were read; no original test-period rows and no window rows were read. Verdict: **PASS**. All checks passed, the support check selected 3 months, and the two repeats are byte-identical (output SHA-256 `a04957009d746a9e9b9dc9b3e9e7b9b64d477aaba2eba083d4449f70ca3c487e`, shuffled frame SHA-256 `50dc199562f1ad3eea50992b30379a915b9cbe0031e472a51c1693627dc8a146`). The outputs are sealed and were not opened. Run record SHA-256: `9ad8aadb468dc62430ae0c4401562ab885056d9fc861fa4f14e2e1281ff72644`.

## 5. Code

Research code repository `egpivo/onchain-trading-behavior-research` (to be released after scoring, plan Section 7), commit `4d76dc96119ac71af3f38f31a3c176b0814069ae`. Its tree is identical to the commit of the shuffled-direction run, `8aa9bdc`. The list below includes the full import closure of the scoring code, empty package files included, as well as the collector, the collection gate, the fitting drivers and the shuffled-direction harness. Python 3.13; numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, pyarrow 26.0.0 (`requirements/analysis.lock.txt`).

Frozen collector: `prospective/collector/collect.py`, SHA-256 `c76e9d6a6fcd68585dd3394001c81a1713d10889bc8d8478b32e6cbde61f5f96` at `4d76dc9`. Window data are collected only with a collector whose SHA-256 equals this value.

`prospective/scorer/adapter.py` turns the collector's files into frame inputs. Its hash is fixed by the frozen commit, but it has been tested only on synthetic data. A regression on real historical data has not been done; this is a recorded open item.

**Addendum (2027-01-01): `prospective/scorer/adapter.py` changed before any window data were collected.** The owner decided on 2027-01-01 to correct the adapter's Binance reference series. The text above and the checksum list below are kept as recorded at the freeze. For this one file, the list entry `dec0405e7e9cd6f7a1a1e5ffbed991d2fb687cbdb4783addc77ae3a7411dc5bc` is superseded by the new value below. The research freeze manifest records the change as revision R1 and keeps its original entry.

- **Discrepancy.**
  - The plan (Section 3, timing details) uses the "last Binance one-second close strictly before the target block timestamp, at most two seconds old" and calls this age limit "the paper's rule for ETHUSDT".
  - The paper's series was built by `realdata/atlas/reference.py` (`84e8ca6b…`, in the list below). It keeps only the one-second rows that have at least one trade.
  - The adapter as frozen kept every one-second row. A second without a trade repeats the close of the last trade, so under the two-second rule a stale close counted as fresh.
- **Impact if uncorrected.** On October–November 2026:
  - Under the paper's series, 69,524 of the 601,466 swaps (38,186 in October, 31,338 in November) have no valid exchange close. Under the adapter as frozen, none would have lacked one. The exception is a handful of rows in the first minutes of October, which cannot be evaluated from October–November data alone.
  - The missingness of the gap and the exchange-return states, the complete-state set and the scored set would therefore all have changed. The scored rows would have been 47,319 and 25,145 instead of 35,026 and 18,926; these are row counts, not results.
  - In class C, the two-second age rule would never have bound, and stale closes would have entered the gaps.
- **Correction.** When the adapter reduces the Binance one-second files, it now keeps only seconds with at least one trade (kline column 8 > 0), as the paper's reducer does. Nothing else in the file changed. The collector (`c76e9d6a…`) and every other hash in the list are unchanged. The rule follows from the plan and the paper's code; it was not chosen by looking at any result.
- **New SHA-256 of `prospective/scorer/adapter.py`:** `38d3ac96fd7004b4f388e588a3daa6fa68eb0f2439815d1a05aa207d3488cd51` (research pull request #76, first at commit `364528e9e392b75a531f7efbd2cff9f5e83da191`).
- **Evidence.** This uses October–November 2026 data that already existed; no new data were downloaded.
  - The Binance daily files match their published checksums.
  - The corrected adapter reproduces the four reference files used for the recorded October–November frame. The arrays are identical, and the files are byte-identical when written in the same compressed format.
  - On the recorded frame, the swaps without a valid exchange close are the same 69,524, row by row, and the scored rows stay 35,026 (October) and 18,926 (November), as recorded.
  - On a replay of the frozen collector for October–November 2026, the corrected adapter reproduces the recorded frame inputs. The only exception is a last-digit floating-point difference in one column that the frame does not use.
  - The shuffled-direction run of Section 3, repeated with class C on these inputs, passes its non-numerical checks. Its outputs are sealed and were not opened.
  - A full rebuild of the frame from the adapter's output has not been done.
- **No window data had been collected** when the change was made. The collection timer was not running, and the collection ledger has no 2027 date.

```
c76e9d6a6fcd68585dd3394001c81a1713d10889bc8d8478b32e6cbde61f5f96  prospective/collector/collect.py
c323d43fc081a26d6060cc640c45481c690e21b96cbebf234d490c93a4ead0bb  prospective/ops/gate.py
6183baf04842dc8ad0650f40aea4720f270f3177974cf3960a6b404bca3a04a7  prospective/scorer/__init__.py
dec0405e7e9cd6f7a1a1e5ffbed991d2fb687cbdb4783addc77ae3a7411dc5bc  prospective/scorer/adapter.py
fcd1beb7b21149f2e1b7f416e9f4cc29d3dc97035275a5652656060fbd44f8fd  prospective/scorer/artifacts.py
6d6990d3107880722168424694c1fc406afc68f4400a6c433733e897e8372fcf  prospective/scorer/classc.py
eb3ce55b74e4941e5159e57021df2b9c3a3bdf7f9022235cca08b21aaa64cac5  prospective/scorer/design.py
bbda02b658d2e7f0a0583a917a4d5507630074e0b64b2dd3108dcbfd58ea4c2d  prospective/scorer/largest_operator.py
7d79b3bebc2d3fdb70bb2eb199043bcf84e3a4778a2cab1dd9a37f1d4df958ac  prospective/scorer/operators.py
0b2b24479cce84ce1a9cd2f2333f8018f7b4abecb166ed9de5506d6a6f945fc3  prospective/scorer/pipeline.py
dbfca285368f388da200159c5d18bc67f2e47f9835e82d43633c55522a8cfb9e  prospective/scorer/score.py
621b63411d787284f8a78e63b4f043018efde0bae0c033de5e22d63391d050c8  prospective/scorer/support.py
99243100a21d5abf872b301a43cf11271f9430ea99d6cd383982617d3dd32ed1  prospective/shuffled_direction/__init__.py
1f65db3f5362759b684a72f08280a9f682c20a9810bdc1fa908b686d15a448ae  prospective/shuffled_direction/config/oct_nov_2026.json
ee215fd527aa10b3a1eb7c14baf14922fd9f5668fdb11b2db0972be047fc8467  prospective/shuffled_direction/harness.py
56c93d4ddd95b0fbfa9e9499574060ee44a5c09a63bff0eefa1698fb0d853f19  prospective/shuffled_direction/schemes.py
5490b7e2175878696dfb8a48fac669f15a0a0497f0b7f7c4e776fe5d31b3324c  prospective/shuffled_direction/spec.py
c52493fd991680958e6a17ab9f8c70bce13f5f83518d2e5f2508f88bb96f7d30  realdata/__init__.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  realdata/atlas/__init__.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  realdata/atlas/a1/__init__.py
477f24b2c57dc1dfb3898e2d5e00069da0e70144e3094a18fc879407b48f1829  realdata/atlas/a1/build_a1_panel.py
f8e2574682c8634fec9b786031490651743583c3c102e700f0ab173dc43fb81e  realdata/atlas/a1/config.py
84e8ca6b446a7318c9e90d5e874300f493acf46d501a9900f77624e648cec0f6  realdata/atlas/reference.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  realdata/conditional_policy/__init__.py
6c87abc7041483984e4fd6bc03d8cc7596f0a941febf6bf8cf5e7277fec74a5f  realdata/conditional_policy/freeze/common.py
ed7b6efc96c69e302880730558f5edb67fb1160579ab4ef8b94a028f533b2291  realdata/conditional_policy/freeze/refit_rule.py
c7f982180377d41004c102827b955be193eaf0a69e013355da01272b06f20948  realdata/conditional_policy/freeze/refit_smooth.py
beaa9052c52f0840e58be245a886ff033ee36a512dc4076b13f83d448a190642  realdata/conditional_policy/freeze/vendor/baselines_pub_f14121a.py
f58a2b106f78c5a07cb50871f999250f42a53970c8593bdc681e7a78318e645a  realdata/conditional_policy/freeze/vendor/test_a_dev.py
4929f91edcc40f02a8e1181300a3bd018b648f33af59149e7e16651ead35edb5  realdata/conditional_policy/preflight.py
ca03f97c93a2a37bd4790888af5c14a128a57363eaf1c3d0fdcb3bcf2d68326d  realdata/conditional_policy/stage1_rules.py
9c3618ee828ac77229c34addaf0f3e769d223bf1d2e4cffe4c412cb81fb6c6fe  realdata/conditional_policy/stage1a/frame.py
446dfe975008711fc87517ecc6f39a6d1b2745e6bffeced2dcd27100efd5279c  realdata/conditional_policy/stage1a/model.py
62e38ddc67b602da74a564b5d8b6a8e37f6421e965fc939b3f53795cbae56e22  realdata/conditional_policy/stage1a/replay.py
106ac3ced3ac8b28f27ff4bc784cc7b3687bd927f53241444d864e470f6fdd14  realdata/conditional_policy/stage1a/rules.py
8294fdb58b5836d81f2e4c0f524ce36d9ba269bd0aad8feae12a4a77e595d652  realdata/conditional_policy/stage1a/run.py
b16f270b4b97ae77c0637532caa7eacf93e620e790dcc3de84d9d66a38c31e27  realdata/conditional_policy/stage1a/typology.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  realdata/conditional_policy/stage1b/__init__.py
0946c30a50c058046ff1f51091ef8d706e923dbd01abee39c996b97b757f4c8a  realdata/conditional_policy/stage1b/derive_wsl.py
2830426142a17403cddcad6adc8f15832dff2cef3c3e64806fe87f17abcb0f08  realdata/conditional_policy/stage1b/frame_pool.py
088ee45541cc456659dc439695d3bfb74e830a520fee21036dd3303a19027ec4  realdata/conditional_policy/stage1b/window_bounds.py
d998c9fb7a6dce92d00e509fa2dff0794ade2ef480758d938ce136126edfb6f1  realdata/conditional_policy/t0/__init__.py
1e563afd018077b284f1d0775c7c66df07bce7f7c6ce05c056aca922b679c4ff  realdata/conditional_policy/t0/bootstrap.py
678e482b7459eb180b43b01c3742c6d3c687bcc095c1389d0484f4d41624da3e  realdata/conditional_policy/t0/spec.py
63a84e84efc111bf39d6b37997dae04f228bfe512ec0a41ad6774eed1fa9c157  realdata/conditional_policy/t0/timing.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  realdata/m_world/__init__.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  realdata/m_world/phase0/__init__.py
4a329dbdb4b7251184ba63662f212e30de1b1d4e4ddb92b9ab28ef24a2fcda8b  realdata/m_world/phase0/routing.py
e69c22653f0ad5f9b7aea285ea3e55495b0e8fe310206a074c5d14466bb7251f  realdata/m_world/phase0/schema.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  realdata/n0/__init__.py
acc03f49c62d63b2413712e9b70fe457182774a191ff3e5dbd5cb122bde107f5  realdata/n0/config.py
99da4ed0ee7f285cebf0f710cf8db0fcb0ea08c8929c5b7986c03b5aa5f8786e  realdata/n0/construct_opportunities.py
8c8f5e6faceb1a8ec6da70d64a2cb5715e5e9a35e0a678261fc485a367973c1e  reproduction/safe_pickle.py
f5f065c65e04fd8f4ba89772a8f93c67eea45e3f4822aa069d146338fe723372  requirements/analysis.lock.txt
```
