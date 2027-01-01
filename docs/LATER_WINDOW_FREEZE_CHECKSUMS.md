# Later window: freeze checksums

**Status: PROPOSED. Not frozen.** This file becomes the public checksum record only when both authors have approved it and it is merged. Until then, no model, code or rule listed here is frozen.

| Gate | State |
|---|---|
| Both authors approve the artifacts, code and rules below | CLOSED |
| This file merged into the public record | CLOSED |
| Collection of window data authorized | CLOSED: no data from the window have been collected |

Test plan: `docs/LATER_WINDOW_TEST_PLAN.md` version 1.0, merged in #7 (merge commit `05a04fa7c3617ada063df9e54c43e1a6729a9372`, 2026-12-31 17:00 UTC), SHA-256 `7d49f1fa2627805804e5ad70f740a5673fde2fc333fff2e7f173b8dfb70fcf64`.

Window: WETH/USDT 0.01%, 2027-01-01 00:00 UTC to 2027-03-31 23:59:59 UTC. It is extended once, to 2027-06-30, only if the support check fails (plan Section 2). No data from the window are collected before this file is in the public record.

## 1. Core models (plan Section 3)

| Model | File | SHA-256 | Status |
|---|---|---|---|
| Class model (K = 3) and shared-response model | `refit_DIR.pkl` (stored V1 fit, not refitted; public release `34e4b54a`) | `dd2a290084562a83d366d9b88a6c215645e2581d4248a0a404d7825afde43544` | proposed |
| Smooth-Gap | `smooth_gap_fit.pkl` (refitted once on 2026-12-30; 3 df, penalty 3.0) | `2828f781cf3e98f3185afd6aa70847d3b72f25378cea07f4014bbf6e71f9bd83` | proposed |
| Smooth-All | `smooth_all_fit.pkl` (refitted once on 2026-12-30; 3 df, penalty 3.0) | `8e5b2f9c4e315e91f701881c1ec5658738bf7905027bafdbe31418d0e9c26fcd` | proposed |
| Section 3 quantities, stored with the four | `section3_quantities.json` | `a0ea0926faea0207dc25274daa7d614e2faa22693b2963df77ccbda0a862805c` | proposed |

Fitting data: the V1 fitting rows (`wexp_fit`) of the V1 WETH/USDT 0.01% frame, SHA-256 `192acd659d01b886b7ac15d1b414f97c0b6b6f3c74c66c2669eb35e017f4e817`. The data run through December 2025 only.

Operator mapping (stored V1 mapping, plan Section 4): `per_origin.parquet`, SHA-256 `b8411205d9580d0dd6c1f52faeec5303ae6ecbd3723a5795d281adb206472fd0`. It has 1,677 operators, and only the columns origin and operator are used.

## 2. Secondary models (plan Section 3)

| Model | File | SHA-256 | Status |
|---|---|---|---|
| K = 2 | `k2_fit.pkl` (stored fit, not refitted; public release `34e4b54a`) | `002a36ddd2b4ae90aed4b315ee0afa9d935df0a804f00c7394f413117f3ccc9c` | fit proposed; **scoring code for the window not yet written** |
| Gap-closing rule (B2_arb) | `b2_arb_fit.pkl` (the single refit of 2026-12-30 from `historical/scoring/baselines.py` at `f14121a`; reused, not refitted again) | `1050446c37b00a529f991af7180d79633e18cdd371a4daa1cd8908b7e4ffa693` | fit proposed; **scoring code for the window not yet written** |

Gap-closing rule, reproduction check on the original V1 test swaps (698,355), run once on 2026-12-30:
- gain over the shared-response model: 0.0644457 nats per swap;
- archived value: 0.0644436851;
- difference: 0.0000020, within the tolerance of 0.0005;
- groups: 3,398 unmarked and 451 marked, as archived.

This is a check that the published code reproduces the archived result. It is not a model selection or tuning step. Validation record SHA-256: `1960182c796740d61daed8f3f7e7344dbf3790e3b786d1c6c77138d0f738ef56`.

If a secondary model's scoring code is not final before the window's data are collected, its comparison is reported as unavailable, with the reason (plan Section 3).

## 3. Open rules (pending; not part of the two main contrasts)

| Rule | Plan reference | Status | Code |
|---|---|---|---|
| Largest-operator definition, for “both contrasts without the largest operator” | Section 4 | PENDING: not yet agreed | `largest_operator_sensitivity` stops with an error until agreed |
| Shuffled-direction pipeline test | Section 7 | PENDING: method not yet agreed, run not yet authorized | `shuffled_directions` stops with an error until agreed |

When each rule is agreed, its code hash and the date are added here before any data from the window are collected.

**Class C exploratory tests (plan Section 5): scoring code not implemented, unresolved.** At research commit `a36456d`, the scoring code for the Section 5 class C tests does not exist. This covers the gap spreads and the timing and routing comparisons. Only the cell support rule (at least 1,000 weighted swaps and at least 20 operators) is implemented. This does not affect the two main contrasts of Section 4. No class C timing or routing result is claimed as frozen by this file. Before any class C result is reported, a separate implementation must be reviewed by both authors, with its own checksum record.

## 4. Pre-freeze checks (already done, no window data)

- The model files in Sections 1 and 2 were downloaded again on 2027-01-01 from the candidate store, and their SHA-256 values matched. The operator mapping is not in that store and was not downloaded again; its SHA-256 was checked when the scoring code loaded it. A load-only check with the scoring code below passed, and nothing was scored.
- October–November 2026 (already scored): the design used for the later window gives the same scored rows, in the same order, with bitwise-identical state matrices, missingness and operator mapping as the path that produced the recorded October–November scores.

## 5. Code

Research code repository `egpivo/onchain-trading-behavior-research` (to be released after scoring, plan Section 7), commit `a36456db782b98ac62db0c59267934ff2d755f00`. Python 3.13; numpy 2.5.4, scipy 1.18.1, pandas 3.0.6, pyarrow 26.0.0 (`requirements/analysis.lock.txt`).

`prospective/scorer/adapter.py` turns the collector's files into frame inputs. It is listed for completeness, but it has been tested only on synthetic data so far. A test on real historical data is pending and will be recorded here before the freeze.

```
c76e9d6a6fcd68585dd3394001c81a1713d10889bc8d8478b32e6cbde61f5f96  prospective/collector/collect.py
c323d43fc081a26d6060cc640c45481c690e21b96cbebf234d490c93a4ead0bb  prospective/ops/gate.py
6183baf04842dc8ad0650f40aea4720f270f3177974cf3960a6b404bca3a04a7  prospective/scorer/__init__.py
dec0405e7e9cd6f7a1a1e5ffbed991d2fb687cbdb4783addc77ae3a7411dc5bc  prospective/scorer/adapter.py
fcd1beb7b21149f2e1b7f416e9f4cc29d3dc97035275a5652656060fbd44f8fd  prospective/scorer/artifacts.py
eb3ce55b74e4941e5159e57021df2b9c3a3bdf7f9022235cca08b21aaa64cac5  prospective/scorer/design.py
0d2fa3d955e7eb433e2bbac12c61d9712fe4baa48b2b345856de2d5d2f90d8c0  prospective/scorer/operators.py
cdf0bd53e99cbab364f9aaa79e6b69da01c3d9907ed78397e5cecfc6a2702852  prospective/scorer/pipeline.py
4d1cf1ecce177ad0af300e7f06e99e7e1bcead5b90e8feb45a705e3ce52b7034  prospective/scorer/score.py
621b63411d787284f8a78e63b4f043018efde0bae0c033de5e22d63391d050c8  prospective/scorer/support.py
c52493fd991680958e6a17ab9f8c70bce13f5f83518d2e5f2508f88bb96f7d30  realdata/__init__.py
477f24b2c57dc1dfb3898e2d5e00069da0e70144e3094a18fc879407b48f1829  realdata/atlas/a1/build_a1_panel.py
f8e2574682c8634fec9b786031490651743583c3c102e700f0ab173dc43fb81e  realdata/atlas/a1/config.py
84e8ca6b446a7318c9e90d5e874300f493acf46d501a9900f77624e648cec0f6  realdata/atlas/reference.py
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
0946c30a50c058046ff1f51091ef8d706e923dbd01abee39c996b97b757f4c8a  realdata/conditional_policy/stage1b/derive_wsl.py
2830426142a17403cddcad6adc8f15832dff2cef3c3e64806fe87f17abcb0f08  realdata/conditional_policy/stage1b/frame_pool.py
088ee45541cc456659dc439695d3bfb74e830a520fee21036dd3303a19027ec4  realdata/conditional_policy/stage1b/window_bounds.py
d998c9fb7a6dce92d00e509fa2dff0794ade2ef480758d938ce136126edfb6f1  realdata/conditional_policy/t0/__init__.py
1e563afd018077b284f1d0775c7c66df07bce7f7c6ce05c056aca922b679c4ff  realdata/conditional_policy/t0/bootstrap.py
678e482b7459eb180b43b01c3742c6d3c687bcc095c1389d0484f4d41624da3e  realdata/conditional_policy/t0/spec.py
4a329dbdb4b7251184ba63662f212e30de1b1d4e4ddb92b9ab28ef24a2fcda8b  realdata/m_world/phase0/routing.py
e69c22653f0ad5f9b7aea285ea3e55495b0e8fe310206a074c5d14466bb7251f  realdata/m_world/phase0/schema.py
acc03f49c62d63b2413712e9b70fe457182774a191ff3e5dbd5cb122bde107f5  realdata/n0/config.py
99da4ed0ee7f285cebf0f710cf8db0fcb0ea08c8929c5b7986c03b5aa5f8786e  realdata/n0/construct_opportunities.py
8c8f5e6faceb1a8ec6da70d64a2cb5715e5e9a35e0a678261fc485a367973c1e  reproduction/safe_pickle.py
f5f065c65e04fd8f4ba89772a8f93c67eea45e3f4822aa069d146338fe723372  requirements/analysis.lock.txt
```
