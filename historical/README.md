# Historical scripts (reference copies)

These are the scripts that built the original analysis frames (not distributed) and computed the released results, copied from the authors' private development repository. They are here so that the construction can be read and checked. **They are reference copies, not a maintained pipeline:**

- They import each other under their original package paths (`realdata.…`), which are not installed by this repository, and they read inputs from the authors' storage layout. They do not run from this repository as they stand.
- The frozen estimation engine they call is `src/latent_response_logit/engine.py` (byte-identical, checked by `tests/test_engine_frozen.py`); the state definitions are ported in `src/latent_response_logit/states.py` (checked against these functions, `docs/STATE_CELLS.md`).
- Nothing in them was changed except what is listed under *Changes for publication*. The originals are kept unchanged in the authors' archive.

## Changes for publication

Only comments, docstrings and file-path strings were changed; no expression that computes a value was changed.

1. Private storage paths and host names were replaced with placeholders: home-directory paths became `inputs/…`, `outputs/…` or `runs/…`; data-store paths became `lake/…`; host names became "compute host" or "data host"; script names carrying a host-name prefix had the prefix dropped (e.g. `…_baselines.py` → `baselines.py`), and a directory name inside path strings was shortened (`review_tung_2026-11/` → `review_2026-11/`); one internal tracker reference in a docstring was removed.
2. `frames/routing.py`: an internal repository path in the module docstring was removed. The identity map itself, including every contract address, is unchanged.
3. File names were shortened (`stage1a/frame.py` → `frames/frame_p0.py`, `stage1b/derive_wsl.py` → `frames/derive_inputs.py`, `test_a_dev.py` → `outputs/smooth_benchmark.py`).

The run-time hashes recorded in the released results (`code_sha256` in each `wres_results.json`) are those of the **originals**, listed below; the public copies have their own hashes because of the changes above.

## Files

| Public copy | Role | Original | SHA-256 of original (first 16) | SHA-256 of public copy |
|---|---|---|---|---|
| `frames/construct_opportunities.py` | `asof_age` lookup used by the builders | `realdata/n0/construct_opportunities.py` | `99da4ed0ee7f285c` | `32a5d1c6844d806a` |
| `frames/derive_inputs.py` | P1–P4 input tables: headers, events, parent transactions (DuckDB) | `realdata/conditional_policy/stage1b/derive_wsl.py` | `0946c30a50c05804` | `87ddb6db40764487` |
| `frames/frame_p0.py` | P0 frame builder | `realdata/conditional_policy/stage1a/frame.py` | `9c3618ee828ac772` | `3aca4c473181774d` |
| `frames/frame_pool.py` | P1–P4 frame builder (calls the P0 state functions unchanged) | `realdata/conditional_policy/stage1b/frame_pool.py` | `2830426142a17403` | `c2c33bd1ee95ea9d` |
| `frames/preflight.py` | V1 cell configuration (2026-10-28): coarse gap / momentum / volatility levels, identity classes | `realdata/conditional_policy/preflight.py` | `4929f91edcc40f02` | `329cca375b8207cb` |
| `frames/reference.py` | Binance 1 s kline reduction | `realdata/atlas/reference.py` | `84e8ca6b446a7318` | `6fa6e74181d6cd35` |
| `frames/replay.py` | Uniswap v3 tick replay (pool price, depth, impact at a block) | `realdata/conditional_policy/stage1a/replay.py` | `62e38ddc67b602da` | identical |
| `frames/routing.py` | execution-identity map of `tx.to` | `realdata/m_world/phase0/routing.py` | `4a329dbdb4b72511` | `c86edfecf0d85275` |
| `outputs/counts_combine.py` | Tables 8 and 9, combined | `manuscript/…/p2_evidence/counts_combine.py` | `25a5e27f8bf71ab1` | identical |
| `outputs/counts_pool.py` | Tables 8 and 9 counts, per pool | `manuscript/…/p2_evidence/counts_pool.py` | `3fd2e026d0895b84` | `af5e7d1583a3b7b8` |
| `outputs/eda_motivation.py` | Figure 1 inputs | `manuscript/…/derived/eda_motivation.py` | `4de69854ddf84bbc` | `893f8d109cf60f8f` |
| `outputs/fig_eda.py` | Figure 1 plot | `manuscript/…/concise/fig_eda.py` | `3f506ba3470d2ece` | identical |
| `outputs/fig_gap.py` | Figure 3 plot (redrawn from a stored curve) | `manuscript/…/concise/fig_gap.py` | `86abfb90893bd684` | `ac3e1dd6b8358d71` |
| `outputs/gap_response_pools.py` | Figure 3 and Table 4 inputs | `manuscript/…/derived/gap_response_pools.py` | `d260d857b9fa9dd2` | `4c16d03dcbeebcd8` |
| `outputs/p2_economics.py` | Table 6 | `manuscript/…/p2_economics/p2_economics.py` | `12a33afa6ec7ab01` | `3f30c0fdb659ad7a` |
| `outputs/p2_evidence.py` | Tables 5 and 12 (WETH/USDT 0.01% contrasts) | `manuscript/…/p2_evidence/p2_evidence.py` | `5edfda17ed92009f` | `97edf7ebe093d6f8` |
| `outputs/smooth_benchmark.py` | Table 11 (smooth benchmark) | `analysis/test_a_dev/test_a_dev.py` | `f58a2b106f78c5a0` | `2bc2ca182b9d3054` |
| `scoring/baselines.py` | gap-closing rule comparison (Table 2 rule share, Table 8, Table 12) | `stage1a/review_…/<host>_baselines.py` | `215de0fea1176539` | `beaa9052c52f0840` |
| `scoring/model.py` | class model as called by run.py | `realdata/conditional_policy/stage1a/model.py` | `446dfe975008711f` | identical |
| `scoring/rules.py` | selection and support rules | `realdata/conditional_policy/stage1a/rules.py` | `106ac3ced3ac8b28` | identical |
| `scoring/run.py` | V1 evaluation run: selection, scoring, C2/C3, secondaries | `realdata/conditional_policy/stage1a/run.py` | `8294fdb58b5836d8` | `645f337b5323684f` |

The original SHA-256 values of `preflight.py`, `frame.py` and `run.py` match the run-time hashes recorded by all five evaluation runs (see `docs/STATE_CELLS.md`, *Provenance*). `frame_pool.py`'s hash was not recorded by the runs; a later rebuild of the P1–P4 frames with it reproduced all four frames byte for byte.

## Not available

The scripts that produced the following released outputs were not preserved; only their outputs and a hash of the script recorded inside each output survive:

- the monthly decomposition and operator-clustered intervals (`results/scores/monthly/test_period_by_month/`; Table 3, Figure 5);
- the October–November 2026 extension (`results/scores/monthly/oct_nov_extension/`; Section 3.5, Figure 5);
- the plotting code of Figures 4 and 5.

The class C analyses (`results/scores/class_c/`; Table 13 and the timing diagnostics) are a separate case. Their scripts were later located in the authors' archive, stored with outputs that are byte-identical to the released `step3c_results.json`, `step3d_results.json` and `step6_results.json`, and last modified shortly before those outputs were written. These outputs do not record a script hash, so the link rests on that match. The scripts are not part of this release and have not been re-run.

Figure 2 is a diagram and Table 1 is text; neither has a data input.
