# V1 market states and state cells

This document defines the state variables and the coarse state cells in the V1 frames, and the conditional-information test (C2) that uses the cells. The implementation is `src/latent_response_logit/states.py`. The frozen values are kept in one place, `states.V1`, which is read-only. The analysis frames are not distributed; the Hugging Face dataset `onchain-trading-research/onchain-trading-behavior-data` contains the fitted models and stored results computed from them, and its `manifest/data_dictionary.md` lists the frame columns.

## Pools

| Frame | Pool | Quote | Reference price for the gap |
|---|---|---|---|
| P0 (development) | USDC/WETH 0.05% | USDC | ETHUSDT / USDCUSDT |
| P1 | WETH/USDT 0.05% | USDT | ETHUSDT |
| P2 | WETH/USDT 0.01% | USDT | ETHUSDT |
| P3 | USDC/WETH 0.30% | USDC | ETHUSDT / USDCUSDT |
| P4 | WETH/USDT 0.30% | USDT | ETHUSDT |

**Windows** (column `win`, UTC):
- 0: training, before 2025-07-01
- 1: validation, 2025-07-01 to 2026-01-01
- 2: test, 2026-01-01 to 2026-10-01

## Timing

- Each swap is evaluated at an anchor τ, which is 12 s before the swap block's slot time.
- A block's end-of-block pool state counts as public 12 s after its block time.
- Binance prices are 1 s closes, always the last close **strictly before** the lookup time:
  - ETHUSDT closes must be at most 2 s old.
  - USDCUSDT closes must be at most 5 s old.
  - An older close counts as missing.

## Continuous state (model inputs)

All values are in basis points (bp) unless stated. *e(t)* is the ETHUSDT close looked up at time *t*.

| Column | Definition |
|---|---|
| `r12` (not stored) | 1e4 ln(e(τ) / e(τ−12)) |
| `rm` (not stored) | 1e4 ln(e(τ−12) / e(τ−60)) |
| `r60` (not stored) | 1e4 ln(e(τ) / e(τ−60)). Equals r12 + rm when all three closes exist |
| `rv300` | 1e4 × √(sum of squared 1 s ETHUSDT log returns ending in (τ−301, τ−1]), on a forward-filled 1 s grid. The same series for every pool |
| `s12` (not stored) | max(rv300 × √(12/300), 0.5) |
| `s48` (not stored) | max(rv300 × √(48/300), 0.5) |
| `gap_bp` | 1e4 ln(pool price at the anchor block / reference price at τ) |
| `GAP` | gap_bp / s12 |
| `RS` | r12 / s12 |
| `RM` | rm / s48 |
| `VOL` | ln(max(rv300, 0.5)) |

`RS` and `RM` are not the 60 s return:
- They are its two sub-intervals, each divided by a **different** volatility scale.
- Where all three closes exist, `states.r60_from_rs_rm(RS, RM, rv300)` undoes the scaling.
- Where the τ−12 close is missing or stale, RS and RM are missing while r60, and hence the label, can still exist.

## Coarse state cells (stored labels)

The cell labels use the pool's latest public end-of-block price, compared with the reference at τ.

| Column | Input | Levels (−1 = missing) |
|---|---|---|
| `s0_gap` | gap, bp | 0: g < −20 · 1: −20 ≤ g < −5 · 2: \|g\| ≤ 5 · 3: 5 < g ≤ 20 · 4: g > 20 |
| `s0_mom` | **raw r60**, bp | 0: r60 < −5 · 1: \|r60\| ≤ 5 · 2: r60 > 5 |
| `s0_vol` | rv300, bp | 0: rv300 ≤ 9.97278912181958 · 1: ≤ 16.67886318202182 · 2: above (right-inclusive) |

- The S_c cell is gap × momentum × volatility, encoded `s0_gap*100 + s0_mom*10 + s0_vol` (`states.cell_code`).
- A row with any missing component is not in a cell.

### Where the cut-offs come from

The boundaries are of two kinds. The gap and momentum boundaries are fixed numbers. The volatility edges are quantiles computed from data. A fixed number is not evidence that its choice was independent of earlier work with the data, and the records below are what survives of that history (Appendix C of the paper, *State-cell boundaries*).

| Boundaries | Kind | Recorded history |
|---|---|---|
| Gap ±5, ±20 bp | Fixed values | The 5 bp gap threshold was set on 2026-10-20 in earlier exploratory analyses of the development pool (P0) and matches that pool's fee. The configuration of a further exploratory analysis, dated 2026-10-22, recorded a gap grid of 5, 10, 20 and 40 bp. That configuration specifies data from January 2025 to March 2026 and states that their gap-closing outcomes had already been examined descriptively. The records do not show why 20 bp was chosen, or whether those results influenced the boundaries |
| Momentum ±5 bp on r60 | Fixed value | A 5 bp edge for the 60 s return is recorded in the same 2026-10-22 configuration. The records do not show why that value was chosen |
| Volatility 9.97278912181958 / 16.67886318202182 bp | Computed quantiles | 1/3 and 2/3 quantiles of rv300 over every valid block-start state of the P0 pool, January 2025 – March 2026, a period that includes the first three test months. No trade or direction variable enters. Computed once, then fixed and used unchanged for all five pools |
| Trade size and priority fee (P0 only) | Rule, applied per run | Training-window quartiles of the variable itself, on non-solver rows with a valid value: USD > 0 for size; a typed transaction with fee ≥ 0 for the priority fee (`states.train_edges`). V1 edges: 500 / 3,850 / 37,296.57 USD and 0.04559 / 0.97 / 2.19254 gwei |

The volatility edges are terciles of block-start states over that period. They are not terciles of any pool's swaps, and they are not computed per pool. They therefore need not split a given pool's swaps into equal thirds.

Timeline:
- **2026-10-20 and 2026-10-22** — exploratory analyses (not part of the V1 evaluation) set the 5 bp gap threshold and recorded the 5 / 10 / 20 / 40 bp gap grid and the 5 bp return edge. The analyses of 2026-10-17 to 21 used development-pool swaps from 2026-09-19 to 10-16 and from April–May 2026, both of which include test-period swaps (and 2026-10-01 to 16 is after the cutoff); the 2026-10-22 configuration specifies a data window that includes the first three test months.
- **2026-10-28 (12:30 UTC)** — the cell configuration of V1 fixed the gap, momentum and volatility cut-offs and the rule for the trade-size and priority-fee edges, as a coarse partition for checking support.
- **2026-10-29** — the model specification, selection rules and pre-specified test were frozen, before test-period outcomes in any pool were scored under the V1 protocol.

The trade-size and priority-fee edge values are computed by their rule within each run.

## C2: support and conditional mutual information

Implemented by `states.c2`.

**Sample:** test-window (`win == 2`), non-solver rows with a valid action and a complete S_c cell. Rows with an invalid action (size ≤ 0 or missing; priority fee missing or not a typed transaction) are removed before support is computed, so they never count toward eligibility. Every valid row has an action code ≥ 0, as in the historical runs; `states.c2` rejects input that breaks this.

The drop-top-5 sample removes the five origins with the most supported rows, then recomputes eligibility, support and estimability from scratch.

**Support:**
- An origin is eligible with ≥ 30 rows.
- An origin-cell block needs ≥ 5 rows.
- A cell is shared when ≥ 10 eligible origins have a block in it.
- A row is supported if its origin is eligible and its origin-cell block (≥ 5 rows) lies in a shared cell.
- The sample is estimable if supported rows are ≥ 50% of eligible rows **and** ≥ 50 origins have blocks in ≥ 3 shared cells.

**Statistic:**
- Plug-in I(A; O | S) in nats on supported rows, against a null that permutes origin labels within cell × UTC month.
- 199 permutations; seed `states.seed_for(action, "c2", drop)`.
- The test is run on the primary sample and again with the 5 most frequent supported origins removed.

**PASS** requires, in both samples, observed CMI above the null 99th percentile and excess / H(A|S) ≥ 0.02.

## Provenance

| What | Evidence |
|---|---|
| Hashes recorded at run time | Each pool's `results/scores/test_period/results/P?/wres_results.json`, under `code_sha256`. The record covers every file in the run folder, so `frame.py` is listed for all five pools |
| Historical source files, recovered later | `preflight.py` `4929f91edcc40f02a8e1181300a3bd018b648f33af59149e7e16651ead35edb5`; `frame.py` `9c3618ee828ac77229c34addaf0f3e769d223bf1d2e4cffe4c412cb81fb6c6fe`; `run.py` `8294fdb58b5836d81f2e4c0f524ce36d9ba269bd0aad8feae12a4a77e595d652`. Each matches the run-time hash in full |
| P1–P4 frame builder | `frame_pool.py` `2830426142a17403cddcad6adc8f15832dff2cef3c3e64806fe87f17abcb0f08`, which calls `frame.py`'s state functions. **This hash was not recorded by the original runs.** A later rebuild of the P1–P4 frames with this file reproduced all four byte for byte; each frame's SHA-256 is in its `FRAME_LOG.json` |
| This implementation (`states.py`) | A port of those functions with no change to any definition. Checked against the historical functions on synthetic inputs (61 of 61 checks bit-identical; `scripts/parity_historical.py`, which needs the historical files). `tests/fixtures/states_golden.json` holds the historical outputs (levels, returns, scaled and coarse states, support, the CMI test and a full C2 run on a small frame, and a C2 run on a boundary frame with invalid actions, origins at 29 / 30 rows, blocks of 4 / 5 rows, cells with 9 / 10 origins and a drop-top-5 sample that is not estimable), which `tests/test_states.py` requires the port to reproduce: integer labels, codes and counts exactly, floating-point values to 1e-12 relative. The parity script itself compares bit for bit on one machine; across CPUs, NumPy's vectorised `log` and `exp` can differ in the last bit |

The historical files are kept in the authors' archive and are not part of this repository.

### Reproducing the stored labels

`scripts/check_frame_labels.py` recomputes the labels from the frame's own columns. The frames are not distributed. Results on the original frames (dataset revision `5c6e9b4c`, kept in the authors' archive):

| Frame | Rows | `s0_vol` from rv300 | `s0_mom` from RS, RM, rv300 | `s0_gap` from gap_bp |
|---|---|---|---|---|
| P0 | 5,781,456 | all equal | equal on all 5,095,105 rebuildable rows | equal except 2 rows |
| P1 | 3,747,253 | all equal | equal on all 3,336,922 | all equal |
| P2 | 9,998,655 | all equal | equal on all 8,493,943 | equal except 4 rows |
| P3 | 500,273 | all equal | equal on all 452,533 | equal except 1 row |
| P4 | 876,558 | all equal | equal on all 777,263 | equal except 1 row |

The 8 `s0_gap` exceptions are the first rows of each frame, on 2024-01-01 in the first block of the data. At that point no earlier swap block is public, so the coarse label is missing (−1), while `gap_bp` uses the replayed starting pool state. All 8 are training rows and never enter C2.

`s0_mom` cannot be rebuilt from RS and RM on rows where either is missing. Most of those rows also have a missing label; for the rest, use the stored `s0_mom`.
