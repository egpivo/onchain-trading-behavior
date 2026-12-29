# Reproducing the results

There are two paths. **Path A** starts from the released fitted models and stored analysis outputs and
checks the manuscript's tables and figures against them. **Path B** starts from the original data
providers and leads towards the analysis frames. Nothing on either path was rerun at full scale for this
release.

The data release is deliberately narrow. It contains fitted models, stored analysis outputs, frame build
logs, checksums and documentation. It does not contain raw Ethereum or Binance data or the transaction-level
analysis frames. This release therefore does not allow full independent reproduction from public artifacts
alone. Four levels are distinguished below:

- **Verification of stored results**: the value printed in the manuscript is read from a released result file. This shows that the paper reports the stored results; it does not recompute them.
- **Use of released models and aggregate outputs**: inspecting the fitted models (coefficients, transforms, per-address summaries) and the stored aggregates. Predictions and gains cannot be recomputed from these alone, because they need the frames.
- **Analyses requiring independently retrieved data**: anything computed from frames, which you must build yourself from raw data retrieved under the providers' terms (Path B).
- **Known limits of historical frame construction**: steps from raw data to the original frames that cannot currently be reproduced end to end (*Path B gaps*). Separately, for some stored outputs the generating script was not preserved (*generator unavailable*).

What the release contains:

| Kind | Where | Runs as provided? |
|---|---|---|
| Executable public scripts | `src/latent_response_logit/` (frozen engine, selection, rules, scoring, states), `retrieval/`, `scripts/` | Yes; tested |
| Recovered historical scripts, for reference | `historical/` (frame builders, evaluation run, table and figure inputs) | No: they read the authors' storage layout |
| Missing historical scripts | Generators of Table 3, Figures 4–5 and the October–November extension; Table 13 scripts located but not released (`historical/README.md`) | Not available |
| Released numerical outputs | Hugging Face dataset: fitted models, stored result files, frame build logs (no frames) | n/a |
| Steps not reproducible end to end | Raw data → frames (*Path B gaps*) | No |

| What | Status |
|---|---|
| Tables 2–14 and Figures 1, 3, 4, 5 | The release includes a verification script that checks 38 manuscript numerical anchors against the stored analysis outputs (`scripts/manuscript_values.py`). Other cells were not checked by script; the map below names the released file for each item |
| State labels of the analysis frames | Checked by the authors on the original frames (`scripts/check_frame_labels.py`; results in `docs/STATE_CELLS.md`). The frames are not distributed; the script runs on frames you build yourself |
| Predictions and gains | Need the frames, which are not distributed. With frames you build yourself and the released fitted models, recomputable in principle with the frozen engine; no driver script is provided and this was not rerun |
| Raw Binance klines | Retrievable from the provider (`retrieval/binance_klines.py`, no credentials) |
| Raw Ethereum events, headers and swap transactions | Retrievable with your own JSON-RPC endpoint (`retrieval/ethereum_rpc.py`); new code, tested on synthetic responses only |
| Analysis frames from raw data | Not independently reproducible end to end at present (*Path B gaps*) |
| Table 3, Figures 4–5 and the October–November extension | Generator unavailable; outputs released (`historical/README.md`) |
| Table 13 | Generator located in the authors' archive, not released or re-run; outputs released (`historical/README.md`) |

## Environment

```bash
uv sync                                   # Python 3.12, NumPy, SciPy; pytest in the dev group
uv sync --group data                      # adds pandas and pyarrow for the data scripts
uv run pytest
```

Recorded run times of the original evaluation runs, per pool, on a 20-core machine: P0 13 min, P1 37 min,
P2 86 min, P3 under 1 min, P4 3 min; each frame build took 1–3 minutes after its inputs were assembled.
The original frames were 0.1–2.0 GB each (about 4.5 GB in total); they are not distributed.

## Path A — from the released artifacts

All commands run from the root of this repository; `HF_DIR` is any directory outside it.

1. Download the dataset (CC BY-NC-SA 4.0, about 40 MB) and verify it:

   ```bash
   uv run --with huggingface_hub hf download onchain-trading-research/onchain-trading-behavior-data \
       --repo-type dataset --local-dir HF_DIR
   (cd HF_DIR && shasum -a 256 -c manifest/SHA256SUMS)          # or sha256sum -c on Linux
   ```

2. Stored-value verification of the manuscript:

   ```bash
   uv run python scripts/manuscript_values.py HF_DIR
   ```

   It checks 38 manuscript numerical anchors, drawn from every table and figure with data, against the stored analysis outputs at the printed precision. It does not check every cell and recomputes nothing.

3. State labels: `scripts/check_frame_labels.py FRAME.parquet` recomputes them from a frame's own columns. The frames are not distributed, so this applies to frames you build yourself (Path B); the authors' results on the original frames are in `docs/STATE_CELLS.md`.

4. Recomputation of predictions or gains needs a frame (not distributed) and its fitted model, and uses `src/latent_response_logit` (the frozen V1 engine). No driver script is provided; the evaluation protocol that the original runs followed is `historical/scoring/run.py`.

### Table and figure map

Paths are relative to `HF_DIR/results/scores/`; scripts are in `historical/`.

| Item | Released file (key) | Original generator | Values in released files |
|---|---|---|---|
| Table 1 | — (definitions) | — | n/a |
| Figure 1 | `descriptive/eda_motivation.json` | `outputs/eda_motivation.py`, `outputs/fig_eda.py` | Yes |
| Figure 2 | — (diagram) | — | n/a |
| Figure 3, Table 4 | `descriptive/gap_response_pools.json` | `outputs/gap_response_pools.py`, `outputs/fig_gap.py` | Yes |
| Table 2 | `test_period/results/P?/wres_results.json` (`DIR`); `test_period/baselines/baselines_P?.json` | `scoring/run.py`; `scoring/baselines.py` | Yes |
| Table 3, Figure 4 | `monthly/test_period_by_month/P?.json` (`full.class_minus_shared`, `full.class_minus_richer`); WETH/USDT 0.01% interval against the shared-response model: `weth_usdt_001_followups/p2/run1/p2_evidence.json` (`contrasts.k3_minus_shared`) | generator unavailable (`outputs/p2_evidence.py` for that one interval) | Yes |
| Table 5 | `weth_usdt_001_followups/p2/run1/p2_evidence.json` (`contrasts`); accuracies in `baselines_P2.json`, `test_period/preserved/accuracy_P2.json` | `outputs/p2_evidence.py` | Yes |
| Table 6 | `weth_usdt_001_followups/p2/econ1/p2_economics.json` (`B_signed`) | `outputs/p2_economics.py` | Yes |
| Figure 5, Section 3.5 | `monthly/test_period_by_month/P?.json` (`months`); `monthly/oct_nov_extension/P?_*.json` | generator unavailable | Yes |
| Table 7 | `wres_results.json` (`DIR.attrition_wres.totals`); development pool: `test_period/preserved/development_pool/run/prelock_DIR.json` (`attrition`) | `scoring/run.py`, `frames/frame_pool.py` | Yes |
| Table 8 | `weth_usdt_001_followups/p2/counts/counts_P?.json`; `test_period/preserved/cross_pool.json` (`n_fitted`) | `outputs/counts_pool.py`, `outputs/counts_combine.py`, `scoring/baselines.py` | Yes |
| Table 9 | `counts_P?.json` (`multi_swap`) | `outputs/counts_pool.py` | Yes |
| Table 10 | `test_period/preserved/P?/prelock_DIR.json` (`V2.candidates`, λ∆ = 3) | `scoring/run.py` | Yes |
| Table 11 | `smooth_benchmark/test_a_dev_P2.json` (`contrasts`) | `outputs/smooth_benchmark.py` | Yes |
| Table 12 | `baselines_P2.json` (`baselines.B2_arb.crosstab_class_by_group`); `p2_evidence.json` | `scoring/baselines.py`, `outputs/p2_evidence.py` | Yes |
| Table 13 | `class_c/step3c_results.json` (`overall`, `strata`) | generator located, not released | Yes |
| Table 14 | `wres_results.json` (`DIR.secondaries`); `prelock_secondaries.json` | `scoring/run.py` | Yes |

"Yes" means the file named holds that item's stored outputs. Only the 38 anchors of `scripts/manuscript_values.py` are checked by script.

## Path B — from the original providers

Raw third-party data are not redistributed. Retrieve them yourself; their terms apply to you.

1. **Binance spot 1 s klines** (ETHUSDT, USDCUSDT), public, no credentials:

   ```bash
   uv run --group data python retrieval/binance_klines.py RAW/binance              # 2023-12 to 2026-11
   ```

   Downloads are checked against Binance's published SHA-256 checksums. The Binance Vision Dataset Terms
   (CC BY-NC-SA 4.0 with further restrictions) forbid re-hosting the data; derived data that you share must
   carry attribution to Binance Vision and the same licence. Read the terms at
   https://github.com/binance/binance-public-data. The NPZ files (`sec`, `close`) have the layout the historical
   builders read: `historical/frames/preflight.py` `ref_series` loads `<inputs>/atlas/binance/{SYMBOL}_*.npz`.

2. **Ethereum** pool events, block headers and swap transactions, through your own archive-capable mainnet
   JSON-RPC endpoint (set `ETH_RPC_URL`; never commit it):

   ```bash
   for p in P0 P1 P2 P3 P4; do uv run --group data python retrieval/ethereum_rpc.py events RAW/eth --pool $p; done
   uv run --group data python retrieval/ethereum_rpc.py headers RAW/eth
   for p in P0 P1 P2 P3 P4; do uv run --group data python retrieval/ethereum_rpc.py txs RAW/eth --pool $p; done
   ```

   The window has 7.18 million blocks; expect a long retrieval and provider rate limits. Your provider's terms apply.

3. **From retrieval output to frame inputs (conversion required).** The P1–P4 builder
   `historical/frames/frame_pool.py` reads `headers.parquet`, `<PID>/events.parquet` and `<PID>/parents.parquet`,
   which `historical/frames/derive_inputs.py` produced from the authors' data store (a different layout:
   partitioned event tables with decoded JSON, and block and transaction tables). The retrieval output relates to
   those inputs as follows; no adapter is provided:
   - `headers/*.parquet` has the columns of `headers.parquet` (`b`, `hash`, `parent`, `ts`, `base_fee`, `gas_used`, `gas_limit`, `tx_count`); concatenate the chunks in block order.
   - `<PID>/events/*.parquet` has the columns of `<PID>/events.parquet` except `src`; concatenate the chunks in (`b`, `ti`, `li`) order.
   - `<PID>/txs.parquet` is **not** `parents.parquet`. The first-swap selection, direction (`dir_buy_eth`), amounts (`stable_amt`, `eth_amt`), timestamps (`ts`), `hash_ok` and cross-pool counts (`n_swaps_pool`, `n_pools`, `other_swaps`, `pool_rank`) of `derive_inputs.py` steps 4–5 must still be applied to `txs.parquet`, the events of all five pools and the headers. Wei amounts are stored as decimal strings.

4. **Evaluation.** `historical/scoring/run.py` with the frozen engine and the frozen specification fixed on
   2026-10-29 (Appendix C of the paper).

### Path B gaps

- **Retrieval is new code.** The original frames were built from an internal data store assembled earlier
  with other tools, not with `retrieval/ethereum_rpc.py`. That script has not been run at scale and its
  output has not been compared with the original frames.
- **No adapter from retrieval output to `parents.parquet`** (step 3).
- **The historical builders do not run as they stand.** They import each other under their original
  package paths and read the authors' storage layout (`historical/README.md`).
- **P0 used inputs that cannot be retrieved publicly.** The P0 builder (`historical/frames/frame_p0.py`) read
  transaction tables assembled by earlier internal pipelines; their public fields can be retrieved from the chain,
  but the columns `public`, `bprime_seen` and `*_seen` also used private mempool first-seen observations, which are
  not public and not released. These columns are used only by the `seen` secondary check of P0
  (`historical/scoring/run.py`, `Spec(anchor="SEEN")`); none of them enters the primary state or the primary results.

### Block range

Two block numbers appear, and they measure different things. 26,093,737 is the inclusive processing limit used by the
code (`block_number <= 26093737`; the builders' comments give it as the last block before 2026-10-01 00:00 UTC).
26,093,736 is the final block represented in the frozen analysis input, as stated in the paper. The one-block
difference is intended; it is not a discrepancy or a data error.
