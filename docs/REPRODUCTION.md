# Reproducing the results

There are two paths. **Path A** starts from the released frames, fitted models and result files and
reaches the manuscript's tables and figures. **Path B** starts from the original data providers and
reaches the analysis frames. Path A is complete for the stored results; Path B is documented but has
gaps, listed below. Nothing on either path has been rerun at full scale for this release.

| What | Status |
|---|---|
| Values in Tables 2–14 and Figures 1, 3, 4, 5 | Stored in the released result files (Path A, step 2); anchor values checked by script, the full mapping below |
| State labels of the released frames, from the frames' own columns | Reproducible from public artifacts (`scripts/check_frame_labels.py`) |
| Predictions and gains, from the released frames and fitted models | Reproducible from public artifacts with the frozen engine; not rerun for this release |
| Raw Binance klines | Retrievable from the provider (`retrieval/binance_klines.py`, no credentials) |
| Raw Ethereum events, headers and swap transactions | Retrievable with your own JSON-RPC endpoint (`retrieval/ethereum_rpc.py`); new code, tested on synthetic responses only |
| Analysis frames, from raw data | Not independently reproducible end to end at present: see *Path B gaps* |
| Generator code of Table 3, Table 13, Figures 4–5 and the October–November extension | Not available; their outputs are released (see `historical/README.md`) |

## Environment

```bash
uv sync                                   # Python 3.12, NumPy, SciPy; pytest in the dev group
uv sync --group data                      # adds pandas and pyarrow for the data scripts
uv run pytest
```

Recorded run times of the original evaluation runs, per pool, on a 20-core machine: P0 13 min, P1 37 min,
P2 86 min, P3 under 1 min, P4 3 min; each frame build took 1–3 minutes after its inputs were assembled.
The frames are 0.1–2.0 GB each (about 4.5 GB in total).

## Path A — from the released artifacts

1. Download the dataset (CC BY-NC-SA 4.0):

   ```bash
   uv run --with huggingface_hub hf download onchain-trading-research/onchain-trading-behavior-data \
       --repo-type dataset --local-dir HF_DIR                 # add --include "results/scores/*" for results only
   cd HF_DIR && sha256sum -c manifest/SHA256SUMS              # every file is listed
   ```

2. Read the manuscript values from the stored results:

   ```bash
   uv run python scripts/manuscript_values.py HF_DIR
   ```

   It compares anchor values of every data table and figure with the printed values; the full mapping is below.

3. Check the stored state labels: `uv run --group data python scripts/check_frame_labels.py HF_DIR/data/processed/P?_frame.parquet`.

4. Recompute predictions or gains from a frame and its fitted model with `src/latent_response_logit` (the
   engine is the frozen V1 engine). The evaluation protocol that the original runs followed is in
   `historical/scoring/run.py`.

### Table and figure map

Paths are relative to `HF_DIR/results/scores/`; scripts are in `historical/`.

| Item | Released input | Original generator | Regenerable from public artifacts |
|---|---|---|---|
| Table 1 | — (definitions) | — | n/a |
| Figure 1 | `descriptive/eda_motivation.json` | `outputs/eda_motivation.py`, `outputs/fig_eda.py` | Yes (plot from JSON); the inputs need the P0 frame and fit |
| Figure 2 | — (diagram) | — | n/a |
| Figure 3, Table 4 | `descriptive/gap_response_pools.json` | `outputs/gap_response_pools.py`, `outputs/fig_gap.py` | Yes |
| Table 2 | `test_period/results/P?/wres_results.json` (`DIR`); `test_period/baselines/baselines_P?.json` | `scoring/run.py`; `scoring/baselines.py` | Yes |
| Table 3, Figure 4 | `monthly/test_period_by_month/P?.json` (`full.class_minus_shared`); `wres_results.json` (`DIR.D_capped`) | not available | Yes, values; plotting code not available |
| Table 5 | `weth_usdt_001_followups/p2/run1/p2_evidence.json` (`contrasts`); accuracies in `baselines_P2.json`, `test_period/preserved/accuracy_P2.json` | `outputs/p2_evidence.py` | Yes |
| Table 6 | `weth_usdt_001_followups/p2/econ1/p2_economics.json` (`B_signed`) | `outputs/p2_economics.py` | Yes |
| Figure 5, Section 3.5 | `monthly/test_period_by_month/P?.json` (`months`); `monthly/oct_nov_extension/P?_*.json` | not available | Yes, values; plotting code not available |
| Table 7 | `wres_results.json` (`DIR.attrition_wres`); `test_period/preserved/*/prelock_DIR.json` (`attrition`) | `scoring/run.py`, `frames/frame_pool.py` | Yes |
| Table 8 | `weth_usdt_001_followups/p2/counts/counts_P?.json`; `test_period/preserved/cross_pool.json` (`n_fitted`) | `outputs/counts_pool.py`, `outputs/counts_combine.py`, `scoring/baselines.py` | Yes |
| Table 9 | `counts_P?.json` (`multi_swap`) | `outputs/counts_pool.py` | Yes |
| Table 10 | `test_period/preserved/P?/prelock_DIR.json` and `…/development_pool/run/prelock_DIR.json` (`V2.candidates`) | `scoring/run.py` | Yes |
| Table 11 | `smooth_benchmark/test_a_dev_P2.json` (`contrasts`) | `outputs/smooth_benchmark.py` | Yes |
| Table 12 | `baselines_P2.json` (`baselines.B2_arb.crosstab_class_by_group`); `p2_evidence.json` | `scoring/baselines.py`, `outputs/p2_evidence.py` | Yes |
| Table 13 | `class_c/step3c_results.json` (`overall`, `strata`) | not available | Yes, values |
| Table 14 | `wres_results.json` (`DIR.secondaries`); `prelock_secondaries.json` | `scoring/run.py` | Yes |

"Yes" means the printed values are stored in the released file. `scripts/manuscript_values.py` checks one or
more values per row, not every cell.

## Path B — from the original providers

Raw third-party data are not redistributed. Retrieve them yourself; their terms apply to you.

1. **Binance spot 1 s klines** (ETHUSDT, USDCUSDT), public, no credentials:

   ```bash
   uv run --group data python retrieval/binance_klines.py RAW/binance              # 2023-12 to 2026-11
   ```

   Downloads are checked against Binance's published SHA-256 checksums. The Binance Vision Dataset Terms
   (CC BY-NC-SA 4.0 with further restrictions) forbid re-hosting the data; derived data that you share must
   carry attribution and the same licence. Read the terms at https://github.com/binance/binance-public-data.

2. **Ethereum** pool events, block headers and swap transactions, through your own archive-capable JSON-RPC
   endpoint (set `ETH_RPC_URL`; never commit it):

   ```bash
   for p in P0 P1 P2 P3 P4; do uv run --group data python retrieval/ethereum_rpc.py events RAW/eth --pool $p; done
   uv run --group data python retrieval/ethereum_rpc.py headers RAW/eth
   for p in P0 P1 P2 P3 P4; do uv run --group data python retrieval/ethereum_rpc.py txs RAW/eth --pool $p; done
   ```

   The window has 7.18 million blocks; expect a long retrieval and provider rate limits. Your provider's terms apply.

3. **Frames.** `historical/frames/` holds the builders that produced the released frames: the P1–P4 input
   tables (`derive_inputs.py`), the frame builders (`frame_p0.py`, `frame_pool.py`) and the functions they
   use. The column layout written by `retrieval/ethereum_rpc.py` matches what `derive_inputs.py` reads.

4. **Evaluation.** `historical/scoring/run.py` with the frozen engine, and the frozen specification fixed on
   2026-10-29 (Appendix C of the paper).

### Path B gaps

- **Retrieval is new code.** The released frames were built from an internal data store assembled earlier
  with other tools, not with `retrieval/ethereum_rpc.py`. That script has not been run at scale and its
  output has not been compared with the released frames.
- **The historical builders do not run as they stand.** They import each other under their original
  package paths and read the authors' storage layout (`historical/README.md`).
- **P0 used inputs that cannot be retrieved publicly.** The P0 builder read transaction tables assembled by
  earlier internal pipelines; those can be rebuilt from public chain data, but the columns `public`,
  `bprime_seen` and `*_seen` also used private mempool first-seen observations, which are not public and are
  not in the release. These columns are used only by the `seen` secondary check of P0 (`historical/scoring/run.py`, `Spec(anchor="SEEN")`); none of them enters the primary state or the primary results.
- **Identity labels.** Five contracts in the identity map are withheld in the public copy
  (`historical/README.md`); use the stored `idc` and `i1` columns.
