# State-Conditional Trading Behavior Across Onchain Execution Identities

[![tests](https://github.com/egpivo/onchain-trading-behavior/actions/workflows/ci.yml/badge.svg)](https://github.com/egpivo/onchain-trading-behavior/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2612.41768-b31b1b.svg)](https://arxiv.org/abs/2612.41768)

Code for the paper [*State-Conditional Trading Behavior Across Onchain Execution Identities*](https://arxiv.org/abs/2612.41768) (Wang and Tung, 2026): a latent-class logit model for address-level heterogeneity in how onchain traders' buying probability responds to observed market states.

**Main result.** On Uniswap v3 swaps, letting the state response vary by latent class improves the held-out log score by 0.108 nats per swap over a shared-response baseline in the development pool, and passes a pre-specified test in three of four overlapping pools. An exploratory rule based on past trading recovers most of the gain in three pools.

The model separates each address's baseline buying propensity from its state-dependent response, using exact latent-class marginalization and penalized marginal maximum likelihood estimation.

## Model

Let $`o`$ index signing addresses and $`t`$ index their swaps. Let $`A_{ot}\in\{0,1\}`$ denote swap direction and $`s_{ot}`$ the observed market state.

**1. Shared-response baseline**

Each address has its own intercept, while all addresses share a flexible response to the state:

```math
\eta^{(0)}_{ot}
=
\gamma+\alpha_o+b(s_{ot}),
\qquad
b(s)=B(s)^\top\beta.
```

Here, $`B(s)`$ is an additive natural cubic spline basis. The address-specific intercept $`\alpha_o`$ captures baseline buying propensity.

**2. Latent-class response model**

Each address draws one latent class:

```math
z_o\sim\mathrm{Categorical}(\pi),
```

and its response to the state becomes:

```math
\eta^{(1)}_{ot}(k)
=
\eta^{(0)}_{ot}
+
\tilde g_k^\top(x_{ot}-\bar x_o).
```

The state $`x_{ot}`$ is standardized using training data, and $`\bar x_o`$ is the address's fitting-period mean state.

The outcome follows:

```math
A_{ot}\mid z_o=k
\sim
\mathrm{Bernoulli}
\left(\sigma(\eta^{(1)}_{ot}(k))\right),
\qquad
\sigma(u)=\frac{1}{1+e^{-u}}.
```

Because the class-specific response acts on within-address centered states and has no intercept, classes represent different response profiles rather than different baseline buying propensities.

## Bayesian interpretation and estimation

The model has a Bayesian interpretation through independent Gaussian priors on the address intercepts, spline coefficients, and raw class slopes:

```math
\begin{aligned}
\alpha_o &\sim \mathcal N(0,\lambda_\alpha^{-1}),\\
\beta_j &\sim \mathcal N(0,\lambda_b^{-1}),\\
\tilde g_{kj} &\sim \mathcal N(0,\lambda_\Delta^{-1}).
\end{aligned}
```

The class probabilities are parameterized by unpenalized class logits:

```math
\pi_k=
\frac{\exp(\rho_k)}
{\sum_{\ell=1}^{K}\exp(\rho_\ell)}.
```

The intercept $`\gamma`$ and class logits $`\rho`$ are also unpenalized.

Integrating out each address's latent class gives the marginal likelihood. The estimation objective is:

```math
\begin{aligned}
\mathcal L(\theta)
={}&
\sum_o
\log\left[
\sum_{k=1}^{K}
\pi_k
\prod_{t\in\mathcal T_o}
P(A_{ot}\mid s_{ot},o,z_o=k;\theta)
\right]\\
&-\frac{\lambda_\alpha}{2}\|\alpha\|^2
-\frac{\lambda_b}{2}\|\beta\|^2
-\frac{\lambda_\Delta}{2}\|\tilde g\|^2.
\end{aligned}
```

The Gaussian log-prior terms induce the quadratic penalties. Latent classes are marginalized **exactly**, and the objective is optimized using L-BFGS-B with an analytic gradient.

The resulting estimator is a **penalized marginal maximum likelihood estimate**, not full Bayesian posterior inference. The objective is not a normalizable log posterior. Predictions use plug-in parameter estimates and average over latent classes, but do not integrate over parameter uncertainty.

## Class membership and prediction

Given the fitted parameters, address-level class responsibilities are calculated using fitting-period observations only:

```math
r_{ok}
=
\frac{
\hat\pi_k
\prod_{t\in\mathcal T_o}
P(A_{ot}\mid s_{ot},o,z_o=k;\hat\theta)
}{
\sum_{\ell=1}^{K}
\hat\pi_\ell
\prod_{t\in\mathcal T_o}
P(A_{ot}\mid s_{ot},o,z_o=\ell;\hat\theta)
}.
```

Predictions for subsequent swaps average over the latent classes:

```math
\widehat P(A_{ot}=a\mid s_{ot},o)
=
\sum_{k=1}^{K}
r_{ok}
P(A_{ot}=a\mid s_{ot},o,z_o=k;\hat\theta).
```

This is a plug-in predictive distribution, not a posterior predictive distribution.

## Layout

| Module | Contents |
|---|---|
| `engine` | Frozen estimation engine; byte-identical to the version used in the paper, checked by a test |
| `selection` | Admissibility and K-selection rules |
| `rules` | Gap-closing observable grouping baseline |
| `scoring` | Paired log-score gain, swap-weighted and equal-operator |
| `validation` | Input validation for `Transform` and `Design`; invalid inputs raise `ValueError`, with no imputation |
| `states` | Frozen V1 market states, state cells and the C2 support / CMI test; see [docs/STATE_CELLS.md](docs/STATE_CELLS.md) |

Outside the package:

| Path | Contents |
|---|---|
| `retrieval/` | Scripts that download the raw inputs from their providers: Binance 1 s klines, and Ethereum pool events, headers and swap transactions over your own JSON-RPC endpoint |
| `historical/` | Reference copies of the scripts that built the original frames and the released results, with their lineage ([historical/README.md](historical/README.md)) |
| `scripts/` | `manuscript_values.py` (manuscript values from the released results), `check_frame_labels.py` (state labels from a frame you build), `parity_historical.py` |
| `docs/` | [REPRODUCTION.md](docs/REPRODUCTION.md) (both reproduction paths, table and figure map, known gaps), [STATE_CELLS.md](docs/STATE_CELLS.md) |

## Environment

```bash
uv sync
uv run pytest
```

Python 3.12; NumPy and SciPy, with pytest in the development group.

## Data

Fitted models, stored analysis outputs and frame build logs are distributed through Hugging Face:
[`onchain-trading-research/onchain-trading-behavior-data`](https://huggingface.co/datasets/onchain-trading-research/onchain-trading-behavior-data)
(CC BY-NC-SA 4.0; the models and results were computed with features derived from Binance market data). Raw
Ethereum and Binance data and the transaction-level analysis frames are not distributed. This repository contains no
data; `retrieval/` downloads the raw data from the providers, under their terms.

[docs/REPRODUCTION.md](docs/REPRODUCTION.md) describes two paths: from the released artifacts to the manuscript's
tables and figures, and from the providers' raw data to the frames, with the steps that cannot currently be reproduced
end to end. Full independent reproduction from the public artifacts alone is not possible, because the frames are
not distributed. The release includes a verification script that checks 38 manuscript numerical anchors against the stored
analysis outputs (`scripts/manuscript_values.py`). The frame columns and state labels are defined in [docs/STATE_CELLS.md](docs/STATE_CELLS.md).

## Citation

If you use this code, please cite the paper:

> Wen-Ting Wang and Shen-Ning Tung (2026). *State-Conditional Trading Behavior Across Onchain Execution Identities.* arXiv:2612.41768 [q-fin.TR]. https://arxiv.org/abs/2612.41768

```bibtex
@misc{wang2026stateconditional,
  title         = {State-Conditional Trading Behavior Across Onchain Execution Identities},
  author        = {Wang, Wen-Ting and Tung, Shen-Ning},
  year          = {2026},
  eprint        = {2612.41768},
  archivePrefix = {arXiv},
  primaryClass  = {q-fin.TR},
  url           = {https://arxiv.org/abs/2612.41768}
}
```

Citation metadata is in [CITATION.cff](CITATION.cff); contributors are listed in [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Licence

Code: MIT ([LICENSE](LICENSE)). Data on Hugging Face: CC BY-NC-SA 4.0.
