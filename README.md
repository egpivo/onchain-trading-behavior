# latent-response-logit

[![tests](https://github.com/egpivo/onchain-trading-behavior/actions/workflows/ci.yml/badge.svg)](https://github.com/egpivo/onchain-trading-behavior/actions/workflows/ci.yml)

A latent-class logit for **address-level response heterogeneity** in event data.

Each observational unit (here a signing address `o`) has
- an intercept `alpha_o`: its baseline tendency to buy, on the log-odds scale, and
- a latent class `z_o`, drawn once per unit, whose slopes act on the state centred within the unit.

The shared-response baseline keeps `alpha_o` and one flexible (spline) response to the state for every
unit. The class model adds the class slopes. Keeping the two apart isolates a difference in responses on
the log-odds scale. The models are compared by the held-out paired log score.

**Estimation.** Penalized marginal maximum likelihood:
- the classes are summed out exactly;
- Gaussian penalties are placed on the intercepts, spline and class slopes;
- the optimiser is L-BFGS-B with an analytic gradient.

Class probabilities and predictions plug in the point estimate. They average over the class, not over
parameter uncertainty.

## Layout
| Module | Contents |
|---|---|
| `engine` | estimation engine (frozen; byte-identical to the version used in the paper, checked by a test) |
| `selection` | admissibility and K-selection rules |
| `rules` | gap-closing observable grouping baseline (fixed-group version of the class model) |
| `scoring` | paired log-score gain, swap-weighted and equal-operator |
| `validation` | input checks before building the engine's `Transform` / `Design` (invalid input raises `ValueError`; nothing is imputed) |

## Environment
```bash
uv sync           # Python 3.12, numpy, scipy (+ pytest in the dev group)
uv run pytest
```

## Data
The analysis data and results are distributed separately as a Hugging Face dataset:
[`egpivo/onchain-trading-behavior-data`](https://huggingface.co/datasets/egpivo/onchain-trading-behavior-data)
(CC BY-NC-SA 4.0; contains features derived from Binance market data). This repository
contains no data.
