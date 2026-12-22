"""Latent-class logit for address-level response heterogeneity.

Each signing address o has its own intercept alpha_o (its baseline tendency to buy, on the
log-odds scale). The shared-response model lets the market state s move the log odds the
same way for every address; the class model adds a latent class z_o, drawn once per address,
whose slopes act on the state centred within the address. Parameters are estimated by
penalized marginal maximum likelihood (Gaussian penalties; classes summed out exactly);
class probabilities and predictions plug in the point estimate.

Modules
  engine     frozen V1 estimation engine (Transform, Design, fit, row_loglik, ...)
  selection  admissibility and K-selection rules
  rules      gap-closing observable grouping baseline
  scoring    paired log-score gain, swap-weighted and equal-operator
  validation input checks before building engine.Transform / engine.Design
  states     frozen V1 market states, state cells and the C2 support / CMI test
"""
from . import engine, rules, scoring, selection, states, validation
from .engine import Design, Transform, fit, row_loglik

__all__ = ["engine", "rules", "scoring", "selection", "states", "validation", "Design", "Transform", "fit", "row_loglik"]
__version__ = "0.1.0"
