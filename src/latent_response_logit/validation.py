"""Input validation for the frozen engine's Transform and Design.

The engine (engine.py) is frozen and is not edited. These constructors check inputs and then
build the engine objects unchanged, so valid inputs give identical results. Invalid inputs
raise ValueError; nothing is imputed or reassigned.

Missing values: the engine's training constants use NaN-aware quantiles, so isolated NaN cells
are accepted in the training matrix of `transform`. A feature that is entirely NaN, and any
infinite value, is rejected. Matrices passed to `basis`, `zlin` or `design` must be finite;
missing states are not supported there and must be removed by the caller.
"""
from __future__ import annotations

import numpy as np

from . import engine as M


def _matrix(x, name, ncol=None, allow_nan=False):
    x = np.asarray(x, float)
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {x.shape}")
    if x.shape[0] == 0:
        raise ValueError(f"{name} has no rows")
    if ncol is not None and x.shape[1] != ncol:
        raise ValueError(f"{name} has {x.shape[1]} columns, expected {ncol}")
    if np.isinf(x).any():
        raise ValueError(f"{name} contains infinite values")
    if not allow_nan and np.isnan(x).any():
        raise ValueError(f"{name} contains NaN; missing values are not supported here")
    return x


def transform(S_train, names, **kw):
    """engine.Transform after checking shape, finiteness and that no feature is all-NaN."""
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("names must be non-empty and unique")
    x = _matrix(S_train, "S_train", ncol=len(names), allow_nan=True)
    allnan = np.isnan(x).all(0)
    if allnan.any():
        raise ValueError(f"all-NaN features: {[n for n, a in zip(names, allnan) if a]}")
    return M.Transform(x, names, **kw)


def state_matrix(tr, S):
    """Check a state matrix before tr.basis / tr.zlin: 2-D, one column per feature, finite."""
    return _matrix(S, "S", ncol=len(tr.names))


def design(y, o, Xb, Xp, Z, win, cap, C):
    """engine.Design after checking lengths, labels, origin indices and finiteness."""
    C = int(C)
    if C < 2:
        raise ValueError(f"C must be >= 2, got {C}")
    y, o = np.asarray(y), np.asarray(o)
    if y.ndim != 1 or o.ndim != 1:
        raise ValueError("y and o must be 1-D")
    n = len(y)
    if n == 0:
        raise ValueError("design has no rows")
    for name, v in (("o", o), ("win", np.asarray(win)), ("cap", np.asarray(cap))):
        if v.shape != (n,):
            raise ValueError(f"{name} has shape {v.shape}, expected ({n},)")
    for name, v in (("y", y), ("o", o)):
        if not np.issubdtype(v.dtype, np.integer):
            raise ValueError(f"{name} must be integer-valued")
    if y.min() < 0 or y.max() >= C:
        raise ValueError(f"y must lie in 0..{C - 1}")
    if o.min() < 0:
        raise ValueError("origin indices must be non-negative")
    for name, X in (("Xb", Xb), ("Xp", Xp), ("Z", Z)):
        X = _matrix(X, name)
        if X.shape[0] != n:
            raise ValueError(f"{name} has {X.shape[0]} rows, expected {n}")
    return M.Design(y, o, Xb, Xp, Z, win, cap, C)
