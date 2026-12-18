# Vendored verbatim from the frozen V1 engine: V1 research code @8ec82dc,
# realdata/conditional_policy/stage1a/model.py (SHA-256 446dfe975008711fc87517ecc6f39a6d1b2745e6bffeced2dcd27100efd5279c).
# Do not edit: tests/test_engine_frozen.py checks that the body below is byte-identical to that file.
# --- BEGIN FROZEN ---
"""Stage 1a model engine (CP_BENCHMARK_AND_IDENTIFICATION.md §1-§3; frozen by the Stage 1a freeze commit).

One penalised multinomial-logit family, reference category 0, C1 = C - 1 free categories:
  M_int  eta_c = gamma_c + alpha[o,c]
  B0     eta_c = gamma_c + alpha[o,c] + Xb beta_c                       Xb: additive natural cubic splines, 4 df per feature
  B0+    as B0 with Xb+ (8 df per feature + GAPxVOL and GAPxIMP 4x4 tensor terms)
  B1     eta_kc = B0 + Xc g[k,c], one latent class z(o) in 1..K per origin, Xc = s - sbar(o) (within-origin centred, fitting window)
B1 is fitted by maximising the origin-level mixture marginal likelihood sum_o log sum_k pi_k prod_i P(a_i | k) directly
(L-BFGS-B, analytic gradient); this is the same objective the draft's EM maximises. Penalties (on the summed log-likelihood):
1/2 lam_alpha |alpha|^2 + 1/2 lam_b |beta|^2 + 1/2 lam_delta |g|^2; gamma and the class logits are unpenalised. After convergence the
class deviations are reported re-centred (sum_k pi_k g_k = 0); the shift gbar is stored and added back for prediction, which is the
exact compensating shift into the common response and alpha, so every prediction is unchanged. Held-out B1 predictions use r[o,k] computed from the origin's fitting-window rows only.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

MAXITER, MAXCOR, FTOL, GTOL = 5000, 20, 1e-9, 1e-4
INIT_G_SD = 0.5


# ---------------------------------------------------------------- bases
def ns_basis(z, knots):
    """natural cubic spline basis without intercept: [z, N_1 .. N_{K-2}] (ESL eq. 5.4-5.5); linear only if the knots are not distinct
    (e.g. a binary feature)"""
    k = np.asarray(knots, float); K = len(k)
    if len(np.unique(k)) < K:
        return z[:, None]
    d = lambda j: (np.maximum(z - k[j], 0) ** 3 - np.maximum(z - k[K - 1], 0) ** 3) / (k[K - 1] - k[j])
    dK = d(K - 2)
    return np.column_stack([z] + [d(j) - dK for j in range(K - 2)])


class Transform:
    """TRAIN-only constants: raw clip at 0.5 / 99.5 %, robust z (median, IQR), spline knots, basis centring / scaling"""

    def __init__(self, S_train, names, tensors=(("GAP", "VOL"), ("GAP", "IMP"))):
        self.names = list(names); x = np.asarray(S_train, float)
        self.lo, self.hi = np.nanquantile(x, 0.005, axis=0), np.nanquantile(x, 0.995, axis=0)
        xc = np.clip(x, self.lo, self.hi); self.med = np.nanmedian(xc, axis=0)
        iqr = np.nanquantile(xc, 0.75, axis=0) - np.nanquantile(xc, 0.25, axis=0); sd = np.nanstd(xc, axis=0)
        self.iqr = np.where(iqr > 0, iqr, np.where(sd > 0, sd, 1.0))
        z = self.z(x)
        self.k4 = [np.nanquantile(z[:, j], [0.01, 0.25, 0.5, 0.75, 0.99]) for j in range(z.shape[1])]
        self.k8 = [np.nanquantile(z[:, j], [0.01] + [i / 8 for i in range(1, 8)] + [0.99]) for j in range(z.shape[1])]
        self.tensors = [(self.names.index(a), self.names.index(b)) for a, b in tensors if a in self.names and b in self.names]
        B4, B8 = self._raw(z, False), self._raw(z, True)
        self.m4, self.s4 = B4.mean(0), np.where(B4.std(0) > 0, B4.std(0), 1.0)
        self.m8, self.s8 = B8.mean(0), np.where(B8.std(0) > 0, B8.std(0), 1.0)
        self.zm, self.zs = z.mean(0), np.where(z.std(0) > 0, z.std(0), 1.0)

    def z(self, x):
        return (np.clip(np.asarray(x, float), self.lo, self.hi) - self.med) / self.iqr

    def _raw(self, z, plus):
        cols = [ns_basis(z[:, j], (self.k8 if plus else self.k4)[j]) for j in range(z.shape[1])]
        if plus:
            for a, b in self.tensors:
                A, B = ns_basis(z[:, a], self.k4[a]), ns_basis(z[:, b], self.k4[b])
                cols.append((A[:, :, None] * B[:, None, :]).reshape(len(z), A.shape[1] * B.shape[1]))
        return np.column_stack(cols)

    def basis(self, x, plus=False):
        """centred / scaled spline design; the first column of each feature block is the (centred, scaled) linear term"""
        B = self._raw(self.z(x), plus)
        return (B - (self.m8 if plus else self.m4)) / (self.s8 if plus else self.s4)

    def zlin(self, x):
        """the class-deviation inputs: z scaled to unit TRAIN SD (centring is within origin, done per fit)"""
        return self.z(x) / self.zs


# ---------------------------------------------------------------- design
class Design:
    """one action: y in 0..C-1, dense origin index o, Xb (B0 basis), Xp (B0+ basis), Z (class-deviation inputs), win, cap"""

    def __init__(self, y, o, Xb, Xp, Z, win, cap, C):
        self.y, self.o, self.Xb, self.Xp, self.Z, self.win, self.cap = np.asarray(y, np.int64), np.asarray(o, np.int64), Xb, Xp, Z, np.asarray(win), np.asarray(cap, bool)
        self.C = int(C); self.n_o = int(self.o.max()) + 1

    def origin_means(self, idx):
        cnt = np.bincount(self.o[idx], minlength=self.n_o).astype(float)
        m = np.stack([np.bincount(self.o[idx], self.Z[idx, j], self.n_o) for j in range(self.Z.shape[1])], 1) / np.maximum(cnt, 1)[:, None]
        return m, cnt


# ---------------------------------------------------------------- likelihood
def _rowll(eta, y):
    """eta: n x C1 logits vs reference 0. Returns per-row log P(y) and P (n x C1)"""
    m = np.maximum(eta.max(1), 0.0); ex = np.exp(eta - m[:, None]); den = np.exp(-m) + ex.sum(1)
    P = ex / den[:, None]; lse = m + np.log(den)
    num = np.where(y > 0, eta[np.arange(len(y)), np.maximum(y - 1, 0)], 0.0)
    return num - lse, P


class Problem:
    """data for one fit: rows idx of design D, model kind in {int, b0, b0p, b1}, K, penalties"""

    def __init__(self, D, idx, kind, K=1, lam_a=1.0, lam_b=1e-3, lam_d=1.0):
        self.D, self.idx, self.kind, self.K = D, np.asarray(idx), kind, (K if kind == "b1" else 1)
        self.C1 = D.C - 1; self.y = D.y[self.idx]; self.o = D.o[self.idx]; self.n_o = D.n_o
        self.X = None if kind == "int" else (D.Xp if kind == "b0p" else D.Xb)[self.idx]
        self.pb = 0 if self.X is None else self.X.shape[1]
        self.sbar, self.cnt = D.origin_means(self.idx)
        self.Xc = (D.Z[self.idx] - self.sbar[self.o]) if kind == "b1" else None
        self.d = 0 if self.Xc is None else self.Xc.shape[1]
        self.Y1 = np.zeros((len(self.y), self.C1)); self.Y1[self.y > 0, self.y[self.y > 0] - 1] = 1.0
        self.lam_a, self.lam_b, self.lam_d = lam_a, lam_b, lam_d
        self.sizes = [self.C1, self.n_o * self.C1, self.pb * self.C1, self.K * self.d * self.C1, self.K if self.K > 1 else 0]

    def unpack(self, th):
        out, i = [], 0
        for s in self.sizes:
            out.append(th[i:i + s]); i += s
        gam, alp, bet, g, rho = out
        return gam, alp.reshape(self.n_o, self.C1), bet.reshape(self.pb, self.C1), g.reshape(self.K, self.d, self.C1), rho

    def base(self, gam, alp, bet):
        b = gam[None, :] + alp[self.o]
        return b + self.X @ bet if self.pb else b

    def fg(self, th):
        gam, alp, bet, g, rho = self.unpack(th); base = self.base(gam, alp, bet)
        pen = 0.5 * (self.lam_a * (alp ** 2).sum() + self.lam_b * (bet ** 2).sum() + self.lam_d * (g ** 2).sum())
        if self.kind != "b1":
            ll, P = _rowll(base, self.y); G = self.Y1 - P; f = -ll.sum() + pen
            ggam = -G.sum(0); galp = -np.stack([np.bincount(self.o, G[:, c], self.n_o) for c in range(self.C1)], 1) + self.lam_a * alp
            gbet = (-(self.X.T @ G) + self.lam_b * bet) if self.pb else bet
            return f, np.concatenate([ggam, galp.ravel(), gbet.ravel()])
        K = self.K; ell = np.empty((self.n_o, K)); lls, Ps = [], []
        for k in range(K):
            ll, P = _rowll(base + self.Xc @ g[k], self.y); lls.append(ll); Ps.append(P); ell[:, k] = np.bincount(self.o, ll, self.n_o)
        logpi = rho - logsumexp(rho); A = ell + logpi; Lo = logsumexp(A, axis=1); r = np.exp(A - Lo[:, None])
        f = -Lo.sum() + pen; Gt = np.zeros_like(base); gg = np.empty_like(g)
        for k in range(K):
            Gk = r[self.o, k][:, None] * (self.Y1 - Ps[k]); Gt += Gk; gg[k] = -(self.Xc.T @ Gk) + self.lam_d * g[k]
        ggam = -Gt.sum(0); galp = -np.stack([np.bincount(self.o, Gt[:, c], self.n_o) for c in range(self.C1)], 1) + self.lam_a * alp
        gbet = (-(self.X.T @ Gt) + self.lam_b * bet) if self.pb else bet
        has = self.cnt > 0; grho = -(r[has].sum(0) - has.sum() * np.exp(logpi))
        return f, np.concatenate([ggam, galp.ravel(), gbet.ravel(), gg.ravel(), grho])

    def x0(self, init=None, seed=0):
        th = np.zeros(sum(self.sizes))
        if init is not None:                                                # warm start gamma / alpha / beta from a nested fit
            gam, alp, bet = init; i = 0
            th[:self.C1] = gam; th[self.C1:self.C1 + self.n_o * self.C1] = alp.ravel()
            if self.pb and bet is not None and bet.size == self.pb * self.C1:
                th[self.C1 + self.n_o * self.C1:self.C1 + (self.n_o + self.pb) * self.C1] = bet.ravel()
        else:
            p = np.bincount(self.y, minlength=self.C1 + 1) + 1.0; th[:self.C1] = np.log(p[1:] / p[0])
        if self.kind == "b1":
            rng = np.random.default_rng(seed); s = self.sizes; i0 = s[0] + s[1] + s[2]
            th[i0:i0 + s[3]] = rng.normal(0, INIT_G_SD, s[3])
        return th


def fit(D, idx, kind, K=1, lam_a=1.0, lam_b=1e-3, lam_d=1.0, seed=0, init=None):
    pr = Problem(D, idx, kind, K, lam_a, lam_b, lam_d)
    res = minimize(pr.fg, pr.x0(init, seed), jac=True, method="L-BFGS-B", options=dict(maxiter=MAXITER, maxcor=MAXCOR, ftol=FTOL, gtol=GTOL, maxfun=3 * MAXITER))
    gam, alp, bet, g, rho = pr.unpack(res.x)
    out = dict(kind=kind, K=pr.K, lam_a=lam_a, lam_b=lam_b, lam_d=lam_d, seed=seed, obj=float(res.fun), converged=bool(res.success), nit=int(res.nit),
               message=str(res.message), gam=gam.copy(), alp=alp.copy(), bet=bet.copy(), sbar=pr.sbar, cnt=pr.cnt)
    if kind == "b1":
        r, _ = responsibilities(pr, res.x); pi = np.exp(rho - logsumexp(rho))
        gbar = np.einsum("k,kdc->dc", pi, g)                                    # reported content: sum_k pi_k g_k = 0; predictions use g + gbar
        out.update(g=g - gbar[None], gbar=gbar, pi=pi, r=r, rho=rho.copy())
    return out


def responsibilities(pr, th):
    gam, alp, bet, g, rho = pr.unpack(th); base = pr.base(gam, alp, bet); ell = np.zeros((pr.n_o, pr.K))
    for k in range(pr.K):
        ll, _ = _rowll(base + pr.Xc @ g[k], pr.y); ell[:, k] = np.bincount(pr.o, ll, pr.n_o)
    logpi = rho - logsumexp(rho); A = ell + logpi; r = np.exp(A - logsumexp(A, axis=1)[:, None])
    return r, ell


def row_loglik(D, F, idx):
    """per-row held-out log P(y) for rows idx under fitted model F (B1: mixture with fitting-window responsibilities)"""
    o = D.o[idx]; y = D.y[idx]; base = F["gam"][None, :] + F["alp"][o]
    if F["kind"] in ("b0", "b1"):
        base = base + D.Xb[idx] @ F["bet"]
    elif F["kind"] == "b0p":
        base = base + D.Xp[idx] @ F["bet"]
    if F["kind"] != "b1":
        return _rowll(base, y)[0]
    Xc = D.Z[idx] - F["sbar"][o]; gfull = F["g"] + F["gbar"][None]               # undo the reporting re-centre: identical predictions
    L = np.stack([_rowll(base + Xc @ gfull[k], y)[0] for k in range(F["K"])], 1)
    return logsumexp(L + np.log(np.maximum(F["r"][o], 1e-300)), axis=1)


def per_origin(D, idx, la, lb):
    """per-origin sums of (la - lb) and counts over rows idx"""
    o = D.o[idx]; return np.bincount(o, la - lb, D.n_o), np.bincount(o, minlength=D.n_o).astype(float)


def gain(s, c):
    return float(s.sum() / c.sum()) if c.sum() else np.nan


def cluster_se(s, c):
    k = c > 0; G = int(k.sum()); Dh = s[k].sum() / c[k].sum()
    return float(np.sqrt(((s[k] - Dh * c[k]) ** 2).sum() * G / max(G - 1, 1)) / c[k].sum())


def boot_lo(s, c, B, q, seed):
    k = np.flatnonzero(c > 0); rng = np.random.default_rng(seed); out = np.empty(B)
    for b in range(B):
        j = k[rng.integers(0, len(k), len(k))]; out[b] = s[j].sum() / c[j].sum()
    return float(np.quantile(out, q)), out


def class_stats(F):
    """admissibility inputs from one B1 fit: masses, MAP origin counts, effective rows, discrimination (origins with fitting rows)"""
    has = F["cnt"] > 0; r = F["r"][has]; n = F["cnt"][has]; mp = r.argmax(1)
    return dict(pi=F["pi"].tolist(), min_mass=float(F["pi"].min()), map_origins=np.bincount(mp, minlength=F["K"]).tolist(),
                eff_rows=(r * n[:, None]).sum(0).tolist(), discrim=float(r.max(1).mean()))
