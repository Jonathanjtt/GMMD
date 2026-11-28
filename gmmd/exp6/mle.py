"""Candidate D: maximum-likelihood fits of the SAME fixed-weight band-diagonal mixture family to
cached teacher endpoints (a finite-sample target/objective comparator, not a capacity ceiling).

All work happens in coefficient space ``y = T x`` (T orthonormal, so densities are unchanged).

* :func:`fit_k1`  -- closed form: sample mean, unbiased band variances (the clearly labelled K = 1
  family diagnostic; with ``basis = IdentityBasis`` it is the isotropic single-Gaussian fit).
* :func:`fit_em`  -- K components, weights FIXED at 1/K, MAP-EM with a conjugate-style shrinkage of
  each band variance toward the pooled K = 1 band variance worth ``nu`` pseudo-observations:

      lambda_kb = (sum_n r_nk ||(y_n - mu_k)_b||^2 + nu n_b lambda_pool,b) / (n_b (N_k + nu)),

  floor ``floor_frac * lambda_pool,b``; k-means++ initialisation; ``restarts`` restarts, the best
  (regularised) training objective wins.  With 32 endpoints and K = 8 each component sees ~4 samples:
  responsibilities, components with N_k >= 1 and the floor hits are recorded so that an unstable fit
  is visible rather than presented as an oracle.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gmmd.exp6.dct import LOG2PI

__all__ = ["fit_k1", "fit_em", "component_logpdf"]


def fit_k1(Y, basis):
    """``Y`` (n, d) coefficients -> ``(mean (1, d), lam (1, B))`` with unbiased band variances."""
    n = Y.shape[0]
    m = Y.mean(0, keepdim=True)
    lam = basis.band_sum((Y - m) ** 2).sum(0) / (basis.n_b.to(Y.dtype) * (n - 1))
    return m, lam[None]


def component_logpdf(Y, means, lam, basis):
    """``(n, K)`` log densities of coefficient vectors ``Y`` (n, d) under each band-diagonal component."""
    n_b = basis.n_b.to(Y.dtype)
    out = []
    for k in range(means.shape[0]):
        dev = Y - means[k]
        quad = basis.band_sum(dev * dev) @ (1.0 / lam[k])
        out.append(-0.5 * (basis.d * LOG2PI + (n_b * torch.log(lam[k])).sum() + quad))
    return torch.stack(out, -1)


def _kmeanspp(Y, K, gen):
    n = Y.shape[0]
    idx = [int(torch.randint(0, n, (1,), generator=gen))]
    d2 = ((Y - Y[idx[0]]) ** 2).sum(1)
    for _ in range(1, K):
        p = d2 / d2.sum() if float(d2.sum()) > 0 else torch.full_like(d2, 1.0 / n)
        i = int(torch.multinomial(p.float().cpu(), 1, generator=gen))
        idx.append(i)
        d2 = torch.minimum(d2, ((Y - Y[i]) ** 2).sum(1))
    return Y[idx].clone()


def fit_em(Y, basis, K, restarts=5, iterations=100, nu=1.0, floor_frac=1e-6, seed=0, tol=1e-10):
    """Fixed-weight MAP-EM (module docstring).  Returns ``(means (K, d), lam (K, B), info)``."""
    Y = Y.double()
    n_b = basis.n_b.double().to(Y.device)
    _, lam_pool = fit_k1(Y, basis)
    lam_pool = lam_pool[0]
    floor = floor_frac * lam_pool
    best = None
    for r in range(int(restarts)):
        gen = torch.Generator().manual_seed((int(seed) * 1000 + r) % (2 ** 63 - 1))
        mu = _kmeanspp(Y.cpu(), K, gen).to(Y.device)
        lam = lam_pool[None].repeat(K, 1)
        prev, floor_hits = -math.inf, 0
        for it in range(int(iterations)):
            lp = component_logpdf(Y, mu, lam, basis) - math.log(K)                  # (n, K)
            ll = float(torch.logsumexp(lp, 1).sum())
            # MAP objective: data log-likelihood + log of the (improper) shrinkage prior terms
            prior = float((-0.5 * nu * n_b[None] * (torch.log(lam) + lam_pool[None] / lam)).sum())
            obj = ll + prior
            resp = torch.softmax(lp, 1)
            Nk = resp.sum(0)
            new_mu = (resp.T @ Y) / Nk.clamp_min(1e-12)[:, None]
            mu = torch.where((Nk > 1e-8)[:, None], new_mu, mu)
            S = torch.stack([(resp[:, k:k + 1] * basis.band_sum((Y - mu[k]) ** 2)).sum(0) for k in range(K)])
            lam_new = (S + nu * n_b * lam_pool) / (n_b * (Nk[:, None] + nu))
            floor_hits += int((lam_new < floor).sum())
            lam = torch.maximum(lam_new, floor)
            if abs(obj - prev) < tol * abs(obj):
                break
            prev = obj
        lp = component_logpdf(Y, mu, lam, basis) - math.log(K)
        ll = float(torch.logsumexp(lp, 1).sum())
        obj = ll + float((-0.5 * nu * n_b[None] * (torch.log(lam) + lam_pool[None] / lam)).sum())
        resp = torch.softmax(lp, 1)
        info = dict(restart=r, iterations=it + 1, train_loglik_per_dim=ll / (Y.shape[0] * basis.d),
                    objective=obj, N_k=resp.sum(0).tolist(), components_with_N_ge_1=int((resp.sum(0) >= 1).sum()),
                    resp_perplexity_mean=float(torch.exp(-(resp * resp.clamp_min(1e-300).log()).sum(1)).mean()),
                    floor_hits=floor_hits)
        if best is None or obj > best[2]["objective"]:
            best = (mu, lam, info)
    mu, lam, info = best
    info.update(K=K, restarts=int(restarts), nu=float(nu), floor_frac=float(floor_frac), weights="fixed 1/K")
    return mu, lam, info
