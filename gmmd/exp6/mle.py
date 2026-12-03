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
* :func:`fit_em_learned_weights` -- the same regularised band-variance family with ML weight updates,
  stable log-sum-exp, reproducible restart selection, and full component-mass diagnostics.  It is used
  by the Exp 4 discrete-endpoint follow-up; the original fixed-weight exp6 path is unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gmmd.exp6.dct import LOG2PI

__all__ = ["fit_k1", "fit_em", "fit_em_learned_weights", "component_logpdf"]


def fit_k1(Y, basis, unbiased=True):
    """``Y`` (n, d) coefficients -> ``(mean (1, d), lam (1, B))``.

    ``unbiased=True`` preserves exp6's finite-sample moment diagnostic.  Endpoint-density
    maximum-likelihood fits use ``unbiased=False`` (the closed-form MLE denominator is ``n``).
    """
    n = Y.shape[0]
    m = Y.mean(0, keepdim=True)
    denom = n - 1 if unbiased else n
    if denom <= 0:
        raise ValueError("at least two samples are required for an unbiased variance")
    lam = basis.band_sum((Y - m) ** 2).sum(0) / (basis.n_b.to(Y.dtype) * denom)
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


def _kmeanspp_indices(Y, K, gen):
    n = Y.shape[0]
    idx = [int(torch.randint(0, n, (1,), generator=gen))]
    d2 = ((Y - Y[idx[0]]) ** 2).sum(1)
    for _ in range(1, K):
        p = d2 / d2.sum() if float(d2.sum()) > 0 else torch.full_like(d2, 1.0 / n)
        i = int(torch.multinomial(p.float().cpu(), 1, generator=gen))
        idx.append(i)
        d2 = torch.minimum(d2, ((Y - Y[i]) ** 2).sum(1))
    return idx


def _kmeanspp(Y, K, gen):
    return Y[_kmeanspp_indices(Y, K, gen)].clone()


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


def fit_em_learned_weights(Y, basis, K, restarts=5, iterations=100, nu=1.0,
                           floor_frac=1e-6, seed=0, tol=1e-10,
                           negligible_weight=1e-2, initial_indices=None,
                           near_empty_mass=1e-10):
    """Variance-constrained EM with maximum-likelihood means and mixture weights.

    Means and weights are maximum-likelihood updates.  Band variances use the same explicit
    ``nu``-pseudo-observation shrinkage toward the pooled K=1 MLE as :func:`fit_em`; this is the
    variance regularisation needed when ``n`` is small relative to ``K`` and the pixel dimension.
    With ``nu=0`` this is ML subject only to the relative variance floor. The E step and restart
    selection use log-sum-exp; the restart with largest training objective is returned.
    ``initial_indices`` optionally supplies exactly matched restart means across covariance
    families. A component with mass below ``near_empty_mass`` retains its mean, resets its
    variance to the pooled variance, and keeps its ML weight; it is not forcibly reseeded.

    Returns ``(coefficient_means, band_variances, weights, info)``.  ``info`` records every
    restart, effective component counts, and negligible-mass components.
    """
    Y = Y.double()
    n, _ = Y.shape
    if not 1 <= int(K) <= n:
        raise ValueError(f"K must be in [1, n], got K={K}, n={n}")
    n_b = basis.n_b.double().to(Y.device)
    _, lam_pool_ = fit_k1(Y, basis, unbiased=False)
    lam_pool = lam_pool_[0].clamp_min(torch.finfo(Y.dtype).tiny)
    floor = (float(floor_frac) * lam_pool).clamp_min(torch.finfo(Y.dtype).tiny)
    tiny = torch.finfo(Y.dtype).tiny
    all_restarts, candidates = [], []

    if initial_indices is not None:
        initial_indices = np.asarray(initial_indices, dtype=np.int64)
        if initial_indices.shape != (int(restarts), int(K)):
            raise ValueError("initial_indices must have shape "
                             f"({int(restarts)}, {int(K)}), got {initial_indices.shape}")
        if (initial_indices < 0).any() or (initial_indices >= n).any():
            raise ValueError("initial_indices contains an out-of-range sample index")

    for r in range(int(restarts)):
        gen = torch.Generator().manual_seed((int(seed) * 1000 + r) % (2 ** 63 - 1))
        init_idx = (_kmeanspp_indices(Y.cpu(), int(K), gen) if initial_indices is None
                    else initial_indices[r].tolist())
        mu = Y[init_idx].clone()
        lam = lam_pool[None].repeat(int(K), 1)
        weights = torch.full((int(K),), 1.0 / int(K), dtype=Y.dtype, device=Y.device)
        prev = -math.inf
        floor_hits = 0
        converged = False

        for it in range(int(iterations)):
            lp = component_logpdf(Y, mu, lam, basis) + torch.log(weights.clamp_min(tiny))[None]
            ll_t = torch.logsumexp(lp, 1).sum()
            prior_t = (-0.5 * float(nu) * n_b[None]
                       * (torch.log(lam) + lam_pool[None] / lam)).sum()
            obj = float(ll_t + prior_t)
            resp = torch.softmax(lp, 1)
            Nk = resp.sum(0)
            occupied = Nk > float(near_empty_mass)
            new_mu = (resp.T @ Y) / Nk.clamp_min(float(near_empty_mass))[:, None]
            mu = torch.where(occupied[:, None], new_mu, mu)
            weights = Nk / Nk.sum()
            S = torch.stack([
                (resp[:, k:k + 1] * basis.band_sum((Y - mu[k]) ** 2)).sum(0)
                for k in range(int(K))
            ])
            denom = n_b * (Nk[:, None] + float(nu))
            lam_new = (S + float(nu) * n_b * lam_pool) / denom.clamp_min(tiny)
            lam_new = torch.where(occupied[:, None], lam_new, lam_pool[None])
            floor_hits += int((lam_new < floor).sum())
            lam = torch.maximum(lam_new, floor)
            if math.isfinite(prev) and abs(obj - prev) <= float(tol) * max(abs(obj), 1.0):
                converged = True
                break
            prev = obj

        lp = component_logpdf(Y, mu, lam, basis) + torch.log(weights.clamp_min(tiny))[None]
        ll = float(torch.logsumexp(lp, 1).sum())
        prior = float((-0.5 * float(nu) * n_b[None]
                       * (torch.log(lam) + lam_pool[None] / lam)).sum())
        resp = torch.softmax(lp, 1)
        Nk = resp.sum(0)
        entropy = -(weights * torch.log(weights.clamp_min(tiny))).sum()
        summary = dict(
            restart=r,
            initial_indices=[int(i) for i in init_idx],
            iterations=it + 1,
            converged=bool(converged),
            train_loglik_per_dim=ll / (n * basis.d),
            objective=ll + prior,
            weights=weights.detach().cpu().tolist(),
            N_k=Nk.detach().cpu().tolist(),
            effective_components_entropy=float(torch.exp(entropy)),
            components_with_N_ge_1=int((Nk >= 1).sum()),
            negligible_components=[int(k) for k in torch.where(weights < float(negligible_weight))[0]],
            resp_perplexity_mean=float(torch.exp(
                -(resp * resp.clamp_min(1e-300).log()).sum(1)).mean()),
            floor_hits=int(floor_hits),
        )
        all_restarts.append(summary)
        candidates.append((mu.clone(), lam.clone(), weights.clone(), summary))

    best = max(candidates, key=lambda z: z[3]["objective"])
    mu, lam, weights, best_summary = best
    info = dict(best_restart=int(best_summary["restart"]), K=int(K), restarts=int(restarts),
                max_iterations=int(iterations), nu=float(nu), floor_frac=float(floor_frac),
                near_empty_mass=float(near_empty_mass),
                weight_update="maximum likelihood: pi_k = N_k / n",
                restart_rule="largest regularised training objective",
                negligible_weight_threshold=float(negligible_weight),
                best=best_summary, restart_summaries=all_restarts)
    return mu, lam, weights, info
