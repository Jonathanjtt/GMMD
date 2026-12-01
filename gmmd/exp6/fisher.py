"""Joint-Fisher natural-gradient VI for fixed-weight band-diagonal Gaussian mixtures (exp6, stage A).

Target and objective.  For one (anchor ``x_t``, interval) the target is the continuous-time VE
Bayes conditional, accessed only through the SAME oracle as IBW
(:class:`gmmd.ibw_batched.VEConditionalScores`): ``b_hat(x) = s_theta(x, s) + (x_t - x) / Delta``.
The mixture ``q = sum_k pi_k q_k`` has FIXED weights ``pi_k = 1/K`` and components
``q_k = N(m_k, T^T diag(lambda_k,b(i)) T)`` (:mod:`gmmd.exp6.dct`; :class:`IdentityBasis` gives the
isotropic family).  The flow descends the marginal reverse KL in the Fisher metric of the joint
``q(x, k)`` (``outputs/exp6_dct_fisher/PROMPT.md``):

    v(x)          = grad log q(x) - b_hat(x)            (FULL mixture score, not the component's)
    g_k           = E_{q_k}[v]
    h_ki          = E_{q_k}[(T v)_i (T(x - m_k))_i / lambda_k,b(i)]      (score-only Stein estimate
                                                                         of diag(T H_k T^T))
    hbar_kb       = (1/n_b) sum_{i in b} h_ki
    dm_k/dtau     = -T^T [lambda_k,b(i) (T g_k)_i]
    dlambda_kb/dtau = -lambda_kb^2 hbar_kb

With a nonconservative neural score these updates need not descend any globally defined KL; no
scalar target density exists here, so no reverse-KL value is ever reported.

Discretisation (first-order; a retraction, not an exact finite-time integrator), step ``h``:

    lambda+ = lambda exp(clip(-h lambda hbar, -c, +c))        positive by construction
    m+      = m - h T^T [lambda+ (T g)]                        VARIANCE FIRST

Both use the same Monte-Carlo estimates (one batch of oracle calls per iteration), so the split
only changes which variance preconditions the mean step -- a first-order-consistent choice.  It is
needed because the IBW-matched initialisation has ``lambda = gap ~ 8 v_anc``: an unsplit mean step
multiplies the error in the stiffest directions by ``1 - h lambda / lambda* ~ 1 - 8 h`` (divergent
for ``h > 0.25``), while one clipped variance step first brings ``lambda`` within ``e`` of
``lambda*``.  ``c`` (``logstep_clip``) bounds the per-iteration change of every band variance to a
factor ``e^c``; how often it binds is recorded per iteration.

Monte Carlo, matched to IBW (:func:`gmmd.ibw_batched.fit_batched`): one generator per anchor; per
iteration ``M`` pixel-space noise vectors ``eps_pix (M, d)`` drawn exactly as IBW draws them and
shared by all K components (common random numbers); coefficients ``eps = T eps_pix`` (again
N(0, I)) and ``x_kn = m_k + T^T (sqrt(lambda_k) * eps_n)``.  With equal band variances this is
IBW's sample ``m_k + sqrt(v) eps_pix``.  Oracle calls per iteration: ``A K M``.
"""

from __future__ import annotations

import time

import numpy as np
import torch

__all__ = ["FISHER_ITERATIONS", "mixture_score_coef", "stein_terms", "retract", "fit_fisher"]

# Total joint-Fisher iterations run in this process; a standalone sampler reads it before and after
# generation to certify that no online fitting ran.
FISHER_ITERATIONS = [0]


def mixture_score_coef(Tx, Tm, lam, basis):
    """``T grad log q`` at samples with coefficients ``Tx`` (A, N, d) for A mixtures with component
    coefficient means ``Tm`` (A, K, d), band variances ``lam`` (A, K, B), equal weights.

    Returns ``(score (A, N, d), resp (A, N, K) float64)``.  Component log densities are summed over
    all d coordinates (in float64) before the softmax over components."""
    A, N, d = Tx.shape
    K = Tm.shape[1]
    lam64 = lam.double()
    logdet = (basis.n_b.double()[None, None] * torch.log(lam64)).sum(-1)                  # (A, K)
    logn = torch.empty(A, N, K, dtype=torch.float64, device=Tx.device)
    for k in range(K):
        dev = Tx - Tm[:, k, None]
        bs = basis.band_sum((dev * dev).double().reshape(A * N, d)).reshape(A, N, -1)     # (A, N, B)
        logn[..., k] = -0.5 * (logdet[:, k, None] + (bs / lam64[:, k, None, :]).sum(-1))
    resp = torch.softmax(logn, -1)
    score = torch.zeros_like(Tx)
    for k in range(K):
        prec = basis.expand((1.0 / lam64[:, k]).to(Tx.dtype))                             # (A, d)
        score -= resp[..., k].to(Tx.dtype)[..., None] * (Tx - Tm[:, k, None]) * prec[:, None, :]
    return score, resp


def stein_terms(v, eps, sd, basis):
    """Monte-Carlo ``T g_k`` and ``hbar_kb`` from ``v`` = T v at the samples (A, K, M, d), the
    coefficient noise ``eps`` (A, M, d) and per-coefficient standard deviations ``sd`` (A, K, d):
    ``w = T(x - m_k) / lambda = eps / sd``.  Returns ``(g (A, K, d), hbar (A, K, B))``."""
    A, K, M, d = v.shape
    g = v.mean(2)
    hdiag = (v * (eps[:, None] / sd[:, :, None])).mean(2)                                 # (A, K, d)
    hbar = basis.band_sum(hdiag.double().reshape(A * K, d)).reshape(A, K, -1) / basis.n_b.double()
    return g, hbar


def retract(means, lam, g, hbar, step, basis, logstep_clip=1.0, frozen_mean=False):
    """One first-order step (module docstring).  ``means`` (A, K, d) pixel space, ``lam`` (A, K, B),
    ``g`` = T g (A, K, d), ``hbar`` (A, K, B).  Returns ``(means+, lam+, clipped (A, K, B) bool)``."""
    expo = -float(step) * lam.double() * hbar.double()
    c = float(logstep_clip)
    clipped = expo.abs() > c
    lam_new = (lam.double() * torch.exp(expo.clamp(-c, c))).to(lam.dtype)
    if frozen_mean:
        return means, lam_new, clipped
    A, K, d = means.shape
    pre = basis.expand(lam_new.to(means.dtype))                                           # (A, K, d)
    means_new = means - float(step) * basis.inv((pre * g).reshape(A * K, d)).reshape(A, K, d)
    return means_new, lam_new, clipped


def fit_fisher(score_fn, basis, init_means, init_lam, seeds, *, n_iterations, step, n_grad_samples=4,
               snapshot_at=(), logstep_clip=1.0, diag_every=25, frozen_mean=False, device="cuda",
               dtype=torch.float32):
    """Run the fixed-weight joint-Fisher flow on ``A`` independent targets in lockstep.

    ``score_fn(x (A K M, d), anchor (A K M,)) -> (A K M, d)`` in pixel space; ``init_means``
    (A, K, d); ``init_lam`` (A, K, B); ``seeds`` one per anchor (same streams as IBW's).
    An anchor whose iterate turns non-finite or non-positive is frozen at its last valid state and
    flagged.  Returns ``means``, ``lam``, ``snapshots`` {it: (means, lam)}, per-iteration
    ``grad_norms`` (n_it, A) = ||g||_F over components, ``clip_frac`` (n_it, A) = fraction of the
    K B band steps that hit the clip, ``stopped_early``, ``runtime_s`` and ``diagnostics``
    (every ``diag_every`` iterations: lam, mean drift ||dm||_F / sqrt(K d mean lam) and max |d log lam|).
    """
    device = torch.device(device)
    means = torch.as_tensor(init_means, dtype=dtype, device=device).clone()
    lam = torch.as_tensor(init_lam, dtype=torch.float64, device=device).clone()
    A, K, d = means.shape
    M = int(n_grad_samples)
    gens = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]
    anchor_idx = torch.arange(A, device=device).repeat_interleave(K * M)
    active = torch.ones(A, dtype=torch.bool, device=device)
    stopped = [None] * A
    grad_norms = np.full((n_iterations, A), np.nan)
    clip_frac = np.full((n_iterations, A), np.nan)
    snapshot_at = {int(v) for v in snapshot_at}
    snapshots = {}
    diag_every = int(diag_every)
    diag = dict(iterations=[0], lam=[lam.cpu().numpy()], mean_drift=[np.full(A, np.nan)],
                logvar_drift=[np.full(A, np.nan)]) if diag_every > 0 else None
    last_means, last_lam = means.clone(), lam.clone()
    t0 = time.perf_counter()

    for it in range(n_iterations):
        FISHER_ITERATIONS[0] += 1
        eps_pix = torch.stack([torch.randn((M, d), device=device, dtype=dtype, generator=g)
                               for g in gens])                                            # (A, M, d)
        eps = basis.fwd(eps_pix.reshape(A * M, d)).reshape(A, M, d)
        sd = basis.expand(lam.sqrt().to(dtype))                                           # (A, K, d)
        y = sd[:, :, None] * eps[:, None]                                                 # (A, K, M, d)
        x = means[:, :, None] + basis.inv(y.reshape(-1, d)).reshape(A, K, M, d)
        Tm = basis.fwd(means.reshape(A * K, d)).reshape(A, K, d)
        Tx = Tm[:, :, None] + y
        sq, _ = mixture_score_coef(Tx.reshape(A, K * M, d), Tm, lam, basis)
        del Tx
        b = score_fn(x.reshape(A * K * M, d), anchor_idx)
        del x
        v = sq.reshape(A, K, M, d) - basis.fwd(b).reshape(A, K, M, d)
        del sq, b
        g, hbar = stein_terms(v, eps, sd, basis)
        del v
        grad_norms[it] = g.reshape(A, -1).norm(dim=1).double().cpu().numpy()
        new_means, new_lam, clipped = retract(means, lam, g, hbar, step, basis, logstep_clip, frozen_mean)
        clip_frac[it] = clipped.reshape(A, -1).double().mean(1).cpu().numpy()
        ok = (torch.isfinite(new_means).reshape(A, -1).all(1) & torch.isfinite(new_lam).reshape(A, -1).all(1)
              & (new_lam > 0).reshape(A, -1).all(1))
        for a in torch.nonzero(active & ~ok).flatten().tolist():
            stopped[a] = f"non-finite or non-positive iterate at iteration {it}"
        active = active & ok
        means = torch.where(active[:, None, None], new_means, means)
        lam = torch.where(active[:, None, None], new_lam, lam)
        if (it + 1) in snapshot_at:
            snapshots[it + 1] = (means.clone(), lam.clone())
        if diag is not None and (it + 1) % diag_every == 0:
            scale = (K * d * lam.mean((1, 2))).sqrt().to(dtype)
            diag["iterations"].append(it + 1)
            diag["lam"].append(lam.cpu().numpy())
            diag["mean_drift"].append(((means - last_means).reshape(A, -1).norm(dim=1) / scale)
                                      .double().cpu().numpy())
            diag["logvar_drift"].append((torch.log(lam) - torch.log(last_lam)).abs().reshape(A, -1)
                                        .max(1).values.cpu().numpy())
            last_means, last_lam = means.clone(), lam.clone()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    out = dict(means=means, lam=lam, snapshots=snapshots, grad_norms=grad_norms, clip_frac=clip_frac,
               stopped_early=stopped, runtime_s=time.perf_counter() - t0,
               settings=dict(method=f"joint_fisher_{basis.kind}", step=float(step), n_grad_samples=M,
                             n_components=K, dim=d, B=int(basis.B), n_iterations=int(n_iterations),
                             logstep_clip=float(logstep_clip), frozen_mean=bool(frozen_mean),
                             weights="fixed 1/K", splitting="variance first", dtype=str(dtype)))
    if diag is not None:
        out["diagnostics"] = {k: np.asarray(v) for k, v in diag.items()}
    return out
