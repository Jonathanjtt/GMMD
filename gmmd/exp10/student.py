"""K=1 DCT sufficient-statistic objectives and the late-chain sampler."""

from __future__ import annotations

import torch

from gmmd.exp6.sampler import dct_draw


def gaussian_stats_kl(target_mean, target_lam, pred_mean, pred_loglam, basis):
    """KL(N(target) || N(pred)) per pixel from K=1 DCT sufficient statistics.

    This equals the empirical 64-endpoint NLL minus its parameter-independent optimum.
    Shapes: means (B,d), variances/log-variances (B,bands).
    """
    d = int(basis.d)
    dev = basis.fwd((pred_mean - target_mean).reshape(len(target_mean), d))
    mean_band = basis.band_sum(dev.double().square())
    target_lam = target_lam.double()
    pred_loglam = pred_loglam.double()
    ratio = target_lam * torch.exp(-pred_loglam)
    cov = basis.n_b.double()[None] * (pred_loglam - torch.log(target_lam) + ratio - 1.0)
    mean = mean_band * torch.exp(-pred_loglam)
    return 0.5 * (cov + mean).sum(1) / d


def standardized_mean_loss(target_mean, target_lam, pred_mean, basis):
    """Mean-only Gaussian KL using the target band variances as the metric."""
    d = int(basis.d)
    dev = basis.fwd((pred_mean - target_mean).reshape(len(target_mean), d))
    return 0.5 * (basis.band_sum(dev.double().square()) / target_lam.double()).sum(1) / d


@torch.inference_mode()
def draw_k1(net, basis, x, j, generator):
    """One conditional K=1 DCT Gaussian draw for a batch."""
    _, means, loglam = net(x, j)
    eps = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return dct_draw(means[:, 0], loglam[:, 0], eps, basis), means[:, 0], loglam[:, 0]
