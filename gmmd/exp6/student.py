"""exp6 student: exp5's conditional mixture network with band-diagonal DCT components and FIXED
mixture weights.

    q_phi(z | x, j) = (1/K) sum_k N(z; mu_k, T^T diag(lambda_k,b(i)) T)
    mu_k            = x + g_j h_k                         (exp5's mean head, unchanged)
    log lambda_kb   = log lambda_ref,j,b + 6 tanh(delta_kb / 6)

``delta`` (K x B per input) comes from exp5's compact pooled head (4 x 4 bottleneck features +
interval embedding), whose last layer is widened from 2K to K B outputs and zero-initialised, so
every band variance starts at its reference value ``lambda_ref,j,b`` (median over the training
targets).  The variances are therefore global over space but CONDITIONED ON THE INPUT.  The weights
are fixed at 1/K in fitting, training and sampling (``logits`` are returned as zeros for interface
compatibility with exp5's sampler bookkeeping).

Likelihood: exact, in standardised coefficient coordinates ``u = T(z - x) / sqrt(lambda_ref,b(i))``
(a per-band constant shift of the log density: ``log q_u(u) = log q_z(z) + 1/2 sum_b n_b log
lambda_ref,b``), with each component's density summed over all d coordinates before the
log-sum-exp (:func:`dct_standardized_nll`, tested against :func:`gmmd.exp6.dct.mixture_logpdf`).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from gmmd.exp5.student import LOGV_BOUND, MixtureStudent
from gmmd.exp6.dct import LOG2PI

__all__ = ["DCTMixtureStudent", "dct_standardized_nll"]


class DCTMixtureStudent(MixtureStudent):
    """``(x, j) -> (logits = 0 (B, K), means (B, K, C, H, W), log_lambda (B, K, n_bands))``.

    ``intervals``: dicts with ``sigma_start``, ``mean_gap`` and ``log_lamref`` (list of n_bands)."""

    def __init__(self, config_name, intervals, n_components=8, head_width=512, embed_dim=64, n_bands=144,
                 learn_weights=False):
        ivs = [dict(iv, log_vref=float(sum(iv["log_lamref"]) / len(iv["log_lamref"]))) for iv in intervals]
        super().__init__(config_name, ivs, n_components=n_components, head_width=head_width, embed_dim=embed_dim)
        self.n_bands = int(n_bands)
        if any(len(iv["log_lamref"]) != self.n_bands for iv in intervals):
            raise ValueError("every interval needs n_bands reference log variances")
        last = nn.Linear(head_width, self.K * self.n_bands)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.head[-1] = last
        self.learn_weights = bool(learn_weights)
        if self.learn_weights:              # ablation: learned global weights (zero-init -> uniform at the start)
            self.head_logits = nn.Linear(head_width, self.K)
            nn.init.zeros_(self.head_logits.weight)
            nn.init.zeros_(self.head_logits.bias)
        self.register_buffer("log_lamref", torch.tensor([iv["log_lamref"] for iv in intervals],
                                                        dtype=torch.float32))                  # (nI, n_bands)
        self.intervals = [dict(iv) for iv in ivs]

    def arch(self):
        return dict(super().arch(), n_bands=self.n_bands, family="dct", learn_weights=self.learn_weights)

    @classmethod
    def from_arch(cls, arch):
        return cls(arch["config_name"], arch["intervals"], n_components=arch["n_components"],
                   head_width=arch["head_width"], embed_dim=arch["embed_dim"], n_bands=arch["n_bands"],
                   learn_weights=arch.get("learn_weights", False))

    def forward(self, x, j):
        B = x.shape[0]
        j = torch.as_tensor(j, device=x.device).long().reshape(-1)
        if j.numel() == 1:
            j = j.expand(B)
        self.n_calls += 1
        self.n_forward += B
        h = self.net(x, self.sigma_start[j])                                    # (B, 3K, H, W)
        feat = self._feat.float().mean((2, 3))
        self._feat = None
        hidden = self.head[:-1](torch.cat([feat, self.embed(j)], 1))
        delta = self.head[-1](hidden).float().view(B, self.K, self.n_bands)
        means = x[:, None] + self.mean_gap[j].view(B, 1, 1, 1, 1) * h.float().view(B, self.K, *self.image_shape)
        loglam = self.log_lamref[j][:, None, :] + LOGV_BOUND * torch.tanh(delta / LOGV_BOUND)
        logits = (self.head_logits(hidden).float() if self.learn_weights
                  else torch.zeros((B, self.K), device=x.device))
        return logits, means, loglam


def dct_standardized_nll(z, x, means, loglam, log_lamref, basis, logits=None):
    """Per-dimension ``-log q(z | x)`` in standardised coefficient coordinates; weights 1/K, or
    ``softmax(logits)`` (Bt, K) when given.

    ``z`` (Bt, M, d) targets, ``x`` (Bt, d) start states, ``means`` (Bt, K, d), ``loglam``
    (Bt, K, n_bands), ``log_lamref`` (Bt, n_bands) -> (Bt, M).  Equals
    ``-(log q_z(z) + 1/2 sum_b n_b log_lamref_b) / d`` (tested)."""
    Bt, M, d = z.shape
    K = means.shape[1]
    s = basis.expand(torch.exp(0.5 * log_lamref).to(z.dtype))                              # (Bt, d)
    u = basis.fwd((z - x[:, None]).reshape(Bt * M, d)).reshape(Bt, M, d) / s[:, None]
    mu = basis.fwd((means - x[:, None]).reshape(Bt * K, d)).reshape(Bt, K, d) / s[:, None]
    loglam_std = (loglam - log_lamref[:, None]).to(z.dtype)                                 # (Bt, K, n_bands)
    n_b = basis.n_b.to(z.dtype)
    logdet = (n_b * loglam_std).sum(-1)                                                     # (Bt, K)
    comps = []
    for k in range(K):
        dev = u - mu[:, k:k + 1]
        bs = basis.band_sum((dev * dev).reshape(Bt * M, d)).reshape(Bt, M, -1)
        quad = (bs * torch.exp(-loglam_std[:, k, None, :])).sum(-1)
        comps.append(-0.5 * (d * LOG2PI + logdet[:, k, None] + quad))
    lw = (torch.full((Bt, K), -math.log(K), dtype=z.dtype, device=z.device) if logits is None
          else torch.log_softmax(logits.to(z.dtype), -1))
    lq = torch.logsumexp(torch.stack(comps, -1) + lw[:, None, :], -1)
    return -lq / d
