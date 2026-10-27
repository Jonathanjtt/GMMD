"""The fixed orthonormal basis and band partition of exp6, and exact band-diagonal Gaussian densities.

Covariance family of one component (``d = C H W``):

    Sigma = T^T diag(lambda_{b(i)}) T,      lambda_b > 0,

with ``T`` the orthonormal 2-D DCT-II applied to every channel separately (``D_H X D_W^T`` per
channel; block-diagonal over channels, no colour mixing) and ``b(i)`` a fixed, disjoint and
exhaustive assignment of the ``d`` coefficients to ``B`` bands.

Band map (the development screen's, ``outputs/exp6_dct_fisher/dev_screen/``): coefficient
``(c, k_y, k_x)`` has radial frequency index ``r = sqrt(k_y^2 + k_x^2)``; with ``r_max =
sqrt((H-1)^2 + (W-1)^2)`` and ``R`` radial bands,

    b = c R + min(floor(R r / r_max), R - 1).

At 3 x 256 x 256 with R = 48 this is B = 144 groups.  The DC coefficient ``(0, 0)`` of each channel
lies in band ``c R``, together with every coefficient of radius < ``r_max / R`` (about 7.51); it is
not a band of its own.  :meth:`DCTBasis.describe` records the counts and a hash of the map.

The isotropic family is the same code with :class:`IdentityBasis` (``T = I``, one band).

Precision: the transforms are matrix products.  Under TF32 a 256-point product carries ~1e-3
relative error -- the size of the per-dimension likelihood differences exp6 measures -- so every
transform here runs with TF32 disabled (strict fp32 for fp32 inputs; fp64 inputs stay fp64).
"""

from __future__ import annotations

import contextlib
import hashlib
import math

import numpy as np
import torch

__all__ = ["strict_fp32", "dct_matrix", "radial_band_map", "DCTBasis", "IdentityBasis",
           "gauss_logpdf_coef", "mixture_logpdf", "sample_mixture"]

LOG2PI = math.log(2.0 * math.pi)


@contextlib.contextmanager
def strict_fp32():
    """TF32 off for the block (matmul and cuDNN), then restore the caller's setting."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def dct_matrix(n, dtype=torch.float64, device="cpu"):
    """Orthonormal DCT-II matrix ``D`` (n x n): ``D[k, i] = a_k cos(pi (2 i + 1) k / (2 n))`` with
    ``a_0 = sqrt(1/n)``, ``a_k = sqrt(2/n)`` -- the matrix of ``scipy.fft.dct(..., norm='ortho')``."""
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    D = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n)) * np.sqrt(2.0 / n)
    D[0] /= np.sqrt(2.0)
    return torch.as_tensor(D, dtype=dtype, device=device)


def radial_band_map(image_shape, n_radial):
    """``(C, H, W)`` int64 array of band indices (see the module docstring)."""
    C, H, W = (int(v) for v in image_shape)
    ky = np.arange(H, dtype=np.float64)[:, None]
    kx = np.arange(W, dtype=np.float64)[None, :]
    r = np.sqrt(ky ** 2 + kx ** 2)
    r_max = float(np.sqrt((H - 1) ** 2 + (W - 1) ** 2)) or 1.0
    radial = np.minimum(np.floor(n_radial * r / r_max).astype(np.int64), n_radial - 1)
    return np.stack([c * n_radial + radial for c in range(C)])


class _Basis:
    """Shared band bookkeeping. ``band`` (d,) long, ``n_b`` (B,) counts, ``B`` bands."""

    def _set_bands(self, band_np, device, dtype):
        self.band_np = np.asarray(band_np, dtype=np.int64).reshape(-1)
        self.d = self.band_np.size
        counts = np.bincount(self.band_np, minlength=int(self.band_np.max()) + 1)
        if (counts == 0).any():
            raise ValueError(f"empty bands: {np.flatnonzero(counts == 0).tolist()}")
        self.B = counts.size
        self.n_b_np = counts
        self.device, self.dtype = torch.device(device), dtype
        self.band = torch.as_tensor(self.band_np, device=self.device)
        self.n_b = torch.as_tensor(counts, dtype=dtype, device=self.device)

    def band_sum(self, v):
        """``(N, d) -> (N, B)``: sum over the coefficients of each band."""
        v = v.reshape(-1, self.d)
        return v.new_zeros(v.shape[0], self.B).index_add_(1, self.band, v)

    def band_mean(self, v):
        return self.band_sum(v) / self.n_b.to(v.dtype)

    def expand(self, lam):
        """``(..., B) -> (..., d)``: each coefficient gets its band's value."""
        return lam[..., self.band]

    def map_hash(self):
        h = hashlib.sha256()
        h.update(type(self).__name__.encode())
        h.update(np.asarray(self.shape_for_hash(), np.int64).tobytes())
        h.update(self.band_np.astype(np.int64).tobytes())
        return h.hexdigest()


class DCTBasis(_Basis):
    """Orthonormal per-channel 2-D DCT-II with the radial band map.  Vectors are flat ``(N, d)``."""

    kind = "dct"

    def __init__(self, image_shape, n_radial=48, device="cpu", dtype=torch.float32):
        self.image_shape = tuple(int(v) for v in image_shape)
        self.n_radial = int(n_radial)
        C, H, W = self.image_shape
        self.DH = dct_matrix(H, dtype, device)
        self.DW = dct_matrix(W, dtype, device)
        self._set_bands(radial_band_map(self.image_shape, self.n_radial), device, dtype)

    def shape_for_hash(self):
        return (*self.image_shape, self.n_radial)

    def to(self, device=None, dtype=None):
        return DCTBasis(self.image_shape, self.n_radial, device or self.device, dtype or self.dtype)

    def _apply(self, x, left, right):
        shape = x.shape
        C, H, W = self.image_shape
        xi = x.reshape(-1, C, H, W)
        L, R = left.to(xi.dtype), right.to(xi.dtype)
        with strict_fp32():
            y = torch.matmul(torch.matmul(L, xi), R)
        return y.reshape(shape)

    def fwd(self, x):
        """Coefficients ``T x``: ``D_H X D_W^T`` per channel."""
        return self._apply(x, self.DH, self.DW.T)

    def inv(self, y):
        """``T^T y``: ``D_H^T Y D_W`` per channel (exact inverse: ``T`` is orthonormal)."""
        return self._apply(y, self.DH.T, self.DW)

    def describe(self):
        C, H, W = self.image_shape
        return dict(kind="dct", transform="orthonormal 2-D DCT-II per channel (D_H X D_W^T)",
                    image_shape=list(self.image_shape), n_radial=self.n_radial, B=int(self.B),
                    d=int(self.d), n_b=self.n_b_np.tolist(),
                    dc_band=[int(c * self.n_radial) for c in range(C)],
                    band_rule="b = c R + min(floor(R sqrt(ky^2 + kx^2) / sqrt((H-1)^2 + (W-1)^2)), R - 1)",
                    map_sha256=self.map_hash())


class IdentityBasis(_Basis):
    """``T = I`` with a single band: the isotropic family ``Sigma = a I``."""

    kind = "iso"

    def __init__(self, image_shape, device="cpu", dtype=torch.float32):
        self.image_shape = tuple(int(v) for v in image_shape)
        self._set_bands(np.zeros(int(np.prod(self.image_shape)), np.int64), device, dtype)

    def shape_for_hash(self):
        return self.image_shape

    def band_sum(self, v):
        """One band: a plain row sum (``index_add_`` into a single column serialises on the GPU's
        atomics; measured 1.84 vs 1.46 s per fitting iteration)."""
        return v.reshape(-1, self.d).sum(1, keepdim=True)

    def to(self, device=None, dtype=None):
        return IdentityBasis(self.image_shape, device or self.device, dtype or self.dtype)

    def fwd(self, x):
        return x

    def inv(self, y):
        return y

    def describe(self):
        return dict(kind="iso", transform="identity", image_shape=list(self.image_shape), B=1,
                    d=int(self.d), n_b=[int(self.d)], map_sha256=self.map_hash())


# ======================================================================================
# densities and sampling
# ======================================================================================
def gauss_logpdf_coef(dev, lam, basis):
    """``log N(x; m, T^T diag(lam) T)`` from the coefficients ``dev = T (x - m)``: ``(N, d)``,
    ``lam`` (B,) -> (N,).  ``-1/2 [d log 2 pi + sum_b n_b log lam_b + sum_i dev_i^2 / lam_b(i)]``;
    the band sums are formed first, so no ``(N, d)`` precision vector is materialised."""
    lam = lam.to(dev.dtype)
    quad = basis.band_sum(dev * dev) @ (1.0 / lam)
    logdet = (basis.n_b.to(dev.dtype) * torch.log(lam)).sum()
    return -0.5 * (basis.d * LOG2PI + logdet + quad)


def mixture_logpdf(x, means, lam, basis, log_weights=None, dtype=torch.float64):
    """``log q(x)`` of a band-diagonal mixture: ``x`` (N, d), ``means`` (K, d), ``lam`` (K, B) ->
    (N,).  Each component's density is summed over all d coordinates before the log-sum-exp; the
    sample's transform is computed once and shared by every component."""
    x = x.to(dtype)
    K = means.shape[0]
    Tx = basis.fwd(x)
    Tm = basis.fwd(means.to(dtype))
    lw = (torch.full((K,), -math.log(K), dtype=dtype, device=x.device) if log_weights is None
          else torch.as_tensor(log_weights, dtype=dtype, device=x.device))
    comps = torch.stack([gauss_logpdf_coef(Tx - Tm[k], lam[k].to(dtype), basis) for k in range(K)], -1)
    return torch.logsumexp(lw[None] + comps, -1)


def sample_mixture(means, lam, n, generator, basis, weights=None):
    """``n`` ancestral draws: ``k ~ Cat(pi)``, ``eps ~ N(0, I)`` drawn in PIXEL space and mapped to
    coefficients (``T eps`` is again standard normal), ``x = m_k + T^T (sqrt(lam_k) * T eps)``.
    Drawing the noise in pixel space makes draws of an isotropic and a band-diagonal mixture with
    the same generator share their noise (paired comparisons).  Returns ``(x (n, d), k (n,))``."""
    m = torch.as_tensor(means)
    K, d = m.shape
    p = (torch.full((K,), 1.0 / K, device=m.device) if weights is None
         else torch.as_tensor(weights, device=m.device, dtype=torch.float32))
    k = torch.multinomial(p, n, replacement=True, generator=generator)
    eps = torch.randn((n, d), device=m.device, dtype=m.dtype, generator=generator)
    sd = basis.expand(torch.as_tensor(lam, device=m.device).to(m.dtype).sqrt())        # (K, d)
    return m[k] + basis.inv(sd[k] * basis.fwd(eps)), k
