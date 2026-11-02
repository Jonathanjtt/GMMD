"""exp6 mathematical checks (CPU, float64) -- Stage 0 items 1-5 of outputs/exp6_dct_fisher/PROMPT.md.

Every check compares the implementation with something built independently of it:

* the DCT against ``scipy.fft.dctn(norm='ortho')`` and a dense Kronecker-product matrix built from
  ``scipy.fft.dct``; densities against ``scipy.stats.multivariate_normal`` with dense covariances;
  sampling covariance against the dense covariance;
* the band-variance velocity against an explicitly solved dense joint-Fisher projection;
* the mean / band gradients (with the FULL mixture score) against finite differences of the
  marginal reverse KL computed by Gauss-Hermite quadrature on a 4-dimensional problem;
* the K = 1 representable-spectrum flow against its analytic solution (first-order convergence
  under step refinement), the non-representable stationary point against n_b / sum_b A_ii;
* the Monte-Carlo Stein estimator against the analytic curvature (bias and 1/sqrt(M) spread).
"""

import itertools
import math

import numpy as np
import pytest
import scipy.fft
import scipy.stats
import torch

from gmmd.exp6 import dct as DC
from gmmd.exp6 import fisher as FI

F64 = torch.float64


@pytest.fixture(autouse=True)
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(F64)
    yield
    torch.set_default_dtype(old)


def dense_T_scipy(shape):
    """Dense orthonormal per-channel 2-D DCT-II (d x d) from scipy.fft.dct -- independent of
    gmmd.exp6.dct.dct_matrix."""
    C, H, W = shape
    DH = scipy.fft.dct(np.eye(H), norm="ortho", axis=0)
    DW = scipy.fft.dct(np.eye(W), norm="ortho", axis=0)
    blk = np.kron(DH, DW)                                      # vec(D_H X D_W^T) row-major
    return np.kron(np.eye(C), blk)


def dense_sigma(T, band, lam):
    return T.T @ np.diag(lam[band]) @ T


# ======================================================================================
# item 1 / 5: transform, bands, densities, sampling
# ======================================================================================
def test_dct_matches_scipy_and_inverts():
    rng = np.random.default_rng(0)
    for shape in [(3, 4, 5), (2, 8, 8), (3, 256, 256)]:
        n = 2 if shape[1] < 256 else 1
        x = rng.standard_normal((n, *shape))
        B = DC.DCTBasis(shape, n_radial=min(4, shape[1]), dtype=F64)
        y = B.fwd(torch.as_tensor(x).reshape(n, -1)).reshape(n, *shape).numpy()
        ref = scipy.fft.dctn(x, axes=(2, 3), norm="ortho")
        assert np.abs(y - ref).max() < 1e-11 * max(1.0, np.abs(ref).max())
        back = B.inv(torch.as_tensor(y).reshape(n, -1)).reshape(n, *shape).numpy()
        assert np.abs(back - x).max() < 1e-11


def test_dct_dense_orthonormal_and_ordering():
    shape = (3, 4, 5)                                           # H != W catches an axis swap
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    d = int(np.prod(shape))
    T = B.fwd(torch.eye(d)).numpy().T                           # columns = T e_i -> T
    assert np.abs(T @ T.T - np.eye(d)).max() < 1e-12
    assert np.abs(T - dense_T_scipy(shape)).max() < 1e-12      # frequency and channel ordering


def test_band_map_spec_256():
    B = DC.DCTBasis((3, 256, 256), n_radial=48, dtype=F64)
    assert B.B == 144 and B.d == 3 * 256 * 256
    assert B.n_b_np.sum() == B.d and (B.n_b_np > 0).all()
    per = B.n_b_np.reshape(3, 48)
    assert (per == per[0]).all()                                # identical map in every channel
    band = B.band_np.reshape(3, 256, 256)
    assert [int(band[c, 0, 0]) for c in range(3)] == [0, 48, 96]    # DC in band c R
    # the development screen's definition (dev_screen/spectral_screen_2026-10-27.py)
    fy, fx = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    rad = np.sqrt(fy ** 2 + fx ** 2)
    screen = np.minimum((rad / rad.max() * 48).astype(int), 47)
    assert all((band[c] - 48 * c == screen).all() for c in range(3))
    # brute force on a small shape
    small = DC.DCTBasis((2, 5, 7), n_radial=4, dtype=F64).band_np.reshape(2, 5, 7)
    rmax = math.sqrt(4 ** 2 + 6 ** 2)
    for c, ky, kx in itertools.product(range(2), range(5), range(7)):
        assert small[c, ky, kx] == c * 4 + min(int(4 * math.sqrt(ky ** 2 + kx ** 2) / rmax), 3)


def test_logdet_and_mixture_density_vs_scipy():
    rng = np.random.default_rng(1)
    shape = (2, 3, 3)
    B = DC.DCTBasis(shape, n_radial=2, dtype=F64)
    d, K = B.d, 3
    T = dense_T_scipy(shape)
    lam = np.exp(rng.normal(size=(K, B.B)))
    means = rng.normal(size=(K, d))
    x = rng.normal(size=(50, d)) * 1.5
    comps = []
    for k in range(K):
        S = dense_sigma(T, B.band_np, lam[k])
        sign, logdet = np.linalg.slogdet(S)
        assert sign > 0 and abs(logdet - (B.n_b_np * np.log(lam[k])).sum()) < 1e-10
        comps.append(scipy.stats.multivariate_normal(means[k], S).logpdf(x))
    ref = scipy.special.logsumexp(np.stack(comps, -1) - np.log(K), -1)
    got = DC.mixture_logpdf(torch.as_tensor(x), torch.as_tensor(means), torch.as_tensor(lam), B).numpy()
    assert np.abs(got - ref).max() < 1e-9


def test_sampling_covariance_dense():
    shape = (1, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    T = dense_T_scipy(shape)
    lam = torch.tensor([[4.0, 0.5, 0.05]])
    m = torch.linspace(-1, 1, B.d)[None]
    g = torch.Generator().manual_seed(0)
    n = 400_000
    x, k = DC.sample_mixture(m, lam, n, g, B)
    S = dense_sigma(T, B.band_np, lam[0].numpy())
    emp = np.cov(x.numpy().T)
    assert np.abs(emp - S).max() < 6 * np.sqrt(2.0 / n) * np.abs(S).max()
    assert np.abs(x.numpy().mean(0) - m[0].numpy()).max() < 6 * np.sqrt(4.0 / n)


# ======================================================================================
# item 2: dense joint-Fisher projection; mixture-score interaction
# ======================================================================================
def test_band_velocity_is_dense_fisher_projection():
    rng = np.random.default_rng(2)
    shape = (2, 3, 3)
    B = DC.DCTBasis(shape, n_radial=2, dtype=F64)
    d = B.d
    T = dense_T_scipy(shape)
    lam = np.exp(rng.normal(size=B.B))
    Hs = rng.normal(size=(d, d))
    H = 0.5 * (Hs + Hs.T)
    P = T.T @ np.diag(1.0 / lam[B.band_np]) @ T
    E = [T.T @ np.diag((B.band_np == b).astype(float)) @ T for b in range(B.B)]
    G = np.array([[0.5 * np.trace(P @ Eb @ P @ Ec) for Ec in E] for Eb in E])
    r = np.array([-0.5 * np.trace(H @ Eb) for Eb in E])
    eta_dense = np.linalg.solve(G, r)
    hdiag = np.diag(T @ H @ T.T)
    hbar = np.bincount(B.band_np, hdiag) / B.n_b_np
    eta = -lam ** 2 * hbar
    assert np.abs(eta - eta_dense).max() < 1e-10 * max(1.0, np.abs(eta_dense).max())
    # the band-size normalisation matters: the band SUM is not the projection
    assert np.abs(-lam ** 2 * np.bincount(B.band_np, hdiag) - eta_dense).max() > 1e-3
    # projection property: the residual -Sigma H Sigma - A* is Fisher-orthogonal to every E_b
    Sig = np.linalg.inv(P)
    A = sum(e * Eb for e, Eb in zip(eta, E))
    resid = -Sig @ H @ Sig - A
    assert max(abs(0.5 * np.trace(P @ resid @ P @ Eb)) for Eb in E) < 1e-9
    # the retraction's first-order velocity is the projection
    for h in (1e-6,):
        _, lam_new, _ = FI.retract(torch.zeros(1, 1, d), torch.as_tensor(lam)[None, None],
                                   torch.zeros(1, 1, d), torch.as_tensor(hbar)[None, None], h, B,
                                   logstep_clip=50.0, frozen_mean=True)
        assert np.abs((lam_new[0, 0].numpy() - lam) / h - eta).max() < 1e-4 * np.abs(eta).max()


def _gh_nodes(dim, n):
    z, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / np.sqrt(2 * np.pi)
    Z = np.array(list(itertools.product(z, repeat=dim)))
    W = np.prod(np.array(list(itertools.product(w, repeat=dim))), 1)
    return Z, W


class _GaussMix:
    """Analytic target: a two-component Gaussian mixture with dense covariances."""

    def __init__(self, rng, d):
        self.w = np.array([0.35, 0.65])
        self.mu = rng.normal(size=(2, d)) * 1.2
        self.S = []
        for _ in range(2):
            Q = rng.normal(size=(d, d))
            self.S.append(Q @ Q.T / d + 0.4 * np.eye(d))
        self.P = [np.linalg.inv(S) for S in self.S]

    def logp(self, x):
        c = [scipy.stats.multivariate_normal(m, S).logpdf(x) for m, S in zip(self.mu, self.S)]
        return scipy.special.logsumexp(np.stack(c, -1) + np.log(self.w), -1)

    def score(self, x):
        c = np.stack([scipy.stats.multivariate_normal(m, S).logpdf(x) for m, S in zip(self.mu, self.S)], -1)
        r = np.exp(c + np.log(self.w) - scipy.special.logsumexp(c + np.log(self.w), -1, keepdims=True))
        return sum(-r[:, j, None] * ((x - self.mu[j]) @ self.P[j]) for j in range(2))


def _kl_and_terms(B, means, lam, tgt, Z, W, use_mixture_score=True):
    """Quadrature value of L(q) = KL(q || p) up to the target's normaliser, and the code's g_k, hbar_k
    (Stein form) evaluated with exact quadrature instead of Monte Carlo."""
    K, d = means.shape
    L = 0.0
    g_all, hb_all = [], []
    Tm = B.fwd(torch.as_tensor(means))
    for k in range(K):
        eps = torch.as_tensor(Z)                                      # coefficient-space nodes
        sd = B.expand(torch.as_tensor(lam[k]).sqrt())
        x = means[k] + B.inv(sd * eps).numpy()
        logq = DC.mixture_logpdf(torch.as_tensor(x), torch.as_tensor(means), torch.as_tensor(lam), B).numpy()
        L += (1.0 / K) * np.sum(W * (logq - tgt.logp(x)))
        Tx = B.fwd(torch.as_tensor(x))
        if use_mixture_score:
            sq, _ = FI.mixture_score_coef(Tx[None], Tm[None], torch.as_tensor(lam)[None], B)
            sq = sq[0]
        else:                                                         # WRONG on purpose: component score
            sq = -(Tx - Tm[k]) / B.expand(torch.as_tensor(lam[k]))
        v = sq - B.fwd(torch.as_tensor(tgt.score(x)))
        wt = torch.as_tensor(W)[:, None]
        g = (wt * v).sum(0)
        hdiag = (wt * v * (eps / sd)).sum(0)
        g_all.append(g.numpy())
        hb_all.append((B.band_sum(hdiag[None])[0] / B.n_b).numpy())
    return L, np.array(g_all), np.array(hb_all)


def test_gradients_use_full_mixture_score_finite_difference():
    rng = np.random.default_rng(3)
    shape = (1, 2, 2)
    B = DC.DCTBasis(shape, n_radial=2, dtype=F64)               # bands: {DC}, {3 others}
    assert list(B.n_b_np) == [1, 3]
    d, K = B.d, 2
    tgt = _GaussMix(rng, d)
    means = rng.normal(size=(K, d)) * 0.8
    lam = np.exp(rng.normal(size=(K, B.B)) * 0.4)
    Z, W = _gh_nodes(d, 20)                                         # quadrature error ~5e-6 here
    _, g, hbar = _kl_and_terms(B, means, lam, tgt, Z, W)
    T = dense_T_scipy(shape)
    eps = 1e-5
    for k in range(K):
        for i in range(d):                                            # dL/dm_k = pi_k g_k (pixel space)
            mp, mm = means.copy(), means.copy()
            mp[k, i] += eps
            mm[k, i] -= eps
            fd = (_kl_and_terms(B, mp, lam, tgt, Z, W)[0] - _kl_and_terms(B, mm, lam, tgt, Z, W)[0]) / (2 * eps)
            gpix = T.T @ g[k]
            assert abs(fd - gpix[i] / K) < 2e-5, (k, i, fd, gpix[i] / K)
        for b in range(B.B):                                          # dL/dlam_kb = pi_k n_b hbar_kb / 2
            lp, lm = lam.copy(), lam.copy()
            lp[k, b] += eps
            lm[k, b] -= eps
            fd = (_kl_and_terms(B, means, lp, tgt, Z, W)[0] - _kl_and_terms(B, means, lm, tgt, Z, W)[0]) / (2 * eps)
            an = 0.5 * B.n_b_np[b] * hbar[k, b] / K
            assert abs(fd - an) < 2e-5, (k, b, fd, an)
    # the component score instead of the mixture score gives different (wrong) gradients
    _, g_wrong, hb_wrong = _kl_and_terms(B, means, lam, tgt, Z, W, use_mixture_score=False)
    wrong = max(np.abs(g_wrong - g).max(), np.abs(hb_wrong - hbar).max())
    assert wrong > 1e-2, wrong


# ======================================================================================
# item 3: K = 1 Gaussian targets
# ======================================================================================
def _exact_k1(B, m, lam, mu_star, A_coef):
    """Exact g (coefficients) and hbar for K = 1 and a Gaussian target with coefficient-space
    precision A_coef: T g = A (T m - T mu*), (T H T^T)_ii = A_ii - 1 / lam_b(i)."""
    Tg = A_coef @ (B.fwd(m[None])[0] - B.fwd(mu_star[None])[0])
    hdiag = torch.diagonal(A_coef) - 1.0 / B.expand(lam)
    return Tg, B.band_mean(hdiag[None])[0]


def test_k1_representable_spectrum_matches_analytic_flow():
    shape = (1, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    d = B.d
    lam_star = torch.tensor([2.0, 0.3, 0.05])
    lam0 = torch.tensor([0.5, 1.2, 0.4])
    mu_star = torch.linspace(-1, 1, d)
    m0 = torch.zeros(d)
    A_coef = torch.diag(1.0 / B.expand(lam_star))
    tau = 2.0
    inv_exact = 1 / lam_star + (1 / lam0 - 1 / lam_star) * math.exp(-tau)
    c = lam_star / lam0 - 1
    integ = tau + torch.log(1 + c * math.exp(-tau)) - torch.log(1 + c)          # int_0^tau lam/lam* ds
    e_exact = (B.fwd(m0[None])[0] - B.fwd(mu_star[None])[0]) * torch.exp(-B.expand(integ))
    errs = []
    for h in (0.04, 0.02, 0.01, 0.005):
        m, lam = m0.clone(), lam0.clone()
        for _ in range(int(round(tau / h))):
            Tg, hbar = _exact_k1(B, m, lam, mu_star, A_coef)
            mm, ll, clipped = FI.retract(m[None, None], lam[None, None], Tg[None, None], hbar[None, None],
                                         h, B, logstep_clip=50.0)
            assert not clipped.any()
            m, lam = mm[0, 0], ll[0, 0]
        e = B.fwd(m[None])[0] - B.fwd(mu_star[None])[0]
        e0 = float((B.fwd(m0[None])[0] - B.fwd(mu_star[None])[0]).abs().max())
        errs.append(max(float(((1 / lam - inv_exact) / inv_exact).abs().max()),
                        float((e - e_exact).abs().max()) / e0))
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    assert errs[-1] < 5e-3 and all(1.7 < r < 2.3 for r in ratios), (errs, ratios)       # first order


def test_k1_nonrepresentable_stationary_is_harmonic_band_projection():
    rng = np.random.default_rng(4)
    shape = (1, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    d = B.d
    Q = rng.normal(size=(d, d))
    A_coef = torch.as_tensor(Q @ Q.T / d + np.diag(np.exp(rng.normal(size=d))))
    mu_star = torch.as_tensor(rng.normal(size=d))
    m, lam = torch.zeros(d), torch.ones(B.B)
    for _ in range(6000):
        Tg, hbar = _exact_k1(B, m, lam, mu_star, A_coef)
        mm, ll, _ = FI.retract(m[None, None], lam[None, None], Tg[None, None], hbar[None, None], 0.1, B)
        m, lam = mm[0, 0], ll[0, 0]
    harm = B.n_b / B.band_sum(torch.diagonal(A_coef)[None])[0]
    assert (lam - harm).abs().max() < 1e-10 * harm.max()
    arith = B.band_mean(torch.diagonal(torch.linalg.inv(A_coef))[None])[0]
    assert (arith - harm).abs().max() > 0.05 * harm.max()                    # not the covariance average
    assert (m - mu_star).abs().max() < 1e-8


# ======================================================================================
# item 4: Monte-Carlo Stein estimator; isotropic limit; frozen mean
# ======================================================================================
def test_stein_estimator_unbiased_with_root_m_spread():
    rng = np.random.default_rng(5)
    shape = (1, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    d = B.d
    T = torch.as_tensor(dense_T_scipy(shape))
    Q = rng.normal(size=(d, d))
    A_coef = torch.as_tensor(Q @ Q.T / d + np.eye(d))
    mu_star = torch.as_tensor(rng.normal(size=d))
    m = torch.as_tensor(rng.normal(size=d)) * 0.3
    lam = torch.tensor([1.5, 0.7, 0.3])
    Tg_ex, hb_ex = _exact_k1(B, m, lam, mu_star, A_coef)
    Sinv_pix = T.T @ A_coef @ T
    sds = {}
    for M in (64, 1024):
        est_g, est_h = [], []
        for rep in range(200):
            g = torch.Generator().manual_seed(1000 * M + rep)
            eps = B.fwd(torch.randn((M, d), generator=g))[None]            # (1, M, d)
            sd = B.expand(lam.sqrt())[None]                                   # (1, d) -> (A=1, K=1, d)
            y = sd[:, None] * eps                                             # (1, M, d)
            x = m + B.inv(y[0])
            v = (-(y[0]) / B.expand(lam)) - B.fwd(-(x - mu_star) @ Sinv_pix)  # T grad log q - T grad log p
            gg, hb = FI.stein_terms(v[None, None], eps, sd[:, None][0][None], B)
            est_g.append(gg[0, 0])
            est_h.append(hb[0, 0])
        eg, eh = torch.stack(est_g), torch.stack(est_h)
        se_h = eh.std(0) / math.sqrt(len(eh))
        assert ((eh.mean(0) - hb_ex).abs() < 4 * se_h + 1e-12).all()
        assert ((eg.mean(0) - Tg_ex).abs() < 4 * eg.std(0) / math.sqrt(len(eg)) + 1e-12).all()
        sds[M] = eh.std(0)
    ratio = sds[64] / sds[1024]
    assert ((ratio > 3.0) & (ratio < 5.3)).all(), ratio                       # sqrt(16) = 4


def _gauss_score_fn(mu_star_pix, Sinv_pix):
    def f(x, anchor):
        return -(x - mu_star_pix) @ Sinv_pix
    return f


def test_isotropic_limit_and_noise_pairing_with_ibw():
    rng = np.random.default_rng(6)
    shape = (1, 3, 4)
    d = 12
    one_band = DC.DCTBasis(shape, n_radial=1, dtype=F64)                      # Sigma = a I
    iso = DC.IdentityBasis(shape, dtype=F64)
    Q = rng.normal(size=(d, d))
    Sinv = torch.as_tensor(Q @ Q.T / d + np.eye(d))
    mu = torch.as_tensor(rng.normal(size=d))
    m0 = torch.as_tensor(rng.normal(size=(2, 2, d)))
    lam0 = torch.full((2, 2, 1), 2.0)
    seen = []

    def rec(x, anchor):
        seen.append(x.clone())
        return _gauss_score_fn(mu, Sinv)(x, anchor)
    kw = dict(n_iterations=30, step=0.3, n_grad_samples=3, device="cpu", dtype=F64, diag_every=0)
    r1 = FI.fit_fisher(rec, one_band, m0, lam0, [11, 12], **kw)
    r2 = FI.fit_fisher(_gauss_score_fn(mu, Sinv), iso, m0, lam0, [11, 12], **kw)
    assert (r1["means"] - r2["means"]).abs().max() < 1e-10
    assert (r1["lam"] - r2["lam"]).abs().max() < 1e-10
    # first-iteration samples are IBW's: m_k + sqrt(v) eps_pix with eps_pix from the anchor generator
    gens = [torch.Generator().manual_seed(s) for s in (11, 12)]
    eps_pix = torch.stack([torch.randn((3, d), dtype=F64, generator=g) for g in gens])
    ibw_like = m0[:, :, None] + 2.0 ** 0.5 * eps_pix[:, None]
    assert (seen[0].reshape(2, 2, 3, d) - ibw_like).abs().max() < 1e-12


def test_frozen_mean_covariance_only_and_mc_fit_converges():
    rng = np.random.default_rng(7)
    shape = (1, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    d = B.d
    T = torch.as_tensor(dense_T_scipy(shape))
    Q = rng.normal(size=(d, d))
    A_coef = torch.as_tensor(Q @ Q.T / d + np.diag(np.exp(rng.normal(size=d))))
    Sinv_pix = T.T @ A_coef @ T
    mu = torch.as_tensor(rng.normal(size=d))
    harm = B.n_b / B.band_sum(torch.diagonal(A_coef)[None])[0]
    kw = dict(n_grad_samples=64, device="cpu", dtype=F64, diag_every=10, snapshot_at=range(301, 401))
    r = FI.fit_fisher(_gauss_score_fn(mu, Sinv_pix), B, mu[None, None], torch.ones(1, 1, B.B), [5],
                      n_iterations=400, step=0.2, frozen_mean=True, **kw)
    lam_avg = torch.stack([r["snapshots"][i][1][0, 0] for i in range(301, 401)]).mean(0)
    assert ((lam_avg - harm).abs() / harm).max() < 0.03, (lam_avg, harm)
    assert (r["means"][0, 0] - mu).abs().max() == 0                          # frozen
    r = FI.fit_fisher(_gauss_score_fn(mu, Sinv_pix), B, torch.zeros(1, 1, d), torch.ones(1, 1, B.B), [6],
                      n_iterations=400, step=0.2, **kw)
    m_avg = torch.stack([r["snapshots"][i][0][0, 0] for i in range(301, 401)]).mean(0)
    lam_avg = torch.stack([r["snapshots"][i][1][0, 0] for i in range(301, 401)]).mean(0)
    assert ((lam_avg - harm).abs() / harm).max() < 0.05 and (m_avg - mu).abs().max() < 0.05
    assert r["stopped_early"] == [None]


# ======================================================================================
# item 6: the student's exact likelihood and the fresh-draw training route
# ======================================================================================
def test_student_standardized_nll_is_exact_mixture_density():
    from gmmd.exp6.student import dct_standardized_nll
    rng = np.random.default_rng(8)
    shape = (3, 8, 8)
    B = DC.DCTBasis(shape, n_radial=4, dtype=F64)
    d, Bt, M, K = B.d, 3, 5, 4
    z = torch.as_tensor(rng.normal(size=(Bt, M, d)))
    x = torch.as_tensor(rng.normal(size=(Bt, d)))
    means = torch.as_tensor(rng.normal(size=(Bt, K, d))) * 0.5
    loglam = torch.as_tensor(rng.normal(size=(Bt, K, B.B))) * 0.7
    lref = torch.as_tensor(rng.normal(size=(Bt, B.B))) * 0.5
    nll = dct_standardized_nll(z, x, means, loglam, lref, B)
    for b in range(Bt):
        lq = DC.mixture_logpdf(z[b], means[b], loglam[b].exp(), B)
        shift = 0.5 * (B.n_b * lref[b]).sum()
        assert (nll[b] * d - (-(lq + shift))).abs().max() < 1e-8


def test_fresh_draw_forward_kl_route_is_minimised_at_the_cached_target():
    from gmmd.exp6.student import dct_standardized_nll
    rng = np.random.default_rng(9)
    shape = (1, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    d, K = B.d, 2
    m_t = torch.as_tensor(rng.normal(size=(K, d)))
    lam_t = torch.as_tensor(np.exp(rng.normal(size=(K, B.B)) * 0.5))
    x = torch.zeros(1, d)
    lref = torch.zeros(1, B.B)
    g = torch.Generator().manual_seed(0)
    z, _ = DC.sample_mixture(m_t, lam_t, 40_000, g, B)                 # fresh draws of the cached target

    def loss_and_grad(m, ll):
        m = m.clone().requires_grad_(True)
        ll = ll.clone().requires_grad_(True)
        L = dct_standardized_nll(z[None], x, m[None], ll[None], lref, B).mean()
        L.backward()
        return float(L.detach()), torch.cat([m.grad.reshape(-1), ll.grad.reshape(-1)])
    L0, g0 = loss_and_grad(m_t, lam_t.log())
    dm = torch.as_tensor(rng.normal(size=(K, d))) * 0.3
    dl = torch.as_tensor(rng.normal(size=(K, B.B))) * 0.3
    L1, g1 = loss_and_grad(m_t + dm, lam_t.log() + dl)
    assert L1 > L0                                                         # forward KL >= 0, common draws
    assert g0.norm() < 0.1 * g1.norm()
    assert float(g1 @ torch.cat([dm.reshape(-1), dl.reshape(-1)])) > 0    # the gradient points back


# ======================================================================================
# candidate D's estimator
# ======================================================================================
def test_mle_k1_closed_form_and_em_recovery():
    from gmmd.exp6 import mle as ML
    rng = np.random.default_rng(10)
    shape = (1, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    d = B.d
    Y = torch.as_tensor(rng.normal(size=(50, d)) * 0.7 + 1.0)
    m, lam = ML.fit_k1(Y, B)
    assert (m[0] - Y.mean(0)).abs().max() < 1e-12
    ref = np.array([((Y.numpy() - Y.numpy().mean(0)) ** 2)[:, B.band_np == b].sum() / ((B.band_np == b).sum() * 49)
                    for b in range(B.B)])
    assert np.abs(lam[0].numpy() - ref).max() < 1e-12
    # a well-separated fixed-weight 2-component band-diagonal mixture is recovered (coefficient space)
    mu = torch.zeros(2, d)
    mu[0, :] = 3.0
    mu[1, :] = -3.0
    lam_t = torch.tensor([[1.0, 0.5, 0.2], [0.3, 0.8, 0.1]])
    g = torch.Generator().manual_seed(1)
    X, k = DC.sample_mixture(B.inv(mu), lam_t, 4000, g, B)
    mc, lam_hat, info = ML.fit_em(B.fwd(X), B, 2, restarts=3, iterations=200, nu=1.0, seed=0)
    order = torch.argsort(mc.mean(1), descending=True)
    assert (mc[order] - mu).abs().max() < 0.1
    assert ((lam_hat[order] - lam_t).abs() / lam_t).max() < 0.1
    assert info["components_with_N_ge_1"] == 2
    # 32 samples, K = 8: runs, stays finite and positive, and records its degeneracy diagnostics
    mc, lam_hat, info = ML.fit_em(B.fwd(X[:32]), B, 8, restarts=5, iterations=100, nu=1.0, seed=0)
    assert torch.isfinite(mc).all() and (lam_hat > 0).all() and "N_k" in info


def test_sampler_dct_draw_covariance_dense():
    from gmmd.exp6.sampler import dct_draw
    shape = (2, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    T = dense_T_scipy(shape)
    loglam = torch.log(torch.tensor([2.0, 0.4, 0.05, 1.0, 0.2, 0.7]))
    n = 300_000
    g = torch.Generator().manual_seed(3)
    eps = torch.randn((n, *shape), generator=g)
    mean = torch.zeros((n, *shape))
    x = dct_draw(mean, loglam.expand(n, -1), eps, B).reshape(n, -1).double().numpy()
    S = dense_sigma(T, B.band_np, loglam.exp().numpy())
    assert np.abs(np.cov(x.T) - S).max() < 6 * np.sqrt(2.0 / n) * np.abs(S).max()


def test_content_nll_matches_dense_gaussian_on_included_coefficients():
    from types import SimpleNamespace
    from gmmd.exp6.finetune_den import content_nll
    rng = np.random.default_rng(11)
    shape = (1, 4, 4)
    B = DC.DCTBasis(shape, n_radial=3, dtype=F64)
    d = B.d
    inc = torch.nonzero(B.band < 2).flatten()                      # bands 0-1 included, band 2 excluded
    T = dense_T_scipy(shape)
    st = SimpleNamespace(sigma_start=torch.tensor([3.0]), mean_gap=torch.tensor([5.0]))   # sigma^2/gap = 1.8
    x = torch.as_tensor(rng.normal(size=(1, d)))
    means = torch.as_tensor(rng.normal(size=(1, 2, d)))
    logits = torch.tensor([[0.3, -0.2]])
    y = torch.as_tensor(rng.normal(size=(1, 3, d)))
    lnu = {0: torch.log(torch.tensor([0.5, 2.0, 7.0]))}
    got = content_nll(st, x, torch.tensor([0]), means, logits, y, lnu, B, inc)[0].numpy()
    x0 = (x[:, None] + 1.8 * (means - x[:, None]))[0].numpy()
    w = torch.softmax(logits[0], -1).numpy()
    Ti = T[inc.numpy()]
    var = np.exp(lnu[0].numpy())[B.band_np[inc.numpy()]]
    for m in range(3):
        comps = [scipy.stats.multivariate_normal(Ti @ x0[k], np.diag(var)).logpdf(Ti @ y[0, m].numpy()) for k in range(2)]
        ref = -scipy.special.logsumexp(np.array(comps) + np.log(w)) / len(inc)
        assert abs(got[m] - ref) < 1e-9
