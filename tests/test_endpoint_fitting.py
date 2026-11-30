"""CPU checks for the Exp 4 endpoint-density diagnostic."""

import numpy as np
import torch

from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML


def test_k1_closed_form_mle_uses_n_denominator():
    basis = DC.IdentityBasis((1, 1, 2), dtype=torch.float64)
    Y = torch.tensor([[0.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
    mean, lam = ML.fit_k1(Y, basis, unbiased=False)
    assert torch.equal(mean, torch.tensor([[1.0, 3.0]], dtype=torch.float64))
    # Four squared residuals of one, divided by n * d = 2 * 2.
    assert torch.allclose(lam, torch.ones_like(lam))


def test_learned_weight_em_is_reproducible_and_normalized():
    gen = torch.Generator().manual_seed(7)
    x0 = 0.2 * torch.randn((24, 8), generator=gen, dtype=torch.float64) - 2.0
    x1 = 0.2 * torch.randn((8, 8), generator=gen, dtype=torch.float64) + 2.0
    Y = torch.cat([x0, x1])
    basis = DC.IdentityBasis((1, 2, 4), dtype=torch.float64)
    args = dict(K=2, restarts=3, iterations=50, nu=1.0, floor_frac=1e-8, seed=11)
    m1, v1, w1, i1 = ML.fit_em_learned_weights(Y, basis, **args)
    m2, v2, w2, i2 = ML.fit_em_learned_weights(Y, basis, **args)
    assert torch.allclose(m1, m2)
    assert torch.allclose(v1, v2)
    assert torch.allclose(w1, w2)
    assert torch.all(w1 >= 0)
    assert torch.allclose(w1.sum(), torch.tensor(1.0, dtype=w1.dtype))
    assert sorted(w1.tolist()) == sorted(w2.tolist())
    assert np.allclose(sorted(w1.tolist()), [0.25, 0.75], atol=0.05)
    assert i1["best_restart"] == i2["best_restart"]


def test_dct_learned_weight_density_and_sampling_are_finite():
    shape = (1, 4, 4)
    basis = DC.DCTBasis(shape, n_radial=3, dtype=torch.float64)
    gen = torch.Generator().manual_seed(19)
    X = torch.randn((16, np.prod(shape)), generator=gen, dtype=torch.float64)
    Y = basis.fwd(X)
    mc, lam, weights, _ = ML.fit_em_learned_weights(
        Y, basis, K=2, restarts=2, iterations=20, seed=3)
    means = basis.inv(mc)
    logq = DC.mixture_logpdf(X, means, lam, basis, log_weights=weights.log())
    draws, comp = DC.sample_mixture(means, lam, 32, torch.Generator().manual_seed(5), basis,
                                     weights=weights)
    assert torch.isfinite(logq).all()
    assert torch.isfinite(draws).all()
    assert set(comp.tolist()) <= {0, 1}
