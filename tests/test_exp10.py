import numpy as np
import torch

from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd.exp10 import common as C
from gmmd.exp10.student import gaussian_stats_kl, standardized_mean_loss
from gmmd.exp10.train import balanced_jump_batch
from gmmd.experiments.ibw_amortized import light_teacher


def test_fixed_protocol_and_exact_late_clock():
    c = C.cfg(); C.validate(c)
    teacher = light_teacher(__import__("gmmd.config", fromlist=["load_config"]).load_config(c["exp5"]["config"], {}))
    parts = C.late_intervals(teacher, c)
    assert [(p.step_start, p.step_end) for p in parts] == [(i, i + 40) for i in range(1600, 2000, 40)]
    assert all(not p.terminal for p in parts[:-1]) and parts[-1].terminal
    assert parts[-1].grid_end_state == 1999 and parts[-1].discrete_sigma_end == 0.0
    assert np.isclose(parts[-1].mean_gap, parts[-1].sigma_start ** 2)
    assert C.split_ids(c, "train") == list(range(64))
    assert C.split_ids(c, "val") == list(range(8))
    assert C.split_ids(c, "test") == list(range(8))


def test_sufficient_stat_kl_is_exact_empirical_nll_difference():
    torch.set_default_dtype(torch.float64)
    try:
        shape = (2, 4, 4)
        basis = DC.DCTBasis(shape, n_radial=3, dtype=torch.float64)
        g = torch.Generator().manual_seed(4)
        Y = torch.randn(64, basis.d, generator=g)
        coef = basis.fwd(Y)
        mc, lam = ML.fit_k1(coef, basis, unbiased=False)
        target_mean = basis.inv(mc)
        pred_mean = target_mean + 0.1 * torch.randn(target_mean.shape, generator=g)
        pred_lam = lam * torch.exp(0.2 * torch.randn(lam.shape, generator=g))
        target_nll = -DC.mixture_logpdf(Y, target_mean, lam, basis).mean() / basis.d
        pred_nll = -DC.mixture_logpdf(Y, pred_mean, pred_lam, basis).mean() / basis.d
        got = gaussian_stats_kl(target_mean, lam, pred_mean, pred_lam.log(), basis)[0]
        assert torch.allclose(got, pred_nll - target_nll, atol=1e-12, rtol=1e-12)
        assert standardized_mean_loss(target_mean, lam, target_mean, basis)[0] == 0
    finally:
        torch.set_default_dtype(torch.float32)


def test_branch_seeds_are_unique_across_splits_intervals_and_rows():
    c = C.cfg()
    seeds = [C.branch_seed(c, s, n, j, r)
             for s in C.SPLITS for n in range(2) for j in (4, 9) for r in range(64)]
    assert len(seeds) == len(set(seeds))


def test_full_noval_config_and_balanced_jump_schedule():
    c = C.cfg("exp10_pixel_late400_k1_full_noval")
    C.validate(c)
    assert c["output"]["dir"].endswith("_full_noval")
    assert c["full_run"]["skip_gate"] and not c["full_run"]["collect_validation"]
    assert c["student_late"]["main_steps"] == 6000
    for block in (0, 1, 123, 1199):
        js = sum((balanced_jump_batch(block * 5 + k, 8, c["student_late"]["seed"])
                  for k in range(5)), [])
        assert sorted(js) == sorted(list(range(10)) * 4)
        assert js == sum((balanced_jump_batch(block * 5 + k, 8, c["student_late"]["seed"])
                          for k in range(5)), [])
