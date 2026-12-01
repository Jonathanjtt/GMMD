"""CPU unit checks for the controlled x_1000 -> x_1100 endpoint fit."""

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd import pipeline as P
from gmmd.exp5.grid import SeededGenerators
from gmmd.experiments.pixel_jump_1000_1100 import coarse_ancestral_one
from gmmd.experiments.pixel_jump_1000_1100 import suffix_checkpointed
from gmmd.experiments.pixel_jump_1000_1100 import ablation_config, interval, snapshot_rollouts, metric_protocol_sha256
from gmmd.config import load_config
from test_teacher_toy import make_teacher


def test_matched_initial_indices_are_honored_across_covariance_families():
    gen = torch.Generator().manual_seed(2)
    X = torch.randn((16, 16), generator=gen, dtype=torch.float64)
    iso = DC.IdentityBasis((1, 4, 4), dtype=torch.float64)
    dct = DC.DCTBasis((1, 4, 4), n_radial=3, dtype=torch.float64)
    init = np.array([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=np.int64)
    kw = dict(K=4, restarts=2, iterations=3, nu=0.0, floor_frac=1e-4,
              seed=9, initial_indices=init)
    *_, ii = ML.fit_em_learned_weights(iso.fwd(X), iso, **kw)
    *_, id = ML.fit_em_learned_weights(dct.fwd(X), dct, **kw)
    assert [x["initial_indices"] for x in ii["restart_summaries"]] == init.tolist()
    assert [x["initial_indices"] for x in id["restart_summaries"]] == init.tolist()


def test_constrained_ml_handles_a_near_empty_component():
    X = torch.zeros((8, 4), dtype=torch.float64)
    X[:4] -= 1
    X[4:] += 1
    basis = DC.IdentityBasis((1, 2, 2), dtype=torch.float64)
    means, variances, weights, info = ML.fit_em_learned_weights(
        X, basis, K=3, restarts=1, iterations=10, nu=0.0, floor_frac=1e-4,
        seed=1, initial_indices=np.array([[0, 1, 4]]), near_empty_mass=1e-6)
    assert torch.isfinite(means).all()
    assert torch.isfinite(variances).all()
    assert torch.all(variances > 0)
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(), torch.tensor(1.0, dtype=torch.float64))
    assert info["nu"] == 0.0


def test_learned_weight_dct_density_matches_dense_gaussians():
    basis = DC.DCTBasis((1, 3, 3), n_radial=2, dtype=torch.float64)
    gen = torch.Generator().manual_seed(17)
    means = torch.randn((2, 9), generator=gen, dtype=torch.float64)
    lam = torch.tensor([[0.2, 1.3], [2.4, 0.7]], dtype=torch.float64)
    weights = torch.tensor([0.15, 0.85], dtype=torch.float64)
    x = torch.randn((11, 9), generator=gen, dtype=torch.float64)
    T = basis.fwd(torch.eye(9, dtype=torch.float64)).numpy().T
    lp = []
    for k in range(2):
        cov = T.T @ np.diag(lam[k].numpy()[basis.band_np]) @ T
        lp.append(multivariate_normal(means[k].numpy(), cov).logpdf(x.numpy()) +
                  np.log(weights[k].item()))
    ref = logsumexp(np.stack(lp, axis=1), axis=1)
    got = DC.mixture_logpdf(x,means,lam,basis,log_weights=weights.log()).numpy()
    np.testing.assert_allclose(got,ref,rtol=1e-12,atol=1e-12)


def test_exact_100_update_branch_preserves_anchor_and_counts_updates():
    teacher = make_teacher(N=2000)
    anchor = torch.tensor([[[1.2]], [[-0.3]]], dtype=torch.float32)
    original = anchor.clone()
    seeds = [100, 101]
    x = anchor[None].expand(2, *anchor.shape).contiguous()
    end, _, nfe = P.fine_steps(teacher,x.clone(),1000,1100,SeededGenerators(seeds,"cpu"))
    gens = SeededGenerators(seeds,"cpu")
    mid, _, n1 = P.fine_steps(teacher,x.clone(),1000,1050,gens)
    split, _, n2 = P.fine_steps(teacher,mid,1050,1100,gens)
    assert nfe == n1 + n2 == 200
    assert torch.equal(end,split)
    assert torch.equal(anchor,original)
    assert not torch.equal(end[0],end[1])


def test_coarse_ancestral_jump_uses_endpoint_noise_levels():
    teacher = make_teacher(N=2000)
    x = torch.zeros((2,2,1,1))
    seeds = [5,6]
    out, nfe, info = coarse_ancestral_one(teacher,x,1000,1100,seeds,64)
    sa, _ = P.step_sigmas(teacher,1000)
    _, sb = P.step_sigmas(teacher,1099)
    score = teacher.score(x,float(teacher.timesteps[1000]))
    eps = SeededGenerators(seeds,"cpu").randn(x.shape[1:])
    std = np.sqrt(sb**2 * (sa**2-sb**2) / sa**2)
    torch.testing.assert_close(out,x+(sa**2-sb**2)*score+std*eps)
    assert nfe == 2
    assert info["sigma_start"] == sa and info["sigma_end"] == sb


def test_suffix_resume_restores_the_exact_noise_stream(tmp_path):
    teacher = make_teacher(N=2000)
    x = torch.zeros((2,2,1,1))
    seeds=[31,32]
    cache=tmp_path/"suffix.pt"
    # Save a real intermediate boundary with a shorter outer stop, then continue the same
    # intended interval from that boundary as an interrupted run would.
    gens=SeededGenerators(seeds,"cpu")
    mid,mean,nfe=P.fine_steps(teacher,x.clone(),1100,1200,gens)
    from gmmd.experiments.pixel_jump_1000_1100 import sha256_array
    signature=dict(start_sha256=sha256_array(x.numpy()),i_start=1100,i_end=1300,
                   seeds=seeds,teacher_checkpoint=None,N=2000,device_type="cpu")
    torch.save(dict(signature=signature,next_i=1200,x=mid,x_mean=mean,seconds=0.,nfe=nfe,
                    generator_states=[g.get_state() for g in gens.gens]),cache)
    resumed,meta=suffix_checkpointed(teacher,x.clone(),1100,1300,seeds,64,"cpu",cache)
    _,expected,nfe=P.fine_steps(teacher,x.clone(),1100,1300,SeededGenerators(seeds,"cpu"))
    assert torch.equal(resumed,expected)
    assert meta["resumed_from"] == 1200 and meta["nfe"] == nfe == 400


def test_ablation_snapshot_stream_matches_each_uninterrupted_prefix():
    teacher=make_teacher(N=2000)
    x=torch.tensor([[[[1.2]],[[-0.3]]]],dtype=torch.float32).expand(2,2,1,1).clone()
    original=x.clone(); seeds=[400,401]
    saved={}; nfe=0
    for target,y,nn,_ in snapshot_rollouts(teacher,x,[1030,1060,1100],SeededGenerators(seeds,"cpu")):
        saved[target]=y.clone();nfe+=nn
    for target,y in saved.items():
        expected,_,count=P.fine_steps(teacher,x.clone(),1000,target,SeededGenerators(seeds,"cpu"))
        assert torch.equal(y,expected)
        assert count==2*(target-1000)
    assert nfe==200 and torch.equal(x,original)


def test_ablation_views_keep_counts_arms_and_metric_definitions_fixed(monkeypatch):
    cfg=load_config('exp7_pixel_jump_1000_1100')
    teacher=make_teacher(N=2000)
    for n in (30,60,100):
        c=ablation_config(cfg,n)
        iv=interval(c,teacher)
        assert iv['n_updates']==n and iv['predictor_updates']==list(range(1000,1000+n))
        assert c['banks']['n_fit']==16 and c['banks']['n_eval_a']==c['banks']['n_eval_b']==32
        assert c['evaluation']==cfg['evaluation']
        assert c['output']['dir']!=cfg['output']['dir']
    assert cfg['interval']['i_end']==1100
    assert metric_protocol_sha256()==cfg['jump_ablation']['baseline_metric_sha256']
    from gmmd.experiments import pixel_jump_1000_1100 as E
    monkeypatch.setattr(E.featurize,'__module__','__main__')
    monkeypatch.setattr(E.compare_features,'__module__','__main__')
    assert metric_protocol_sha256()==cfg['jump_ablation']['baseline_metric_sha256']
