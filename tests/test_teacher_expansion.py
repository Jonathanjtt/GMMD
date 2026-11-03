"""Full generation and resumed RNG states agree with the original sampler."""
import numpy as np
import pytest
import torch

from gmmd import pipeline as P
from gmmd.experiments.teacher_expansion import full_sample
from gmmd.teachers.score_sde.teacher import ScoreSDETeacher
from gmmd.teachers.score_sde._vendor.sde_lib import VESDE


def teacher():
    sde=VESDE(sigma_min=.01,sigma_max=3.,N=20)
    def score(x,t):
        sigma=.01*(3/.01)**t
        return -x/(1+sigma[:,None,None,None]**2)
    return ScoreSDETeacher(sde,score,(2,1,1),device="cpu",eps=1e-5)


def test_full_trajectory_matches_vendored_steps_and_uses_final_mean(tmp_path):
    t=teacher(); seeds=[17,18]
    reference_x,reference_mean,_=P.fine_steps(t,P.prior_sample(t,seeds),0,20,P.Generators(seeds,"prefix","cpu"),2)
    actual,_=full_sample(t,seeds,batch_size=2,checkpoint=tmp_path/'resume.pt',
                        progress=dict(path=str(tmp_path/'progress.json'),protocol_sha256='toy'),block=4)
    torch.testing.assert_close(actual,reference_mean,rtol=0,atol=0)


def test_interruption_resumes_exact_rng_state_without_repeating_steps(tmp_path):
    t=teacher(); seeds=[17,18]
    progress=dict(path=str(tmp_path/'progress.json'),protocol_sha256='toy')
    partial,_=full_sample(t,seeds,batch_size=2,checkpoint=tmp_path/'resume.pt',progress=progress,block=4,stop_after=8)
    assert partial is None
    stored=torch.load(tmp_path/'resume.pt',weights_only=True)
    assert stored['next_step']==8
    resumed,_=full_sample(t,seeds,batch_size=2,checkpoint=tmp_path/'resume.pt',progress=progress,block=4)
    reference,_=full_sample(t,seeds,batch_size=2,checkpoint=tmp_path/'reference.pt',progress=progress,block=4)
    torch.testing.assert_close(resumed,reference,rtol=0,atol=0)
    with pytest.raises(AssertionError):
        full_sample(t,seeds,batch_size=1,checkpoint=tmp_path/'resume.pt',progress=progress)


def test_per_image_streams_survive_batch_partition():
    t=teacher(); seeds=[17,18]
    _,both,_=P.fine_steps(t,P.prior_sample(t,seeds),0,20,P.Generators(seeds,"prefix","cpu"),2)
    for i,seed in enumerate(seeds):
        _,one,_=P.fine_steps(t,P.prior_sample(t,[seed]),0,20,P.Generators([seed],"prefix","cpu"),1)
        torch.testing.assert_close(one[0],both[i],rtol=0,atol=0)
