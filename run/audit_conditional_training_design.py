"""CPU optimization sanity check of the actual student/loss on known densities.

This isolates basic learnability from teacher data. It is not an image benchmark
and cannot certify the full-size network or conditional training sample budget.
"""
import itertools
import json
from pathlib import Path
import time
import numpy as np
import torch

from gmmd.experiments import transition_student as S,latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT,sha

OUT=ROOT/'outputs/training_design_audit_2026-11-29'
H=16;D=3*H*H;STD=.25;STEPS=2000


def condition(n):
    return torch.zeros(n,3,H,H),torch.zeros(n,3,H,H),torch.tensor([[1.,.2,.2]]).repeat(n,1),torch.zeros(n,4)


def samples(centers,n,generator):
    labels=torch.randint(len(centers),(n,),generator=generator)
    y=centers[labels,:,None,None]+STD*torch.randn(n,3,H,H,generator=generator)
    return y.flatten(1)


@torch.no_grad()
def assess(model,held,centers):
    losses=[]
    for lo in range(0,len(held),16):
        params=model(*condition(len(held[lo:lo+16])))
        _,nll,_=S.mixture_loss(held[lo:lo+16],params);losses.extend(nll.tolist())
    params=model(*condition(1));w,mu,v,u=params
    predicted=mu.reshape(len(centers),3,H,H).mean((2,3)).numpy()
    target=centers.numpy()
    rmse=min(float(np.square(predicted[list(p)]-target).mean()**.5) for p in itertools.permutations(range(len(centers))))
    return dict(nll_per_coordinate=float(np.mean(losses)),weights=w.exp()[0].tolist(),
                component_color_means=predicted.tolist(),best_permutation_center_rmse=rmse,
                diagonal_variance_mean=float(v.mean()),factor_variance_mean=float(u.square().sum(-1).mean()))


def run():
    S.setup('cpu');OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'known_distribution_source.py').write_bytes(Path(__file__).read_bytes())
    result=dict(source_sha256=sha(Path(__file__)),student_source_sha256=sha(ROOT/'gmmd/experiments/transition_student.py'),
        purpose='Known correct density lies inside the unchanged student family; actual network/loss/optimizer, with smaller16x16 images and width8 for a CPU sanity check. Fresh targets every update, so finite reused target count is not the issue.',
        setup=dict(height=H,width=8,rank=4,steps=STEPS,batch=8,lr=.0002,noise_std=STD),cases={})
    for k in (1,4):
        torch.manual_seed(900+k)
        centers=torch.tensor([[.3,.1,-.2]]) if k==1 else torch.tensor([[-1.,-1.,0.],[-1.,1.,0.],[1.,-1.,0.],[1.,1.,0.]])
        gen=torch.Generator().manual_seed(20261130+k)
        held=samples(centers,512,torch.Generator().manual_seed(3700+k))
        oracle=S.MixtureStudent(k,width=8)
        with torch.no_grad():
            oracle.head.weight.zero_();oracle.head.bias.zero_();bias=oracle.head.bias.reshape(k,18)
            bias[:,:3]=centers
            bias[:,3:6]=3*torch.atanh(torch.tensor(np.log(STD)/3))
        oracle_result=assess(oracle,held,centers)
        model=S.MixtureStudent(k,width=8);optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.0001)
        history=[dict(step=0,validation=assess(model,held,centers))];began=time.perf_counter()
        for step in range(STEPS):
            model.train();target=samples(centers,8,gen);optimizer.zero_grad(set_to_none=True)
            loss,_,_=S.mixture_loss(target,model(*condition(8)))
            assert torch.isfinite(loss);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            assert torch.isfinite(grad);optimizer.step()
            if (step+1)%200==0:
                model.eval();a=assess(model,held,centers);history.append(dict(step=step+1,validation=a))
                print('KNOWN DENSITY',k,step+1,'nll',a['nll_per_coordinate'],'oracle',oracle_result['nll_per_coordinate'],flush=True)
        result['cases'][str(k)]=dict(oracle=oracle_result,history=history,seconds=time.perf_counter()-began,
            final_gap_to_oracle=history[-1]['validation']['nll_per_coordinate']-oracle_result['nll_per_coordinate'])
        B.atomic_json(OUT/'known_distribution_optimization.json',result)
    print('KNOWN DENSITY AUDIT COMPLETE',flush=True)


if __name__=='__main__':run()
