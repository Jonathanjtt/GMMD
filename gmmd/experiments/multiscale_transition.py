"""Matched GMM fine-tuning with an additional proper pooled energy score."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from gmmd.experiments import latent_bank as B, transition_student as S
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_budget_extension import OUT as INITIAL

OUT=ROOT/'outputs/exp9_multiscale_energy_2026-11-29'
SCALES=(16,32,64)


def pool_parameters(parameters,scale,height=256,width=256):
    """Exact marginal Gaussian parameters under disjoint spatial averaging."""
    weights,means,variance,factors=parameters
    b,k,d=means.shape;r=factors.shape[-1]
    assert d==3*height*width and height%scale==width%scale==0
    pool=lambda x:F.avg_pool2d(x.reshape(b*k,3,height,width),scale).reshape(b,k,-1)
    mu=pool(means);v=pool(variance)/(scale*scale)
    u=factors.reshape(b*k,3,height,width,r).permute(0,1,4,2,3).reshape(b*k,3*r,height,width)
    u=F.avg_pool2d(u,scale).reshape(b,k,3,r,height//scale,width//scale).permute(0,1,2,4,5,3).reshape(b,k,-1,r)
    return weights,mu,v,u


def pooled_energy(target,parameters,scales=SCALES,draws=2,generator=None,height=256,width=256):
    """Enumerate mixture components; independent draws give an unbiased score.

    2 E||PX-Py|| - E||PX-PX'||, normalized by sqrt(pooled dimension).
    Component weights stay differentiable. No hard categorical sampling or
    paired-sample MSE is used. Pooling evaluates the density's exact marginals;
    generation and the accompanying NLL still use every native coordinate.
    """
    scores=[]
    for scale in scales:
        weights,mu,v,u=pool_parameters(parameters,scale,height,width)
        b,k,d=mu.shape;r=u.shape[-1]
        def sample():
            eps=torch.randn((b,k,draws,d),device=mu.device,dtype=mu.dtype,generator=generator)
            z=torch.randn((b,k,draws,r),device=mu.device,dtype=mu.dtype,generator=generator)
            return (mu[:,:,None]+v.sqrt()[:,:,None]*eps+torch.einsum('bkdr,bkmr->bkmd',u,z)).reshape(b,k*draws,d)
        x,xp=sample(),sample()
        y=F.avg_pool2d(target.reshape(b,3,height,width),scale).flatten(1)
        prob=weights.exp()[:,:,None].expand(-1,-1,draws).reshape(b,-1)/draws
        xy=((x-y[:,None]).norm(dim=-1)*prob).sum(1)
        xx=(torch.cdist(x,xp)*prob[:,:,None]*prob[:,None,:]).sum((1,2))
        scores.append((2*xy-xx)/(d**.5))
    return torch.stack(scores).mean(0)


def register(out):
    protocol=dict(source_sha256=sha(Path(__file__)),parent_protocol_sha256=sha(S.OUT/'protocol.json'),
        parent_source_sha256=sha(ROOT/'gmmd/experiments/transition_student.py'),
        initial_protocol_sha256=sha(INITIAL/'protocol.json'),
        initial_checkpoints={str(k):sha(INITIAL/f'models/k{k}/best.pt') for k in (1,4)},
        parent_diagnostic_quality_sha256=sha(ROOT/'outputs/exp8_fixed_state_diagnostic_2026-11-29/quality.json'),
        design='2x2:K1/K4, original NLL-only vs NLL+pooled-energy. Both objectives restart AdamW from the same validation-selected20k weights. Architecture/data/augmentation/batch/lr/4000-step budget match. Old64 train/8 val roots only; no fixed-test endpoints enter training.',
        density='Original full196608-coordinate global mixture, component-specific positive diagonal+rank4. Pooling only evaluates additional linear marginal scores; no coordinate is removed from the model or sampler.',
        steps=4000,batch=4,lr=.0002,weight_decay=.0001,seed=20261129,validation_every=200,
        scales=list(SCALES),energy_weight=1.,train_draws_per_component=2,validation_draws_per_component=8,
        objective='Exact native NLL/dimension + average proper energy score of raw normalized residuals pooled16/32/64. Existing detached-logit gradient preconditioner retained. NLL-only control omits additional energy gradients.',
        selection='SAME validation criterion NLL/dimension+pooled-energy for BOTH objectives, fixed common validation noise. Initial weights eligible; no test-based checkpoint choice.',
        rationale='Exp8 direct K4 improves held-out conditional feature energy while neural K4 largely lacks the gain; likelihood/covariance changes alone do not track perceptual quality. Test a distribution score that emphasizes coarse variability.',
        evaluation='All16 previously inspected full-chain roots with same39 suffix calls; reused4 fixed roots with held-out continuation endpoints. Exploratory follow-up, not fresh population confirmation; no acceleration claim.')
    path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:B.atomic_json(path,protocol);(out/'source.py').write_bytes(Path(__file__).read_bytes())
    return protocol


@torch.no_grad()
def validate(model,entries,device,protocol):
    model.eval();rows=[]
    for i,a in enumerate(entries):
        args=S.prepare_batch(entries,[i]*len(a['targets']),list(range(len(a['targets']))),device)
        params=model(*args[:4]);_,nll,_=S.mixture_loss(args[4],params)
        gen=torch.Generator(device=device).manual_seed(protocol['seed']+i)
        es=pooled_energy(args[4],params,draws=protocol['validation_draws_per_component'],generator=gen)
        rows.append(dict(nll=float(nll.mean()),energy=float(es.mean())))
    nll=float(np.mean([r['nll'] for r in rows]));es=float(np.mean([r['energy'] for r in rows]))
    return dict(score=nll+protocol['energy_weight']*es,nll_per_dim=nll,energy=es,rows=rows)


def fit(args,protocol):
    S.setup(args.device);train=S.load_data(S.OUT,'train');val=S.load_data(S.OUT,'val')
    model=S.MixtureStudent(args.k).to(args.device)
    folder=args.out/f'models/{args.objective}/k{args.k}';folder.mkdir(parents=True,exist_ok=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=protocol['lr'],weight_decay=protocol['weight_decay'])
    rng=np.random.default_rng(protocol['seed']);history=[];start=0
    if (folder/'latest.pt').exists():
        packet=torch.load(folder/'latest.pt',map_location=args.device,weights_only=False)
        assert packet['protocol_sha256']==sha(args.out/'protocol.json')
        model.load_state_dict(packet['model']);optimizer.load_state_dict(packet['optimizer'])
        rng.bit_generator.state=packet['rng'];torch.set_rng_state(packet['torch_rng'].cpu())
        torch.cuda.set_rng_state(packet['cuda_rng'].cpu());history=packet['history'];start=packet['step'];best=packet['best']
    else:
        packet=torch.load(INITIAL/f'models/k{args.k}/best.pt',map_location=args.device,weights_only=False)
        assert packet['protocol_sha256']==sha(INITIAL/'protocol.json');model.load_state_dict(packet['model'])
        result=validate(model,val,args.device,protocol);best=result['score'];history=[dict(step=0,validation=result)]
        torch.save(dict(model=model.state_dict(),step=0,k=args.k,objective=args.objective,history=history,best=best,
            protocol_sha256=sha(args.out/'protocol.json')),folder/'best.pt')
        print('MULTISCALE INITIAL',args.k,args.objective,result['score'],flush=True)
    began=time.perf_counter()
    for step in range(start,protocol['steps']):
        model.train();indices=rng.integers(len(train),size=protocol['batch']);branches=rng.integers(2,size=protocol['batch'])
        flip=rng.random(protocol['batch'])<.5;batch=S.prepare_batch(train,indices,branches,args.device,flip)
        optimizer.zero_grad(set_to_none=True);params=model(*batch[:4]);loss,nll,_=S.mixture_loss(batch[4],params)
        es=None
        if args.objective=='energy':es=pooled_energy(batch[4],params).mean();loss=loss+protocol['energy_weight']*es
        assert torch.isfinite(loss);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        assert torch.isfinite(grad);optimizer.step()
        if (step+1)%protocol['validation_every']==0:
            result=validate(model,val,args.device,protocol);improved=result['score']<best
            if improved:best=result['score']
            history.append(dict(step=step+1,train_nll=float(nll.mean()),train_energy=None if es is None else float(es.detach()),validation=result,seconds=time.perf_counter()-began))
            packet=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),k=args.k,objective=args.objective,
                step=step+1,best=best,history=history,protocol_sha256=sha(args.out/'protocol.json'))
            tmp=folder/'latest.tmp';torch.save(packet,tmp);tmp.replace(folder/'latest.pt')
            if improved:
                tmp=folder/'best.tmp';torch.save({k:v for k,v in packet.items() if k not in ('optimizer','rng','torch_rng','cuda_rng')},tmp);tmp.replace(folder/'best.pt')
            B.atomic_json(folder/'history.json',history)
            print('MULTISCALE',args.k,args.objective,step+1,'val',result['score'],'nll',result['nll_per_dim'],'energy',result['energy'],'best',best,flush=True)
    B.atomic_json(folder/'fit_complete.json',dict(completed=True,steps=protocol['steps'],model_sha256=sha(folder/'best.pt'),protocol_sha256=sha(args.out/'protocol.json')))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--device',default='cuda')
    p.add_argument('--k',type=int,choices=(1,4),required=True);p.add_argument('--objective',choices=('nll','energy'),required=True)
    args=p.parse_args();protocol=register(args.out);state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'))
    path=args.out/f'execution_{args.objective}_k{args.k}.json';B.atomic_json(path,state)
    try:fit(args,protocol);state['status']='complete'
    except Exception as e:state.update(status='failed',error=repr(e));B.atomic_json(path,state);raise
    B.atomic_json(path,state)


if __name__=='__main__':main()
