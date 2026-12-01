"""Fixed-condition direct GMM fits: distinguish amortization and covariance error.

All native RGB coordinates remain. Haar is a full orthonormal covariance basis,
not truncation, learned encoding or a nonlinear transformation of the density.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from gmmd import pipeline as P
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_student import OUT as PARENT,ROWS,load_teacher,read as parent_read,setup

OUT=ROOT/'outputs/exp8_fixed_state_diagnostic_2026-11-29'
SEEDS=(940001,940005,940009,940013)
METHODS=('pixel_diag_k1','pixel_diag_k4','pixel_factor_k1','pixel_factor_k4','haar_diag_k1','haar_diag_k4')


def fresh_seed(seed,j,branch):
    return int(np.random.SeedSequence([20261129,8,int(seed),int(j),int(branch)])
               .generate_state(1,dtype=np.uint64)[0]>>np.uint64(1))


def haar(x,levels=3,inverse=False):
    """Full orthonormal 2-D Haar transform, retaining every coefficient."""
    if levels==0:return x
    if x.shape[-2]%2 or x.shape[-1]%2:raise ValueError('Even image dimensions required')
    if inverse:
        h,w=x.shape[-2]//2,x.shape[-1]//2
        ll=haar(x[...,:h,:w],levels-1,True)
        lh,hl,hh=x[...,:h,w:],x[...,h:,:w],x[...,h:,w:]
        a=(ll+lh+hl+hh)/2;b=(ll-lh+hl-hh)/2
        c=(ll+lh-hl-hh)/2;d=(ll-lh-hl+hh)/2
        top=torch.stack([a,b],-1).flatten(-2)
        bottom=torch.stack([c,d],-1).flatten(-2)
        return torch.stack([top,bottom],-2).flatten(-3,-2)
    a,b,c,d=x[...,::2,::2],x[...,::2,1::2],x[...,1::2,::2],x[...,1::2,1::2]
    ll=haar((a+b+c+d)/2,levels-1)
    lh=(a-b+c-d)/2;hl=(a+b-c-d)/2;hh=(a-b-c+d)/2
    return torch.cat([torch.cat([ll,lh],-1),torch.cat([hl,hh],-1)],-2)


def transform(x,basis,inverse=False):
    if basis=='pixel':return x
    if basis!='haar':raise ValueError(basis)
    shape=x.shape
    return haar(x.reshape(*shape[:-1],3,256,256),3,inverse).reshape(shape)


def register(out):
    parent=json.loads((PARENT/'protocol.json').read_text())
    paths={f'{s}_j{r["j"]}':sha(PARENT/f'data/test/{s}_j{r["j"]}.npz') for s in SEEDS for r in ROWS}
    protocol=dict(source_sha256=sha(Path(__file__)),parent_protocol_sha256=sha(PARENT/'protocol.json'),
        parent_source_sha256=sha(ROOT/'gmmd/experiments/transition_student.py'),
        pipeline_sha256=sha(ROOT/'gmmd/pipeline.py'),checkpoint_sha256=parent['checkpoint_sha256'],
        teacher_config=parent['teacher_config'],fixed_state_sha256=paths,seeds=list(SEEDS),schedule=list(ROWS),
        fixed_cases='Four prespecified existing test-root conditions, chosen by seed order, not appearance. They were inspected in Exp7. This is per-condition fitting, not unseen-condition generalization and not a mathematical upper bound.',
        samples=dict(total=64,train=list(range(32)),val=list(range(32,48)),test=list(range(48,64)),
                     reuse='Existing4 teacher endpoints become train branches0..3;60 fresh continuations/case. No new prefixes or clean-bank generation.'),
        teacher_targets='Exact native reverse teacher from the cached fixed state; last interval uses native final mean. All fresh branch streams independent. No teacher correction inside an interval.',
        methods=list(METHODS),dimension=196608,pca=False,teacher_frozen=True,vq_frozen_and_unused=True,
        covariance='Pixel diagonal, pixel diagonal+rank4, or full3-level orthonormal Haar diagonal. Global component choice per complete state. Every covariance strictly positive.',
        fit=dict(max_iterations=40,min_iterations=6,tolerance_per_dim=1e-6,seed=20261129,
                 coordinate_floor_fraction=.05,global_floor_fraction=.001,absolute_floor=1e-6,
                 initializer='Training-only lowpass features select initial labels; all full-coordinate means/covariances fit native data. Nonzero smoothed residual factor initialization, no SVD/PCA.',
                 update='Float64 exact EM with component-specific means, diagonal noise and factor loadings. Empty components freeze at vanishing weight; no forced balance.',
                 checkpoint='Minimum held-out validation NLL for each fixed model; test never selects models/iterations. K1 mean is the same empirical training mean in every covariance family.'),
        evaluation=dict(draws=32,test_samples=16,methods='All6 direct models, frozen Exp7 K1/K4 and teacher-train resampling baseline; deterministic empirical mean is a diagnostic only.',
                        family_selection='Select one direct variant by validation conditional DINO energy, save selection before evaluating fresh test endpoints; report every fixed variant without selecting again on test.',
                        primary='Conditional feature energy against independent test endpoints; teacher32-vs-test16 sampling baseline, likelihood, multiscale mean/variance and actual images.',
                        followup_gates='Exploratory:>=25% reduction of the positive NN-K4 minus teacher-baseline energy gap; Haar minus pixel-diagonal same-K energy improvement>=0.01; K4 minus K1 same-family improvement>=0.01. Also report variance at pool scales1/4/16 to detect collapse; gates guide followups, not proofs.',
                        interpretation='Compare equal-K covariance controls and K1/K4 at fixed covariance; an improvement in local direct fit does not establish a generalizing neural model or multi-interval accelerator.',
                        root_bootstrap='Four roots, with three times grouped by root; descriptive pilot, no universal impossibility claim.'),
        maximum_new_transition_teacher_examples=236160,no_acceleration_claim=True)
    path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Frozen source/settings changed'
    else:
        B.atomic_json(path,protocol);(out/'source.py').write_bytes(Path(__file__).read_bytes())
    return protocol


def save(out,path,**values):B.atomic_npz(path,protocol_sha256=sha(out/'protocol.json'),**values)


def read(out,path):
    with np.load(path,allow_pickle=False) as a:result={k:a[k] for k in a.files}
    assert str(result['protocol_sha256'])==sha(out/'protocol.json')
    return result


def parent_case(seed,j):
    path=PARENT/f'data/test/{seed}_j{j}.npz'
    return parent_read(PARENT,path)


def collect_case(args,protocol,teacher,seed,row):
    j=row['j'];a=parent_case(seed,j);folder=args.out/f'data/{seed}/j{j}'
    reused=folder/'b0000_0004.npz'
    if not reused.exists():
        save(args.out,reused,targets=a['targets'],branches=np.arange(4),branch_seeds=a['branch_seeds'],
             reused=True,new_teacher_examples=0,parent_sha256=protocol['fixed_state_sha256'][f'{seed}_j{j}'])
    for lo in range(4,64,8):
        hi=min(lo+8,64);path=folder/f'b{lo:04d}_{hi:04d}.npz'
        if path.exists():continue
        seeds=[fresh_seed(seed,j,b) for b in range(lo,hi)]
        x=torch.as_tensor(np.repeat(a['state'],hi-lo,axis=0),device=args.device)
        gens=P.Generators(seeds,'segment',args.device)
        x,mean,n=P.fine_steps(teacher,x,row['start'],row['end'],gens,args.batch)
        target=mean if row['end']==2000 else x
        assert n==(hi-lo)*(row['end']-row['start'])
        save(args.out,path,targets=target.cpu().numpy(),branches=np.arange(lo,hi),branch_seeds=seeds,
             reused=False,new_teacher_examples=n)
        print('DIRECT COLLECT',seed,j,lo,hi,n,flush=True)


def data(out,seed,j):
    blocks=[read(out,p) for p in sorted((out/f'data/{seed}/j{j}').glob('b*.npz'))]
    ids=np.concatenate([a['branches'] for a in blocks]);np.testing.assert_array_equal(ids,np.arange(64))
    return np.concatenate([a['targets'] for a in blocks])


def expectation(x,model,latent=False):
    """Exact full-coordinate MFA log density and posterior factor moments."""
    n,d=x.shape;rank=model['loadings'].shape[-1];terms=[];moments=[]
    for w,mu,u,v in zip(model['weights'],model['means'],model['loadings'],model['noise']):
        y=x-mu
        if rank:
            matrix=torch.eye(rank,device=x.device,dtype=x.dtype)+(u.T/v)@u
            chol=torch.linalg.cholesky(matrix)
            covariance=torch.cholesky_inverse(chol)
            projected=(y/v)@u
            h=torch.cholesky_solve(projected.T,chol).T
            q=(y.square()/v).sum(1)-(projected*h).sum(1)
            ld=v.log().sum()+2*chol.diagonal().log().sum()
        else:
            covariance=x.new_empty((0,0));h=x.new_empty((n,0))
            q=(y.square()/v).sum(1);ld=v.log().sum()
        if float(q.min()) < -1e-5:raise FloatingPointError('Negative Gaussian quadratic form')
        terms.append(w.log()-.5*(d*math.log(2*math.pi)+ld+q))
        if latent:moments.append((h,covariance))
    terms=torch.stack(terms,1);logp=torch.logsumexp(terms,1)
    return logp,terms.softmax(1),moments


def maximization(x,resp,moments,floor,old):
    counts=resp.sum(0);means=[];loadings=[];noises=[]
    for k,(h,covariance) in enumerate(moments):
        if float(counts[k])<1e-8:
            means.append(old['means'][k]);loadings.append(old['loadings'][k]);noises.append(old['noise'][k]);continue
        gamma=resp[:,k];z=torch.cat([torch.ones_like(h[:,:1]) if h.shape[1] else x.new_ones((len(x),1)),h],1)
        second=z.T@(gamma[:,None]*z)
        second[1:,1:]+=counts[k]*covariance
        cross=x.T@(gamma[:,None]*z)
        coefficients=torch.linalg.solve(second,cross.T).T
        variance=(x.square().T@gamma-(coefficients*cross).sum(1))/counts[k]
        means.append(coefficients[:,0]);loadings.append(coefficients[:,1:]);noises.append(torch.maximum(variance,floor))
    # Numerical weight floor only, not a component-balance objective.
    weights=counts.clamp_min(1e-12);weights/=weights.sum()
    return dict(weights=weights,means=torch.stack(means),loadings=torch.stack(loadings),noise=torch.stack(noises))


def initialize(x,k,rank,floor,seed,features,initial_factors=None):
    rng=np.random.default_rng(seed);centres=[int(rng.integers(len(x)))]
    for _ in range(1,k):
        dist=torch.stack([(features-features[c]).square().sum(1) for c in centres]).min(0).values
        for c in centres:dist[c]=0
        centres.append(int(dist.argmax()))
    means_f=features[centres].clone()
    for _ in range(10):
        labels=torch.cdist(features,means_f).argmin(1)
        for c in range(k):
            if bool((labels==c).any()):means_f[c]=features[labels==c].mean(0)
    means=[];noises=[];loadings=[];counts=[]
    global_mean=x.mean(0);pooled=x.var(0,unbiased=False)
    for c in range(k):
        subset=x[labels==c]
        if not len(subset):subset=x[centres[c]:centres[c]+1]
        counts.append(max(1,int((labels==c).sum())))
        means.append(subset.mean(0));noises.append(torch.maximum(subset.var(0,unbiased=False),floor))
        if rank:
            u=initial_factors.clone() if initial_factors is not None else .1*(x[(np.arange(rank)+c)%len(x)]-global_mean).T
        else:u=x.new_empty((x.shape[1],0))
        loadings.append(u)
    weights=x.new_tensor(counts);weights/=weights.sum()
    return dict(weights=weights,means=torch.stack(means),noise=torch.stack(noises),loadings=torch.stack(loadings))


def fit_model(x,val,initial,floor,config):
    model={k:v.clone() for k,v in initial.items()};history=[];best=None;best_val=float('inf');previous=None
    for iteration in range(config['max_iterations']+1):
        ll,resp,moments=expectation(x,model,True)
        vl=expectation(val,model)[0]
        train=float(ll.mean()/x.shape[1]);vnll=-float(vl.mean()/x.shape[1])
        history.append(dict(iteration=iteration,train_loglik_per_dim=train,val_nll_per_dim=vnll))
        if previous is not None and train<previous-1e-7:raise FloatingPointError(f'EM decreased {train-previous}')
        if vnll<best_val:
            best_val=vnll;best={k:v.detach().clone() for k,v in model.items()};best_iteration=iteration
        if iteration==config['max_iterations']:break
        if iteration>=config['min_iterations'] and previous is not None and train-previous<config['tolerance_per_dim']:break
        previous=train;model=maximization(x,resp,moments,floor,model)
    return best,dict(history=history,selected_iteration=best_iteration,selected_val_nll_per_dim=best_val,
                     reached_iteration=iteration,monotonic=True)


@torch.no_grad()
def fit_case(args,protocol,seed,row):
    j=row['j'];a=parent_case(seed,j);targets=data(args.out,seed,j)
    x=torch.as_tensor((targets-a['baseline'])/a['scales'][2],device=args.device,dtype=torch.float64).flatten(1)
    train=x[:32];features=F.avg_pool2d(train.reshape(32,3,256,256),16).flatten(1)
    factors=F.interpolate(F.avg_pool2d((train[:4]-train.mean(0)).reshape(4,3,256,256),8),size=(256,256),mode='bilinear',align_corners=False).flatten(1).T*.1
    for method in METHODS:
        path=args.out/f'models/{seed}/j{j}/{method}.npz'
        if path.exists():continue
        basis='haar' if method.startswith('haar') else 'pixel';k=int(method[-1]);rank=4 if 'factor' in method else 0
        values=transform(x,basis);tr,va=values[:32],values[32:48]
        cfg=protocol['fit'];variance=tr.var(0,unbiased=False)
        floor=torch.maximum(cfg['coordinate_floor_fraction']*variance,variance.new_full(variance.shape,max(cfg['absolute_floor'],cfg['global_floor_fraction']*float(variance.mean()))))
        initial=initialize(tr,k,rank,floor,cfg['seed']+seed+j,features,factors if rank else None)
        before=time.perf_counter();model,meta=fit_model(tr,va,initial,floor,cfg)
        if k==1:torch.testing.assert_close(model['means'][0],tr.mean(0),rtol=1e-7,atol=1e-7)
        save(args.out,path,**{key:v.cpu().numpy() for key,v in model.items()},floor=floor.cpu().numpy(),
             basis=basis,method=method,seed=seed,j=j,metadata_json=json.dumps(meta),
             parent_sha256=protocol['fixed_state_sha256'][f'{seed}_j{j}'])
        print('DIRECT FIT',seed,j,method,'selected',meta['selected_iteration'],'val',meta['selected_val_nll_per_dim'],'seconds',round(time.perf_counter()-before,1),flush=True)


def sample(model,n,seed,device='cpu'):
    rng=np.random.default_rng(seed);prob=np.asarray(model['weights'],float);prob/=prob.sum()
    labels=rng.choice(len(prob),n,p=prob)
    noise=rng.standard_normal((n,model['means'].shape[1]))*np.sqrt(model['noise'][labels])
    if model['loadings'].shape[-1]:noise+=np.einsum('ndr,nr->nd',model['loadings'][labels],rng.standard_normal((n,model['loadings'].shape[-1])))
    values=torch.as_tensor(model['means'][labels]+noise,device=device,dtype=torch.float64)
    return transform(values,str(model['basis']),True).cpu().numpy(),labels


def run(args,protocol):
    seed=SEEDS[args.case];teacher=load_teacher(protocol,args.device)
    started=time.perf_counter()
    for row in ROWS:
        collect_case(args,protocol,teacher,seed,row)
        fit_case(args,protocol,seed,row)
    folder=args.out/f'data/{seed}'
    paths=list(folder.glob('j*/b*.npz'))+list((args.out/f'models/{seed}').glob('j*/*.npz'))
    count=sum(int(read(args.out,p)['new_teacher_examples']) for p in folder.glob('j*/b*.npz'))
    B.atomic_json(args.out/f'case{args.case}_complete.json',dict(completed=True,seed=seed,new_teacher_examples=count,
        seconds=time.perf_counter()-started,files_sha256={str(p.relative_to(args.out)):sha(p) for p in paths},
        protocol_sha256=sha(args.out/'protocol.json')))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','run'])
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--device',default='cuda')
    p.add_argument('--case',type=int,choices=range(4),default=0);p.add_argument('--batch',type=int,default=8)
    args=p.parse_args();protocol=register(args.out)
    if args.mode=='register':print(json.dumps(protocol,indent=2));return
    setup(args.device);status=dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    path=args.out/f'execution_case{args.case}.json';B.atomic_json(path,status)
    try:run(args,protocol);status['status']='complete'
    except Exception as e:
        status.update(status='failed',error=repr(e));B.atomic_json(path,status);raise
    status['completed_utc']=datetime.now(timezone.utc).isoformat();B.atomic_json(path,status)


if __name__=='__main__':main()
