"""Train-only local noise-correlation update for existing conditional MFA GMMs.

Means, weights, factor loadings and every marginal noise variance stay fixed.
Only residual-noise correlations within3x4x4 VQ blocks are fitted. This is a
covariance refinement, not a new joint EM convergence claim.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular,cho_factor,cho_solve
from scipy.special import logsumexp

from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.latent_joint_mfa import expectation
from gmmd.experiments.latent_local_covariance import spatial_blocks
from gmmd.experiments.multistep_gmm_handoff import OUT as SOURCE
from gmmd.experiments.multistep_gmm_warmstart import DIM,condition,rng_seed

OUT=ROOT/'outputs/exp6_conditional_local_covariance_2026-11-27'


def draw_local(model,observation,seeds,interval,m=4,amplitude=1.):
    weights,means,factors,noise,_=condition(model,observation)
    samples,components=[],[]
    for b,seed in enumerate(seeds):
        rng=np.random.default_rng(rng_seed(seed,interval,10))
        comp=rng.choice(len(weights[b]),m,p=weights[b])
        eps=rng.standard_normal((m,observation.shape[1]))
        for ids,factor in zip(model['blocks'],model['local_factors']):
            eps[:,ids]=eps[:,ids]@factor.T
        eps*=np.sqrt(noise)
        h=rng.standard_normal((m,factors.shape[-1]))
        for i,k in enumerate(comp):eps[i]+=h[i]@factors[k].T
        samples.append(observation[b]+means[b,comp]+amplitude*eps)
        components.append(comp)
    return np.asarray(samples),np.asarray(components),weights


def whiten(values,noise,blocks,factors):
    # values:(N,D); R=diag(sqrt(noise)) blockdiag(L L^T) diag(sqrt(noise)).
    result=np.empty_like(values,dtype=float)
    for ids,factor in zip(blocks,factors):
        result[:,ids]=solve_triangular(factor,(values[:,ids]/np.sqrt(noise[ids])).T,lower=True).T
    return result


def conditional_logpdf(model,observation,target):
    weights,means,factors,noise,_=condition(model,observation)
    ld=np.log(noise).sum()+2*sum(np.log(np.diag(f)).sum() for f in model['local_factors'])
    terms=[];dim=observation.shape[1]
    for k in range(len(model['weights'])):
        a=whiten(factors[k].T,noise,model['blocks'],model['local_factors']).T
        cf=cho_factor(np.eye(a.shape[1])+a.T@a,lower=True)
        y=whiten(target-observation-means[:,k],noise,model['blocks'],model['local_factors'])
        projected=y@a
        quadratic=np.square(y).sum(1)-(projected*cho_solve(cf,projected.T).T).sum(1)
        logdet=ld+2*np.log(np.diag(cf[0])).sum()
        terms.append(np.log(np.maximum(weights[:,k],np.finfo(float).tiny))-.5*(dim*np.log(2*np.pi)+logdet+quadratic))
    return logsumexp(np.stack(terms,axis=1),axis=1)


def fit_noise_correlations(joint,model,blocks,shrinkage=.1):
    _,responsibilities,moments=expectation(joint,model)
    dim=joint.shape[1]//2;noise=model['noise'][dim:]
    covariances=np.zeros((len(blocks),blocks.shape[1],blocks.shape[1]))
    for k,(h,cov) in enumerate(moments):
        loading=model['loadings'][k,dim:]
        residual=(joint[:,dim:]-model['means'][k,dim:]-h@loading.T)/np.sqrt(noise)
        standardized_loading=loading/np.sqrt(noise[:,None])
        gamma=responsibilities[:,k];mass=gamma.sum()
        for b,ids in enumerate(blocks):
            e=residual[:,ids];w=standardized_loading[ids]
            covariances[b]+=(e.T@(gamma[:,None]*e)+mass*(w@cov@w.T))/len(joint)
    factors=[]
    for covariance in covariances:
        scale=np.sqrt(np.maximum(np.diag(covariance),1e-12))
        correlation=covariance/scale[:,None]/scale[None]
        correlation=(1-shrinkage)*correlation+shrinkage*np.eye(len(correlation))
        correlation=(correlation+correlation.T)/2
        np.testing.assert_allclose(np.diag(correlation),1.,atol=1e-12)
        factors.append(np.linalg.cholesky(correlation))
    return np.asarray(factors)


def fit(out):
    source_protocol=json.loads((SOURCE/'protocol.json').read_text())
    protocol=dict(code_sha256=sha(Path(__file__)),source_protocol_sha256=sha(SOURCE/'protocol.json'),
        models={str(r['j']):sha(SOURCE/f'models/j{r["j"]:02d}/mfa.npz') for r in source_protocol['schedule']},
        side=4,shrinkage=.1,dimension=DIM,pca=False,
        training='768 training pairs only. Expected residual-noise second moments under saved joint-MFA responsibilities/factor posteriors; per-location3x4x4 block correlations, normalized diagonal and fixed10% identity shrinkage.',
        fixed='Means, weights, factor loadings and coordinate noise variances remain unchanged. Full-dimensional positive-definite GMM; not joint EM refitting.',
        validation='Conditional held-out log-likelihood on128 saved validation conditions, no selection on test.',
        no_teacher_calls=True,no_new_images=True)
    path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:
        B.atomic_json(path,protocol);(out/'source.py').write_bytes(Path(__file__).read_bytes())
    cache=read_npz(B.OUT/'cache/vq_f4.npz')['latents'].reshape(1024,-1).astype(float)
    train=np.asarray(source_protocol['train_ids']);val=np.asarray(source_protocol['val_ids'])
    clean=(cache-cache[train].mean(0))/np.sqrt(cache[train].var(0).mean())
    blocks=spatial_blocks((3,64,64),4);rows=[]
    for row in source_protocol['schedule']:
        j=row['j'];model_path=out/f'models/j{j:02d}/local_mfa.npz'
        if model_path.exists():
            with np.load(model_path) as m:
                assert str(m['protocol_sha256'])==sha(path)
                rows.append(json.loads(str(m['metadata_json'])))
            continue
        old=read_npz(SOURCE/f'models/j{j:02d}/mfa.npz')
        model={k:old[k] for k in ('weights','means','loadings','noise')}
        data={split:np.concatenate([read_npz(p)['codes'] for p in sorted((SOURCE/f'conditioning/j{j:02d}').glob(f'{split}_*.npz'))]).astype(float) for split in ('train','val')}
        residual=clean[train]-data['train'];joint=np.concatenate([data['train'],residual],axis=1)
        local_factors=fit_noise_correlations(joint,model,blocks,.1)
        model.update(blocks=blocks,local_factors=local_factors)
        meta=dict(interval=j,side=4,shrinkage=.1,
                  offdiagonal_correlation_rms=float(np.sqrt(np.mean([(f@f.T-np.eye(len(f)))**2 for f in local_factors]))))
        for split,ids in [('train',train),('val',val)]:
            c=data[split];target=clean[ids]
            base=(expectation(np.concatenate([c,target-c],axis=1),model)[0]-condition(model,c)[-1])/DIM
            local=conditional_logpdf(model,c,target)/DIM
            meta[split+'_diagonal_conditional_ll']=float(base.mean())
            meta[split+'_local_conditional_ll']=float(local.mean())
        B.atomic_npz(model_path,**model,train_ids=train,metadata_json=json.dumps(meta),protocol_sha256=sha(path))
        B.atomic_json(model_path.with_name('fit.json'),meta);rows.append(meta)
        print('LOCAL FIT',json.dumps(meta),flush=True)
    B.atomic_json(out/'fit_complete.json',dict(completed=True,models=rows,protocol_sha256=sha(path)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT);args=p.parse_args()
    state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(args.out/'execution.json',state)
    try:fit(args.out);state['status']='complete'
    except Exception as error:
        state.update(status='failed',error=repr(error));B.atomic_json(args.out/'execution.json',state);raise
    state['completed_utc']=datetime.now(timezone.utc).isoformat();B.atomic_json(args.out/'execution.json',state)


if __name__=='__main__':main()
