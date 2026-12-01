"""Bounded GMM temperature and global low-rank covariance controls.

All coordinates, component means and mixture weights are retained. Factor
correlations are fitted to pooled training residuals; this is not joint MFA EM.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import Engine, read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha, stats
from gmmd.experiments.latent_local_covariance import BASE, OUT as LOCAL, assignments, mosaic

OUT=ROOT/'outputs/exp6_vq_gmm_temperature_factor_em_n1024'
SPECS={f'{family}_t{int(100*t):03d}':dict(family=family,temperature=t)
       for family in ['diag','local4'] for t in [.25,.5,1.]}
SPECS.update({f'factor_r{r}':dict(family='factor',rank=r,temperature=1.) for r in [8,16]})


def fit_factors(residual,rank,max_iter=100,tol=1.,seed=20261117,noise_floor=.01):
    from scipy.linalg import cho_factor,cho_solve
    from sklearn.utils.extmath import randomized_svd
    start=time.perf_counter()
    n,dim=residual.shape
    centre=residual.mean(0);x=residual-centre;variance=np.square(x).mean(0)
    floor=np.maximum(noise_floor*variance,1e-10)
    # SVD initializes loadings only. All D coordinates and their noise remain.
    _,s,vt=randomized_svd(x,n_components=rank,n_iter=7,random_state=seed)
    loading=vt.T*np.sqrt(np.maximum(np.square(s)/n-.5*variance.mean(),1e-8))
    psi=np.maximum(variance-np.square(loading).sum(1),floor)

    def posterior(w,d):
        small=np.eye(rank)+(w.T/d)@w
        cf=cho_factor(small,lower=True)
        cov=cho_solve(cf,np.eye(rank))
        projected=x@(w/d[:,None])
        means=cho_solve(cf,projected.T).T
        logdet=np.log(d).sum()+2*np.log(np.diag(cf[0])).sum()
        ll=-.5*(n*(dim*np.log(2*np.pi)+logdet+(variance/d).sum())-(projected*means).sum())
        return float(ll),means,cov

    ll,means,cov=posterior(loading,psi);history=[ll];converged=False
    for iteration in range(max_iter):
        cross=x.T@means;second=n*cov+means.T@means
        new_loading=np.linalg.solve(second,cross.T).T
        new_psi=np.maximum(variance-(new_loading*cross).sum(1)/n,floor)
        new_ll,new_means,new_cov=posterior(new_loading,new_psi)
        gain=new_ll-ll
        if gain < -1e-5:
            raise FloatingPointError(f'Exact FA EM likelihood decreased by {gain}')
        history.append(new_ll)
        loading,psi,ll,means,cov=new_loading,new_psi,new_ll,new_means,new_cov
        if gain<tol:
            converged=True;break
    # Correlation normalization preserves baseline component marginal variances.
    loadings=loading;noise=psi
    scale=np.sqrt(np.square(loadings).sum(1)+noise)
    u=loadings/scale[:,None];d=noise/np.square(scale)
    assert np.isfinite(u).all() and np.isfinite(d).all() and (d>0).all()
    np.testing.assert_allclose(np.square(u).sum(1)+d,1.,atol=1e-12)
    row=dict(rank=rank,fit_cpu_s=time.perf_counter()-start,iterations=iteration+1,
             converged=converged,loglik_history=history,last_loglik_gain=history[-1]-history[-2],
             monotonic_loglik=bool(np.diff(history).min()>=-1e-5),
             warnings=[] if converged else ['Reached bounded EM iteration limit; not converged'],
             noise_floor_fraction=noise_floor,normalized_noise=stats(d),
             parameter_bytes=int(u.nbytes+d.nbytes),residual_mean_norm=float(np.linalg.norm(centre)))
    return dict(loadings=u,noise=d,residual_center=centre,metadata_json=json.dumps(row))


def sample(fit,spec,n,seed,local=None,factor=None):
    """Amplitude scales standard deviations, so covariance scales by t squared."""
    rng=np.random.default_rng(seed)
    comp=rng.choice(len(fit['weights']),n,p=fit['weights'])
    eps=rng.standard_normal((n,fit['means'].shape[1]))
    family=spec['family']
    if family=='local4':
        for ids,l in zip(local['blocks'],local['factors']):
            eps[:,ids]=eps[:,ids]@l.T
    elif family=='factor':
        h=rng.standard_normal((n,factor['loadings'].shape[1]))
        eps=eps*np.sqrt(factor['noise'])+h@factor['loadings'].T
    elif family!='diag':
        raise ValueError(family)
    delta=eps*np.sqrt(fit['covariances'][comp])
    return fit['means'][comp]+delta*spec['temperature'],comp


def mixture_logpdf(x,fit,loadings=None,noise=None):
    """Woodbury evaluation: never allocate a D-by-D covariance."""
    from scipy.linalg import solve_triangular
    from scipy.special import logsumexp
    dim=fit['means'].shape[1]
    if loadings is not None:
        small=np.eye(loadings.shape[1])+(loadings.T/noise)@loadings
        chol=np.linalg.cholesky(small)
        logdet=np.log(noise).sum()+2*np.log(np.diag(chol)).sum()
    terms=[]
    for w,m,v in zip(fit['weights'],fit['means'],fit['covariances']):
        y=(x-m)/np.sqrt(v)
        if loadings is None:
            q=np.square(y).sum(1);ld=0.
        else:
            projected=(y/noise)@loadings
            solved=solve_triangular(chol,projected.T,lower=True)
            q=(np.square(y)/noise).sum(1)-np.square(solved).sum(0)
            ld=logdet
        assert q.min()>-1e-5
        terms.append(np.log(w)-.5*(dim*np.log(2*np.pi)+np.log(v).sum()+ld+q))
    return logsumexp(np.stack(terms,axis=1),axis=1)


def diversity(features):
    # Mean squared distance across all distinct pairs, without an N-by-N array.
    return float(2*np.var(features,axis=0,ddof=1).sum())


class Study:
    def __init__(self,args):
        self.args=args;self.out=args.out;self.engine=None
        self.base=args.source/'models'/BASE
        self.fit=read_npz(self.base/'gmm.npz')
        self.local=read_npz(args.local/'models/block4/correlations.npz')
        protocol=dict(source=str(args.source),local=str(args.local),
            source_protocol_sha256=sha(args.source/'protocol.json'),
            base_model_sha256=sha(self.base/'gmm.npz'),
            local_model_sha256=sha(args.local/'models/block4/correlations.npz'),
            latent_cache_sha256=sha(args.source/'cache/vq_f4.npz'),
            representation='Frozen VQ f4 prequant codes; quantize on decode; 12288 coordinates; no PCA',
            n_train=768,n_val=128,n_test=128,K=16,specs=SPECS,
            covariance_fit='Exact EM for shared pooled FA correlations; monotonic likelihood guard; fixed original component means/weights/marginal variances; not joint MFA EM',
            factor_fit=dict(max_iter=100,tol=1.,seed=20261117,noise_floor=.01),
            amplitude='0.25/0.5/1 multiply standard deviations; covariance multiplier t^2',
            val_seed=710001,test_seeds=[720001,720002,720003],n_generated=128,
            selection='Min validation DINO MMD2 separately within diag temperatures, local4 temperatures, and factor ranks. Diversity is reported, not optimized on test.',
            heldout='Original test128 reused and previously inspected; not a fresh blind test',
            no_teacher_generation=True,no_encoding=True,no_student_training=True)
        path=self.out/'protocol.json'
        if path.exists():
            old=json.loads(path.read_text())
            assert {k:v for k,v in old.items() if k not in ['source','local']}=={
                k:v for k,v in protocol.items() if k not in ['source','local']},'Changed protocol'
            protocol=old
        else:
            B.atomic_json(path,protocol)
        self.protocol=protocol
        cache=read_npz(args.source/'cache/vq_f4.npz')
        self.shape=cache['latents'].shape[1:];codes=cache['latents'].reshape(1024,-1).astype(float)
        assert self.shape==(3,64,64)
        self.train=self.fit['train_ids']
        splits=json.loads((args.source/'protocol.json').read_text())['splits']
        self.splits={k:np.asarray(v) for k,v in splits.items()}
        np.testing.assert_array_equal(self.train,B.nested_order(self.splits['train']))
        self.mean=codes[self.train].mean(0)
        self.scale=float(np.sqrt(codes[self.train].var(0).mean()))
        self.data=(codes-self.mean)/self.scale

    def ensure_engine(self):
        if self.engine is not None:return
        self.engine=Engine(SimpleNamespace(out=self.args.source,device=self.args.device,batch=self.args.batch))
        self.engine.load('vq_f4')
        import torch
        B.atomic_json(self.out/f'runtime_{os.environ.get("SLURM_JOB_ID","interactive")}.json',dict(
            gpu=torch.cuda.get_device_name() if self.args.device.startswith('cuda') else 'CPU',torch=torch.__version__,batch=self.args.batch,
            job=os.environ.get('SLURM_JOB_ID'),code_sha256=sha(Path(__file__)),precision='fp32; TF32 disabled'))

    def factors(self,rank):
        path=self.out/'models'/f'factor_r{rank}'/'factors.npz'
        if path.exists():
            a=read_npz(path)
            assert str(a['protocol_sha256'])==sha(self.out/'protocol.json')
            return a
        label=assignments(self.data[self.train],self.fit)
        residual=(self.data[self.train]-self.fit['means'][label])/np.sqrt(self.fit['covariances'][label])
        a=fit_factors(residual,rank,**self.protocol['factor_fit'])
        row=json.loads(a['metadata_json'])
        for split,ids in [('train',self.train),('val',self.splits['val'])]:
            row[f'{split}_loglik_per_dim']=float(mixture_logpdf(
                self.data[ids],self.fit,a['loadings'],a['noise']).mean()/12288)
        a['metadata_json']=json.dumps(row)
        B.atomic_npz(path,**a,train_ids=self.train,protocol_sha256=sha(self.out/'protocol.json'))
        B.atomic_json(path.with_name('fit.json'),row)
        print('FIT',rank,{k:v for k,v in row.items() if k!='loglik_history'},flush=True)
        return read_npz(path)

    def fit_all(self):
        for r in [8,16]:self.factors(r)
        baseline={split:float(mixture_logpdf(self.data[ids],self.fit).mean()/12288)
                  for split,ids in [('train',self.train),('val',self.splits['val'])]}
        B.atomic_json(self.out/'fit_complete.json',dict(completed=True,baseline_loglik_per_dim=baseline,
                      protocol_sha256=sha(self.out/'protocol.json')))

    def evaluate_features(self,a,split):
        ids=self.splits[split];engine=self.engine
        result={key:dict(mmd2=D.mmd2_unbiased(a[key],ref[ids],engine.bandwidth[key]),
                        swd=D.sliced_wasserstein(a[key],ref[ids],128,seed=725)['mean'],
                        pairwise_sq_distance=diversity(a[key]),
                        diversity_ratio=diversity(a[key])/diversity(ref[ids]))
                for key,ref in [('dino',engine.original),('pixel',engine.pixel)]}
        unit=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
        f=unit(a['dino']);cos=f@unit(engine.original[self.train]).T
        nearest=self.train[cos.argmax(1)]
        gap=(f@unit(engine.original[self.train[:128]]).T).max(1)-(f@unit(engine.original[ids]).T).max(1)
        result.update(nearest_train_cosine=stats(cos.max(1)),matched_nn_gap=stats(gap),
                      unique_nearest_training_images=len(set(nearest.tolist())),
                      fraction_train_cosine_above_099=float((cos.max(1)>.99).mean()))
        return result,nearest

    def evaluate(self,tag,split,seed,smoke=False):
        spec=SPECS[tag];folder=self.out/'models'/tag
        path=folder/f'{split}_seed{seed}.npz';result_path=path.with_suffix('.json')
        if result_path.exists() and not smoke:return json.loads(result_path.read_text())
        self.ensure_engine()
        # Baseline t=1 generations are exact saved arrays, never decoded again.
        reused=spec['temperature']==1. and spec['family'] in ['diag','local4']
        if reused:
            origin=self.base if spec['family']=='diag' else self.args.local/'models/block4'
            a=read_npz(origin/path.name);original_ev=json.loads(str(a['evaluation_json']))
            result,nearest=self.evaluate_features(a,split)
            result.update(seed=seed,n_generated=128,n_reference=128,reused_from=str(origin/path.name),
                          costs_ms=original_ev['costs_ms'])
            B.atomic_json(result_path,result)
            return result
        factor=self.factors(spec['rank']) if spec['family']=='factor' else None
        start=time.perf_counter()
        z,comp=sample(self.fit,spec,128,seed,self.local,factor)
        draw_ms=1000*(time.perf_counter()-start)/128
        z=z*self.scale+self.mean
        pieces=[]
        for lo,hi in [(0,8),(8,128)]:
            if smoke and lo==8:break
            part=folder/f'{split}_seed{seed}_part{lo:03d}_{hi:03d}.npz'
            if part.exists():
                p=read_npz(part);assert str(p['protocol_sha256'])==sha(self.out/'protocol.json')
            else:
                y,ms=B.decode(self.engine.model,z[lo:hi],self.shape,self.args.device,self.args.batch)
                f=self.engine.features(y)
                B.atomic_npz(part,images=np.clip(y*255,0,255).astype(np.uint8),dino=f['dino'],pixel=f['pixel'],
                             components=comp[lo:hi],decode_ms=ms,draw_ms=draw_ms,
                             protocol_sha256=sha(self.out/'protocol.json'))
                p=read_npz(part)
                print('DECODE',tag,split,seed,lo,hi,flush=True)
            np.testing.assert_array_equal(p['components'],comp[lo:hi]);pieces.append(p)
        if smoke:
            assert np.isfinite(pieces[0]['dino']).all()
            return dict(passed=True,tag=tag,n=8,reused_in_full_validation=True)
        a={key:np.concatenate([p[key] for p in pieces]) for key in ['images','dino','pixel','components']}
        result,nearest=self.evaluate_features(a,split)
        result.update(seed=seed,n_generated=128,n_reference=128,
                      costs_ms=dict(draw_cpu=draw_ms,decode_gpu=sum(float(p['decode_ms'])*len(p['images']) for p in pieces)/128))
        B.atomic_npz(path,**a,nearest_training_ids=nearest,evaluation_json=json.dumps(result),
                     protocol_sha256=sha(self.out/'protocol.json'))
        B.atomic_json(result_path,result)
        mosaic([a['images'][:8]/255,self.engine.images[nearest[:8]]/255],path.with_suffix('.png'),
               [f'{tag}: generated {split}','Nearest training images (not generated)'])
        print('EVALUATE',tag,split,seed,result['dino'],flush=True)
        return result

    def smoke(self):
        rows=[self.evaluate(tag,'val',710001,smoke=True) for tag in ['diag_t050','factor_r8']]
        B.atomic_json(self.out/'smoke_complete.json',dict(passed=True,rows=rows))

    def cpu_smoke(self):
        """Four distinct-seed forward checks while GPU jobs await resources."""
        path=self.out/'cpu_smoke_complete.json'
        if path.exists():return
        assert self.args.device=='cpu'
        self.ensure_engine();images=[];rows=[]
        for tag in ['diag_t050','factor_r8']:
            spec=SPECS[tag]
            factor=self.factors(8) if spec['family']=='factor' else None
            z,comp=sample(self.fit,spec,2,799001,self.local,factor)
            y,ms=B.decode(self.engine.model,z*self.scale+self.mean,self.shape,'cpu',2)
            f=self.engine.features(y)
            assert np.isfinite(y).all() and np.isfinite(f['dino']).all()
            B.atomic_npz(self.out/'cpu_smoke'/f'{tag}.npz',images=np.clip(y*255,0,255).astype(np.uint8),
                         dino=f['dino'],components=comp,seed=799001,decode_cpu_ms=ms)
            images.append(y);rows.append(dict(tag=tag,n=2,decode_cpu_ms=ms))
        mosaic(images,self.out/'cpu_smoke/comparison.png',['CPU forward check: '+r['tag'] for r in rows])
        B.atomic_json(path,dict(passed=True,rows=rows,seed=799001,
            purpose='Forward/finite-value check only, not a quality evaluation or GPU smoke test',
            distinct_from_validation_and_test_seeds=True))

    def validate(self):
        path=self.out/'validation_complete.json'
        if path.exists():return
        rows={tag:self.evaluate(tag,'val',710001) for tag in SPECS}
        groups={family:[tag for tag,spec in SPECS.items() if spec['family']==family]
                for family in ['diag','local4','factor']}
        selected={group:min(tags,key=lambda tag:rows[tag]['dino']['mmd2']) for group,tags in groups.items()}
        B.atomic_json(path,dict(models=rows,groups=groups,selected=selected,
                               protocol_sha256=sha(self.out/'protocol.json')))
        print('VALIDATION LOCKED',selected,flush=True)

    def test(self):
        path=self.out/'test_complete.json'
        if path.exists():return
        selection=self.out/'validation_complete.json';selection_hash=sha(selection)
        selected=json.loads(selection.read_text())['selected'];rows={}
        for tag in sorted(set(selected.values())):
            runs=[self.evaluate(tag,'test',seed) for seed in self.protocol['test_seeds']]
            summary={key:{metric:stats([r[key][metric] for r in runs])
                          for metric in ['mmd2','swd','diversity_ratio']}
                     for key in ['dino','pixel']}
            rows[tag]=dict(runs=runs,summary=summary)
        assert selection_hash==sha(selection)
        B.atomic_json(path,dict(models=rows,selected=selected,selection_sha256=selection_hash,
                               protocol_sha256=sha(self.out/'protocol.json')))


def saved_batch(out,source,local,tag,split,seed):
    spec=SPECS[tag]
    if spec['temperature']==1. and spec['family'] in ['diag','local4']:
        folder=source/'models'/BASE if spec['family']=='diag' else local/'models/block4'
    else:folder=out/'models'/tag
    return read_npz(folder/f'{split}_seed{seed}.npz')


def report(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=args.out;val=json.loads((out/'validation_complete.json').read_text())
    test=json.loads((out/'test_complete.json').read_text())
    assert test['selection_sha256']==sha(out/'validation_complete.json')
    folder=out/'report';folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for family,color in [('diag','#777777'),('local4','#327c9b')]:
        tags=[f'{family}_t{int(t*100):03d}' for t in [.25,.5,1.]]
        for ax,metric in zip(axes,['mmd2','swd','diversity_ratio']):
            ax.plot([.25,.5,1.],[val['models'][t]['dino'][metric] for t in tags],'-o',label=family,color=color)
            ax.set_xlabel('Noise amplitude (standard deviation multiplier)');ax.set_ylabel('Validation DINO '+metric)
    for ax in axes:ax.legend();ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(folder/'temperature.png',dpi=180);plt.close(fig)
    tags=['diag_t025','diag_t050','diag_t100','local4_t025','local4_t050','local4_t100','factor_r8','factor_r16']
    mosaic([saved_batch(out,args.source,args.local,t,'val',710001)['images'][:8]/255 for t in tags],
           folder/'validation_samples.png',tags)
    for family in ['diag','local4']:
        subset=[t for t in tags if t.startswith(family+'_')]
        mosaic([saved_batch(out,args.source,args.local,t,'val',710001)['images'][:8]/255 for t in subset],
               folder/f'temperature_{family}.png',subset)
    subset=['diag_t100','local4_t100','factor_r8','factor_r16']
    mosaic([saved_batch(out,args.source,args.local,t,'val',710001)['images'][:8]/255 for t in subset],
           folder/'factor_comparison.png',subset)
    test_tags=['diag_t100','local4_t100',*sorted(set(test['selected'].values()))]
    test_tags=list(dict.fromkeys(test_tags))
    mosaic([saved_batch(out,args.source,args.local,t,'test',720001)['images'][:8]/255 for t in test_tags],
           folder/'test_samples.png',test_tags)
    lines=['# VQ GMM: temperature and global factor covariance','',
      'All12,288 coordinates are retained. VQ is frozen. K=16, component weights and means remain fixed. '
      'No teacher generation, encoding or student training was performed.','',
      '## Purpose and definitions','',
      'Temperature here is a standard deviation multiplier:0.5 means one-quarter of the covariance. '
      'This deliberately changes the fitted distribution and may improve apparent quality by reducing diversity. '
      'Temperature1 diagonal/local4 arrays are reused exactly.','',
      'Factor8/16 fit shared correlations from pooled hard-assigned training residuals using exact factor-analysis EM with a monotonic-likelihood guard. '
      'A positive diagonal residual retains variation in every coordinate. Correlations are normalized to '
      'preserve original component coordinate variances. This is a covariance extension, not joint mixture-of-factor-analyzers EM. '
      'It is still a GMM, with global within-component correlations and full-dimensional Gaussian support.','',
      '[Factor-analysis mixtures reference](https://www.cs.toronto.edu/~hinton/absps/tr-96-1.pdf)','',
      '## Validation (128 samples /128 references)','',
      '| Model | MMD² ↓ | SWD ↓ | DINO diversity / teacher | NN train cosine | Unique nearest training IDs |',
      '|---|---:|---:|---:|---:|---:|']
    for tag in tags:
        r=val['models'][tag]
        lines.append(f"| {tag} | {r['dino']['mmd2']:.5f} | {r['dino']['swd']:.4f} | {r['dino']['diversity_ratio']:.3f} | "
                     f"{r['nearest_train_cosine']['mean']:.3f} | {r['unique_nearest_training_images']} |")
    lines.extend(['','Diversity is mean squared pairwise feature distance divided by the same quantity in teacher references. '
                  'A ratio near1 is not sufficient to establish good image quality. Nearest-training similarity is not a copy detector.','',
                  '![Temperature controls](report/temperature.png)','',
                  '![First eight validation draws; same seeds, no selection of examples](report/validation_samples.png)','',
                  '## Locked validation choices and test','',str(test['selected']),'',
                  '| Selected model | Test MMD² mean ± MC SD | SWD | Diversity / teacher |',
                  '|---|---:|---:|---:|'])
    for tag,row in test['models'].items():
        d=row['summary']['dino']
        lines.append(f"| {tag} | {d['mmd2']['mean']:.5f} ± {d['mmd2']['sd']:.5f} | {d['swd']['mean']:.4f} | {d['diversity_ratio']['mean']:.3f} |")
    lines.extend(['','![First eight independent test draws](report/test_samples.png)','',
                  '## Factor fitting diagnostics','',
                  '| Rank | Fit CPU s | Iterations | Converged | Train loglik/dim | Validation loglik/dim |',
                  '|---|---:|---:|---|---:|---:|'])
    for rank in [8,16]:
        r=json.loads((out/'models'/f'factor_r{rank}'/'fit.json').read_text())
        lines.append(f"| {rank} | {r['fit_cpu_s']:.2f} | {r['iterations']} | {r['converged']} | "
                     f"{r['train_loglik_per_dim']:.5f} | {r['val_loglik_per_dim']:.5f} |")
    lines.extend(['','## Inference costs','',
                  '| Selected model | CPU draw ms/image | GPU decode ms/image |','|---|---:|---:|'])
    for tag,row in test['models'].items():
        lines.append(f"| {tag} | {np.mean([r['costs_ms']['draw_cpu'] for r in row['runs']]):.3f} | "
                     f"{np.mean([r['costs_ms']['decode_gpu'] for r in row['runs']]):.3f} |")
    lines.extend(['','Timings exclude feature extraction, metrics, transfers and I/O. GPU/model versions are in runtime JSON.','',
                  'The existing train768/val128/test128 split is reused. The test set was inspected previously, not a new blind test. '
                  'Selection uses validation MMD² in three predefined groups. SD is generation randomness over three batches, '
                  'not dataset uncertainty. Diversity/visual inspection must accompany MMD². No diffusion acceleration is yet established.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('REPORT COMPLETE',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','cpu-smoke','smoke','all','report'])
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--source',type=Path,default=B.OUT)
    p.add_argument('--local',type=Path,default=LOCAL);p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=4);args=p.parse_args()
    if args.stage=='cpu-smoke':args.device='cpu'
    path=args.out/'execution.json'
    state=json.loads(path.read_text()) if path.exists() else {}
    state['status']=args.stage+'_running'
    state.setdefault('stages',{})[args.stage]=dict(job=os.environ.get('SLURM_JOB_ID','interactive'),
                                                started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path,state)
    try:
        if args.stage=='report':report(args)
        else:
            study=Study(args)
            if args.stage=='fit':study.fit_all()
            elif args.stage=='cpu-smoke':study.cpu_smoke()
            elif args.stage=='smoke':study.smoke()
            else:
                study.smoke();study.validate();study.test();report(args)
    except Exception as error:
        state.update(status=args.stage+'_failed',error=repr(error));B.atomic_json(path,state);raise
    state['status']=args.stage+'_complete'
    state['stages'][args.stage]['completed_utc']=datetime.now(timezone.utc).isoformat()
    B.atomic_json(path,state)


if __name__=='__main__':main()
