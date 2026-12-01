"""Compare a fitted GMM with a Gaussian having exactly the same full moments."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch

from gmmd.experiments import latent_bank as B,fixed_state_gmm as F
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_student import setup
from gmmd.experiments.transition_student_evaluation import energy
from gmmd.experiments.conditional_chain_confirmation import paired_interval
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.features import extract

OUT=ROOT/'outputs/exp10_moment_matched_capacity_2026-11-29'
SOURCE='pixel_factor_k4'
NAMES=('original_k4','matched_k1')


def collapse(model):
    """Exact total covariance: E[within covariance]+Cov[component mean].

    Weighted diagonal remains positive. All original within-component factor
    columns and all centered means are retained, with no SVD/PCA/truncation.
    K4/rank4 gives one Gaussian with20 factor columns (some can be dependent).
    """
    w,mu,v,u=(model[k] for k in ('weights','means','noise','loadings'))
    w=w/w.sum();mean=w@mu
    within=(u*w.sqrt()[:,None,None]).permute(1,0,2).reshape(mu.shape[1],-1)
    between=((mu-mean)*w.sqrt()[:,None]).T
    return dict(weights=w.new_ones(1),means=mean[None],noise=(w@v)[None],
                loadings=torch.cat([within,between],dim=1)[None])


def seed_for(seed,j):
    return int(np.random.SeedSequence([20261129,10,seed,j]).generate_state(1,dtype=np.uint64)[0]>>np.uint64(1))


def register(out):
    protocol=dict(source_sha256=sha(Path(__file__)),parent_protocol_sha256=sha(F.OUT/'protocol.json'),
        source_method=SOURCE,models={f'{s}_j{r["j"]}':sha(F.OUT/f'models/{s}/j{r["j"]}/{SOURCE}.npz') for s in F.SEEDS for r in F.ROWS},
        seeds=list(F.SEEDS),draws=128,methods=list(NAMES),dimension=196608,
        construction='K1 mean equals global K4 mean. Covariance equals weighted K4 diagonal+weighted within factors+between-component mean covariance. All20 factor columns retained. Full native coordinates, no PCA/flow/temperature change.',
        comparison='Same full first and second moments, differing higher distributional structure.128 draws per method/case, same diagonal-noise stream, shared old validation/test teacher features. No fit, tuning or selection.',
        rationale='Exp8 direct pixel-factor K4 improves feature energy but differs from original K1 covariance. Its12 models all select clustering initialization, not later EM. This control separates mixture shape from full covariance.',
        limits='Four previously inspected fixed roots x3 times; adaptive exploratory capacity diagnosis, not unseen-state generalization or acceleration. Finite feature metrics cannot prove equality of distributions.',
        maximum_new_teacher_score_examples=2048)
    path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:B.atomic_json(path,protocol);(out/'source.py').write_bytes(Path(__file__).read_bytes())
    return protocol


def build(out):
    protocol=register(out)
    for seed in F.SEEDS:
        for row in F.ROWS:
            j=row['j'];a=F.read(F.OUT,F.OUT/f'models/{seed}/j{j}/{SOURCE}.npz')
            model={k:torch.as_tensor(a[k],dtype=torch.float64) for k in ('weights','means','noise','loadings')}
            matched=collapse(model);path=out/f'models/{seed}_j{j}.npz'
            if not path.exists():F.save(out,path,**{k:v.numpy() for k,v in matched.items()},basis='pixel',seed=seed,j=j)
    B.atomic_json(out/'build_complete.json',dict(completed=True,models=12,protocol_sha256=sha(out/'protocol.json')))


@torch.no_grad()
def evaluate(args):
    p=register(args.out);assert (args.out/'build_complete.json').exists()
    parent=json.loads((F.OUT/'protocol.json').read_text());teacher=F.load_teacher(parent,args.device);examples=0;records=[]
    for seed in F.SEEDS:
        for row in F.ROWS:
            j=row['j'];a=F.parent_case(seed,j);targets=F.data(F.OUT,seed,j)
            for name in NAMES:
                path=args.out/f'evaluation/{seed}_j{j}_{name}.npz'
                if path.exists():
                    cached=F.read(args.out,path);records.extend(json.loads(str(cached['metrics_json'])));continue
                model=F.read(F.OUT,F.OUT/f'models/{seed}/j{j}/{SOURCE}.npz') if name=='original_k4' else F.read(args.out,args.out/f'models/{seed}_j{j}.npz')
                z,labels=F.sample(model,p['draws'],seed_for(seed,j));raw=(a['baseline']+float(a['scales'][2])*z.reshape(-1,3,256,256)).astype(np.float32)
                if row['end']==2000:visible=np.clip(raw,0,1);calls=0
                else:
                    shown=[]
                    for lo in range(0,len(raw),args.batch):
                        x=torch.as_tensor(raw[lo:lo+args.batch],device=args.device)
                        shown.append(teacher.tweedie_denoise(x,float(teacher.timesteps[row['end']])).cpu().numpy())
                    visible=np.clip(np.concatenate(shown),0,1);calls=len(raw);examples+=calls
                features=extract('dinov2_vitb14',visible,device=args.device,batch_size=args.batch)
                gpu={k:torch.as_tensor(model[k],device=args.device,dtype=torch.float64) for k in ('weights','means','noise','loadings')}
                rows=[]
                for split,lo,hi in [('val',32,48),('test',48,64)]:
                    reference=F.read(F.OUT,F.OUT/f'evaluation/{seed}/j{j}/target_{split}.npz')['features']
                    y=torch.as_tensor(((targets[lo:hi]-a['baseline'])/a['scales'][2]).reshape(16,-1),device=args.device,dtype=torch.float64)
                    nll=-float(F.expectation(y,gpu)[0].mean()/y.shape[1])
                    rows.append(dict(seed=seed,j=j,method=name,split=split,energy=energy(features,reference),nll_per_dim=nll))
                F.save(args.out,path,features=features,labels=labels,raw_first4=raw[:4],visible_first4=(visible[:4]*255).astype(np.uint8),metrics_json=json.dumps(rows),teacher_examples=calls)
                records.extend(rows)
            print('MATCHED EVALUATED',seed,j,flush=True)
    summary={};differences={}
    for split in ('val','test'):
        summary[split]={name:{key:float(np.mean([r[key] for r in records if r['method']==name and r['split']==split])) for key in ('energy','nll_per_dim')} for name in NAMES}
        diffs=[]
        for seed in F.SEEDS:
            mean=lambda name:np.mean([r['energy'] for r in records if r['seed']==seed and r['method']==name and r['split']==split])
            diffs.append(mean('original_k4')-mean('matched_k1'))
        differences[split]=paired_interval(diffs)
    quality=dict(summary=summary,k4_minus_matched_k1_energy=differences,records=records,
        no_generalization_or_acceleration_claim=True,teacher_examples_this_invocation=examples)
    B.atomic_json(args.out/'quality.json',quality)
    for seed in F.SEEDS:
        for row in F.ROWS:
            j=row['j'];panels=[F.read(args.out,args.out/f'evaluation/{seed}_j{j}_{name}.npz')['visible_first4']/255 for name in NAMES]
            panels.append(F.read(F.OUT,F.OUT/f'evaluation/{seed}/j{j}/target_test.npz')['visible_first4']/255)
            mosaic(panels,args.out/f'report/{seed}_j{j}.png',list(NAMES)+['teacher_test'])
    lines=['# Equal-full-moment Gaussian / GMM comparison','','All196608 coordinates retained. Global mean and full covariance match analytically;128 draws/method/case. Four inspected roots, exploratory diagnosis only.','',
        '| Split | Model | Conditional DINO energy ↓ | NLL/d ↓ |','|---|---|---:|---:|']
    for split,values in summary.items():
        for name,r in values.items():lines.append(f'| {split} | {name} | {r["energy"]:.6f} | {r["nll_per_dim"]:.6f} |')
    lines.extend(['',f'K4-minus-matched-K1 descriptive grouped intervals: {differences}',
        '','A K4 advantage here concerns higher-order mixture shape, not its first two moments. No advantage would suggest the earlier matched-rank4 K1 control missed useful covariance; neither outcome proves population-wide equivalence or impossibility.'])
    (args.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    B.atomic_json(args.out/'evaluation_complete.json',dict(completed=True,quality_sha256=sha(args.out/'quality.json')))


def audit(out):
    p=register(out);q=json.loads((out/'quality.json').read_text());examples=0;checks=0
    for seed in F.SEEDS:
        for row in F.ROWS:
            j=row['j'];original=F.read(F.OUT,F.OUT/f'models/{seed}/j{j}/{SOURCE}.npz')
            assert sha(F.OUT/f'models/{seed}/j{j}/{SOURCE}.npz')==p['models'][f'{seed}_j{j}']
            expected=collapse({k:torch.as_tensor(original[k],dtype=torch.float64) for k in ('weights','means','noise','loadings')})
            saved=F.read(out,out/f'models/{seed}_j{j}.npz')
            for key in expected:np.testing.assert_array_equal(expected[key].numpy(),saved[key])
            assert saved['loadings'].shape==(1,196608,20) and (saved['noise']>0).all()
            for name,model in [('original_k4',original),('matched_k1',saved)]:
                a=F.read(out,out/f'evaluation/{seed}_j{j}_{name}.npz');examples+=int(a['teacher_examples'])
                z,labels=F.sample(model,p['draws'],seed_for(seed,j));parent=F.parent_case(seed,j)
                raw=(parent['baseline']+float(parent['scales'][2])*z.reshape(-1,3,256,256)).astype(np.float32)
                np.testing.assert_array_equal(labels,a['labels']);np.testing.assert_array_equal(raw[:4],a['raw_first4'])
                rows=json.loads(str(a['metrics_json']))
                for r in rows:
                    target=F.read(F.OUT,F.OUT/f'evaluation/{seed}/j{j}/target_{r["split"]}.npz')['features']
                    np.testing.assert_allclose(energy(a['features'],target),r['energy'],atol=1e-12)
                checks+=p['draws']
    assert examples==2048 and checks==3072
    B.atomic_json(out/'audit.json',dict(passed=True,full_moment_models_checked=12,draws_recomputed=checks,new_teacher_score_examples=examples,quality_sha256=sha(out/'quality.json')))
    print('MATCHED AUDIT PASSED',checks,examples)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('build','evaluate','audit'));p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8);args=p.parse_args();setup(args.device if args.mode=='evaluate' else 'cpu')
    state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'));path=args.out/f'execution_{args.mode}.json';B.atomic_json(path,state)
    try:
        if args.mode=='build':build(args.out)
        elif args.mode=='evaluate':evaluate(args)
        else:audit(args.out)
        state['status']='complete'
    except Exception as e:state.update(status='failed',error=repr(e));B.atomic_json(path,state);raise
    B.atomic_json(path,state)


if __name__=='__main__':main()
