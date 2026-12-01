"""All-root matched chains and cached-condition diagnostics for Exp9."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import numpy as np
import torch

from gmmd import diagnostics as D
from gmmd.experiments import latent_bank as B,transition_student as S
from gmmd.experiments import fixed_state_gmm as F
from gmmd.experiments.fixed_state_evaluation import spatial_metrics
from gmmd.experiments.transition_budget_chain import Evaluation as ChainEngine
from gmmd.experiments.transition_budget_extension import OUT as PREVIOUS
from gmmd.experiments.multiscale_transition import OUT,register
from gmmd.experiments.transition_student_evaluation import energy
from gmmd.experiments.conditional_chain_confirmation import paired_interval
from gmmd.experiments.latent_feasibility import ROOT,sha,stats
from gmmd.experiments.latent_gmm_factor import diversity
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.features import extract

METHODS=('k1_first','k1_rank','k4_first','k4_rank')


class Evaluation(ChainEngine):
    def __init__(self,args,objective):
        self.args=args;self.out=args.out/f'evaluation/{objective}';self.examples=0
        self.objective=objective;self.models={}
        p=dict(source_sha256=sha(Path(__file__)),training_protocol_sha256=sha(args.out/'protocol.json'),
            chain_engine_sha256=sha(ROOT/'gmmd/experiments/transition_budget_chain.py'),
            parent_chain_engine_sha256=sha(ROOT/'gmmd/experiments/transition_student_evaluation.py'),
            parent_protocol_sha256=sha(S.OUT/'protocol.json'),objective=objective,methods=list(METHODS),
            feature_engine_sha256=sha(ROOT/'gmmd/features.py'),
            fixed_state_protocol_sha256=sha(F.OUT/'protocol.json'),
            checkpoints={str(k):sha(args.out/f'models/{objective}/k{k}/best.pt') for k in (1,4)},
            evaluation='All16 previously inspected roots;39 suffix calls/image. Four reused fixed-root conditions x3 times x16 held endpoints. Same old test data, no new checkpoint selection. Exploratory, not independent population confirmation.')
        for k in (1,4):
            packet=torch.load(args.out/f'models/{objective}/k{k}/best.pt',map_location=args.device,weights_only=False)
            assert packet['protocol_sha256']==sha(args.out/'protocol.json')
            model=S.MixtureStudent(k).to(args.device).eval();model.load_state_dict(packet['model']);model.requires_grad_(False);self.models[k]=model
        for name in ('protocol.json','evaluation_protocol.json'):
            path=self.out/name
            if path.exists():assert json.loads(path.read_text())==p
            else:B.atomic_json(path,p)
        (self.out/'source.py').write_bytes(Path(__file__).read_bytes())
        self.teacher=S.load_teacher(json.loads((S.OUT/'protocol.json').read_text()),args.device)
        original=self.teacher._score_fn
        def counted(x,t):self.examples+=len(x);return original(x,t)
        self.teacher._score_fn=counted
        self.rank_time=np.log(.5/self.teacher.sde.sigma_min)/np.log(self.teacher.sde.sigma_max/self.teacher.sde.sigma_min)
        B.setup_device(args.device)

    @torch.no_grad()
    def conditional(self):
        records=[]
        for seed in F.SEEDS:
            for row in S.ROWS:
                j=row['j'];a=F.parent_case(seed,j);held=F.data(F.OUT,seed,j)[48:64]
                target=F.read(F.OUT,F.OUT/f'evaluation/{seed}/j{j}/target_test.npz')['features']
                batch=S.prepare_batch([a],[0],[0],self.args.device)
                y=torch.as_tensor(((held-a['baseline'])/a['scales'][2]).reshape(16,-1),device=self.args.device)
                for k,model in self.models.items():
                    path=self.out/f'conditional/{seed}_j{j}_k{k}.npz'
                    if path.exists():records.append(json.loads(str(self.cached(path)['metrics_json'])));continue
                    params=model(*batch[:4]);z,labels,weights=S.draw(params,[F.fresh_seed(seed,j,400)],j,m=32)
                    raw=(a['baseline'][:,None]+float(a['scales'][2])*z.reshape(1,32,3,256,256))[0].astype(np.float32)
                    w,mu,v,u=[p.cpu().numpy()[0] for p in params]
                    mean=a['baseline'][0]+float(a['scales'][2])*(np.exp(w)@mu).reshape(3,256,256)
                    before=self.examples;shown=self.visible(raw,row['end'])
                    features=extract('dinov2_vitb14',shown,device=self.args.device,batch_size=self.args.batch)
                    terms=S.component_log_prob(y,params[1].expand(16,-1,-1),params[2].expand(16,-1,-1),params[3].expand(16,-1,-1,-1))+params[0].double()
                    record=dict(seed=seed,j=j,k=k,objective=self.objective,energy=energy(features,target),
                        nll_per_dim=-float(torch.logsumexp(terms,1).mean()/y.shape[1]),spatial=spatial_metrics(raw,mean,held))
                    self.save(path,features=features,raw_first4=raw[:4],visible_first4=(shown[:4]*255).astype(np.uint8),
                        labels=labels[0],metrics_json=json.dumps(record),teacher_examples=self.examples-before)
                    records.append(record)
                print('MULTISCALE CONDITIONAL',self.objective,seed,j,flush=True)
        B.atomic_json(self.out/'conditional_quality.json',dict(records=records))

    def quality(self):
        # ChainEngine.run calls this after all chains. Global comparison follows
        # both objective groups, including the same20k and teacher controls.
        self.conditional()
        B.atomic_json(self.out/'complete.json',dict(completed=True,teacher_examples_this_invocation=self.examples))


def summarize(args):
    arrays={m:S.read(S.OUT,S.OUT/f'evaluation/{m}.npz') for m in ('teacher39','teacher1000')}
    arrays.update({f'base_{m}':S.read(PREVIOUS/'chain_evaluation',PREVIOUS/f'chain_evaluation/evaluation/{m}.npz') for m in METHODS})
    conditional=[]
    for objective in ('nll','energy'):
        group=args.out/f'evaluation/{objective}'
        conditional.extend(json.loads((group/'conditional_quality.json').read_text())['records'])
        for method in METHODS:
            path=group/f'features/{method}.npz'
            if path.exists():a=S.read(group,path)
            else:
                images=np.concatenate([S.read(group,group/f'chains/{method}/{S.SPLITS["test"][lo]}_{S.SPLITS["test"][lo+3]}/final.npz')['images'] for lo in range(0,16,4)])
                features=extract('dinov2_vitb14',images.astype(np.float32)/255,device=args.device,batch_size=args.batch)
                S.save(group,path,images=images,dino=features,seeds=S.SPLITS['test']);a=S.read(group,path)
            arrays[f'{objective}_{method}']=a
    ref=arrays['teacher1000'];metrics={};summary={}
    with np.load(B.OUT/'cache/original_features.npz',allow_pickle=False) as f:bank=f['dino']
    _,splits=B.bank();band=json.loads((B.OUT/'validation_complete.json').read_text())['bandwidth']['dino']
    for method,a in arrays.items():
        m=B.image_metrics(ref['images'].astype(np.float32)/255,a['images'].astype(np.float32)/255,ref['dino'],a['dino']);metrics[method]=m
        summary[method]=dict(paired={k:stats(v) for k,v in m.items()},dino_mmd2=D.mmd2_unbiased(a['dino'],bank[splits['val']],band),diversity_ratio=diversity(a['dino'])/diversity(ref['dino']))
    pairs=[(f'energy_{m}',f'nll_{m}') for m in METHODS]
    pairs.extend([(f'{o}_{m}',f'base_{m}') for o in ('nll','energy') for m in METHODS])
    pairs.extend([(f'{o}_k4_rank','teacher39') for o in ('nll','energy')])
    pairs.extend([(f'{o}_k4_{mode}',f'{o}_k1_{mode}') for o in ('nll','energy') for mode in ('first','rank')])
    comparisons={f'{a}_minus_{b}':{k:paired_interval(metrics[a][k]-metrics[b][k]) for k in ('ssim','cosine')} for a,b in pairs}
    cs={}
    for o in ('nll','energy'):
        for k in (1,4):
            rows=[r for r in conditional if r['objective']==o and r['k']==k]
            cs[f'{o}_k{k}']=dict(energy=float(np.mean([r['energy'] for r in rows])),nll_per_dim=float(np.mean([r['nll_per_dim'] for r in rows])),
                variance_ratio16=float(np.mean([r['spatial']['16']['variance_ratio'] for r in rows])))
    cp={}
    for k in (1,4):
        diffs=[]
        for seed in F.SEEDS:
            mean=lambda o:np.mean([r['energy'] for r in conditional if r['seed']==seed and r['objective']==o and r['k']==k])
            diffs.append(mean('energy')-mean('nll'))
        cp[f'energy_k{k}_minus_nll_k{k}']=paired_interval(diffs)
    quality=dict(methods=summary,comparisons=comparisons,conditional=cs,conditional_energy_comparisons=cp,
        n_roots=16,n_fixed_roots=4,no_seed_rejection=True,no_acceleration_claim=True,
        limits='All roots were previously inspected; adaptive exploratory objective follow-up, not fresh population confirmation.')
    B.atomic_json(args.out/'quality.json',quality)
    order=list(arrays)
    for lo,name in [(0,'first8'),(8,'second8')]:
        mosaic([arrays[m]['images'][lo:lo+8]/255 for m in order],args.out/f'report/{name}.png',order)
        detail=['teacher1000','teacher39','base_k4_rank','nll_k4_rank','energy_k4_rank']
        mosaic([arrays[m]['images'][lo:lo+8]/255 for m in detail],args.out/f'report/{name}_k4.png',detail)
    lines=['# Matched objective fine-tuning','',
        'All16 old roots retained; original full-dimensional GMM, matched extra4000 steps and identical validation selection. Same39 suffix teacher calls. This is an exploratory reused-root comparison.','',
        '| Method | SSIM | DINO cosine | DINO MMD² |','|---|---:|---:|---:|']
    for m,r in summary.items():lines.append(f'| {m} | {r["paired"]["ssim"]["mean"]:.5f} | {r["paired"]["cosine"]["mean"]:.5f} | {r["dino_mmd2"]:.5f} |')
    lines.extend(['','## Fixed-condition held-endpoint diagnostic','','| Objective/K | Conditional DINO energy | Pixel NLL/d | Pool16 variance ratio |','|---|---:|---:|---:|'])
    for m,r in cs.items():lines.append(f'| {m} | {r["energy"]:.5f} | {r["nll_per_dim"]:.5f} | {r["variance_ratio16"]:.3f} |')
    (args.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    B.atomic_json(args.out/'evaluation_complete.json',dict(completed=True,quality_sha256=sha(args.out/'quality.json')))
    print('MULTISCALE QUALITY',json.dumps(quality),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8)
    args=p.parse_args();register(args.out);S.setup(args.device)
    for o in ('nll','energy'):
        for k in (1,4):assert json.loads((args.out/f'models/{o}/k{k}/fit_complete.json').read_text())['completed']
    state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'));path=args.out/'execution_evaluate.json';B.atomic_json(path,state)
    try:
        for objective in ('nll','energy'):
            engine=Evaluation(args,objective);engine.run();del engine;gc.collect();torch.cuda.empty_cache()
        summarize(args);state['status']='complete'
    except Exception as e:state.update(status='failed',error=repr(e));B.atomic_json(path,state);raise
    B.atomic_json(path,state)


if __name__=='__main__':main()
