"""Held-out transition diagnostics and complete three-interval student chains."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from gmmd import diagnostics as D,pipeline as P
from gmmd.experiments import latent_bank as B
from gmmd.experiments.ancestral_handoff import ancestral_steps
from gmmd.experiments.conditional_chain_confirmation import paired_interval
from gmmd.experiments.latent_feasibility import ROOT,sha,stats
from gmmd.experiments.latent_gmm_factor import diversity
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.transition_student import (
    OUT,ROWS,SPLITS,MixtureStudent,draw,load_data,load_teacher,prepare_batch,
    read,register,save,seed_for,setup,teacher_condition,validation)
from gmmd.features import extract

METHODS=('k1_first','k1_rank','k4_first','k4_rank','teacher39','teacher1000')


def energy(x,y):
    """Unbiased energy-distance estimate between two finite conditional samples."""
    x=x/np.linalg.norm(x,axis=1,keepdims=True);y=y/np.linalg.norm(y,axis=1,keepdims=True)
    dist=lambda a,b:np.linalg.norm(a[:,None]-b[None,:],axis=-1)
    xx=dist(x,x).sum()/(len(x)*(len(x)-1))
    yy=dist(y,y).sum()/(len(y)*(len(y)-1))
    return float(2*dist(x,y).mean()-xx-yy)


class Evaluation:
    def __init__(self,args):
        self.args,self.out=args,args.out
        self.protocol=register(self.out)
        for shard in range(4):assert json.loads((self.out/f'collect_shard{shard}_complete.json').read_text())['completed']
        models={}
        for k in (1,4):
            meta=json.loads((self.out/f'models/k{k}/fit_complete.json').read_text())
            assert meta['completed'] and meta['model_sha256']==sha(self.out/f'models/k{k}/best.pt')
            models[str(k)]=meta['model_sha256']
        p=dict(evaluation_source_sha256=sha(Path(__file__)),training_source_sha256=sha(ROOT/'gmmd/experiments/transition_student.py'),
               protocol_sha256=sha(self.out/'protocol.json'),models=models,methods=METHODS,
               test_roots=SPLITS['test'],conditional_draws=16,branches=4,
               rule='All test roots retained; settings/checkpoints fixed before test metrics. No selection using reference endpoints.',
               limits='16 roots,8 validation roots; paired similarity favors conditional means and is not by itself a stochastic-density test.')
        p=json.loads(json.dumps(p))
        path=self.out/'evaluation_protocol.json'
        if path.exists():assert json.loads(path.read_text())==p
        else:
            B.atomic_json(path,p);(self.out/'evaluation_source.py').write_bytes(Path(__file__).read_bytes())
        self.eval_protocol=p;self.teacher=load_teacher(self.protocol,args.device);self.examples=0
        original=self.teacher._score_fn
        def counted(x,t):
            self.examples+=len(x);return original(x,t)
        self.teacher._score_fn=counted
        self.models={}
        for k in (1,4):
            packet=torch.load(self.out/f'models/k{k}/best.pt',map_location=args.device,weights_only=False)
            assert packet['protocol_sha256']==sha(self.out/'protocol.json')
            model=MixtureStudent(k).to(args.device).eval();model.load_state_dict(packet['model'])
            model.requires_grad_(False);self.models[k]=model
        self.rank_time=np.log(.5/self.teacher.sde.sigma_min)/np.log(self.teacher.sde.sigma_max/self.teacher.sde.sigma_min)
        B.setup_device(args.device)

    def save(self,path,**values):
        save(self.out,path,evaluation_protocol_sha256=sha(self.out/'evaluation_protocol.json'),**values)

    def cached(self,path):
        a=read(self.out,path)
        assert str(a['evaluation_protocol_sha256'])==sha(self.out/'evaluation_protocol.json')
        return a

    def denoise(self,state,index=None,time_value=None):
        t=float(self.teacher.timesteps[index]) if time_value is None else float(time_value)
        y=[]
        for lo in range(0,len(state),self.args.batch):
            batch=torch.as_tensor(state[lo:lo+self.args.batch],device=self.args.device)
            y.append(self.teacher.tweedie_denoise(batch,t).cpu().numpy())
        return np.concatenate(y)

    def visible(self,state,end):
        return np.clip(state if end==2000 else self.denoise(state,index=end),0,1)

    @torch.no_grad()
    def conditional(self):
        entries=load_data(self.out,'test');rows=[]
        for k,model in self.models.items():
            path=self.out/'conditional'/f'k{k}_likelihood.json'
            if not path.exists():B.atomic_json(path,validation(model,entries,self.args.device))
        for i,a in enumerate(entries):
            row=ROWS[i%3];seed=int(a['seed']);path=self.out/'conditional'/f'{seed}_j{row["j"]}.npz'
            if path.exists():
                r=self.cached(path);rows.append(json.loads(str(r['metrics_json'])));continue
            before=self.examples
            target=a['targets'];visible=self.visible(target,row['end'])
            teacher_features=extract('dinov2_vitb14',visible,device=self.args.device,batch_size=self.args.batch)
            batch=prepare_batch(entries,[i],[0],self.args.device)
            results={};samples_saved={};preview={}
            target_trace=float(target.var(0,ddof=1).mean())
            for k,model in self.models.items():
                parameters=model(*batch[:4]);residual,labels,weights=draw(parameters,[seed],row['j'],m=16)
                samples=a['baseline'][:,None]+a['scales'][2]*residual.reshape(1,16,3,256,256)
                shown=self.visible(samples[0],row['end'])
                features=extract('dinov2_vitb14',shown,device=self.args.device,batch_size=self.args.batch)
                w,mu,var,factors=[v.cpu().numpy()[0] for v in parameters]
                prob=np.exp(w.astype(float));prob/=prob.sum()
                mean=prob@mu
                variance=sum(prob[c]*(var[c]+np.square(factors[c]).sum(-1)+np.square(mu[c]-mean)) for c in range(k))
                model_trace=float(variance.mean()*float(a['scales'][2])**2)
                physical_scale=float(a['scales'][2])**2
                pieces=dict(diagonal=float(sum(prob[c]*var[c].mean() for c in range(k))*physical_scale),
                    factor=float(sum(prob[c]*np.square(factors[c]).sum(-1).mean() for c in range(k))*physical_scale),
                    between_components=float(sum(prob[c]*np.square(mu[c]-mean).mean() for c in range(k))*physical_scale))
                results[str(k)]=dict(energy=energy(features,teacher_features),
                    trace_variance=model_trace,trace_ratio_to_teacher=model_trace/max(target_trace,1e-12),
                    variance_decomposition=pieces,effective_prior_components=float(np.exp(-(prob*np.log(np.maximum(prob,1e-300))).sum())),
                    weights=weights[0].tolist(),draw_component_counts=np.bincount(labels[0],minlength=k).tolist())
                samples_saved[f'k{k}_features']=features;preview[f'k{k}_visible']=(shown[:4]*255).astype(np.uint8)
            metrics=dict(seed=seed,j=row['j'],teacher_trace_variance=target_trace,models=results)
            self.save(path,metrics_json=json.dumps(metrics),teacher_features=teacher_features,
                      teacher_visible=(visible*255).astype(np.uint8),teacher_examples=self.examples-before,
                      **samples_saved,**preview)
            rows.append(metrics)
            print('CONDITIONAL',seed,row['j'],json.dumps(results),flush=True)
        paired=[]
        for seed in SPLITS['test']:
            subset=[r for r in rows if r['seed']==seed]
            paired.append(np.mean([r['models']['4']['energy']-r['models']['1']['energy'] for r in subset]))
        result=dict(rows=rows,k4_minus_k1_energy=paired_interval(paired),
                    by_interval={str(j):{str(k):dict(energy=float(np.mean([r['models'][str(k)]['energy'] for r in rows if r['j']==j])),
                        variance_ratio=float(np.mean([r['models'][str(k)]['trace_ratio_to_teacher'] for r in rows if r['j']==j])))
                        for k in (1,4)} for j in range(3)})
        B.atomic_json(self.out/'conditional_quality.json',result)

    def input_parameters(self,state,row):
        clean,base,scales,_=teacher_condition(self.teacher,torch.as_tensor(state,device=self.args.device),row,self.args.batch)
        times=np.asarray([[row['start']/2000,row['end']/2000,np.log(max(scales[0],1e-6))/6,
                           np.log(max(scales[1],.01))/6]]*len(state),np.float32)
        sc=torch.as_tensor(np.repeat(scales[None],len(state),axis=0),device=self.args.device)
        return clean,base,sc,torch.as_tensor(times,device=self.args.device)

    def rank(self,candidates,seeds,row):
        b,m=candidates.shape[:2]
        visible=self.visible(candidates.reshape(-1,3,256,256),row['end']).reshape(b,m,3,256,256)
        noise=np.stack([np.random.default_rng(seed_for(s,200+row['j'])).standard_normal((3,256,256)) for s in seeds]).astype(np.float32)
        noisy=visible+.5*noise[:,None]
        repaired=self.denoise(noisy.reshape(-1,3,256,256),time_value=self.rank_time).reshape(visible.shape)
        return np.square(repaired-visible).mean((2,3,4)),visible

    @torch.no_grad()
    def chain(self,method,seeds):
        folder=self.out/'chains'/method/f'{seeds[0]}_{seeds[-1]}'
        final=folder/'final.npz'
        if final.exists():return self.cached(final)
        state=np.concatenate([read(self.out,self.out/'data/test'/f'{s}_j0.npz')['state'] for s in seeds])
        before=self.examples;started=time.perf_counter()
        if method=='teacher1000':
            target=np.stack([read(self.out,self.out/'data/test'/f'{s}_j2.npz')['targets'][0] for s in seeds])
            budget=2000
        elif method=='teacher39':
            gens=P.Generators([seed_for(s,300) for s in seeds],'suffix',self.args.device)
            _,mean,n=ancestral_steps(self.teacher,torch.as_tensor(state,device=self.args.device),1000,2000,39,gens,self.args.batch)
            assert n==39*len(seeds)==self.examples-before
            target=mean.cpu().numpy();budget=1039
        else:
            k=int(method[1]);model=self.models[k]
            for row in ROWS:
                path=folder/f'j{row["j"]}.npz'
                if path.exists():state=self.cached(path)['state'];continue
                local_before=self.examples;start_state=state.copy()
                clean,base,scales,times=self.input_parameters(state,row)
                parameters=model(torch.as_tensor(state,device=self.args.device),clean,scales,times)
                residual,components,weights=draw(parameters,seeds,row['j'])
                candidates=base.cpu().numpy()[:,None]+scales[:,2].cpu().numpy()[:,None,None,None,None]*residual.reshape(len(seeds),4,3,256,256)
                scores,shown=self.rank(candidates,seeds,row)
                selected=np.argmin(scores,1) if method.endswith('rank') else np.zeros(len(seeds),int)
                state=candidates[np.arange(len(seeds)),selected]
                if row['repair_end']>row['end']:
                    gens=P.Generators([seed_for(s,30+row['j']) for s in seeds],'suffix',self.args.device)
                    x,_,n=P.fine_steps(self.teacher,torch.as_tensor(state,device=self.args.device),row['end'],row['repair_end'],gens,self.args.batch)
                    state=x.cpu().numpy()
                expected=(1+(4 if row['end']==2000 else 8)+row['repair_end']-row['end'])*len(seeds)
                assert self.examples-local_before==expected
                assert np.isfinite(state).all() and np.isfinite(scores).all()
                self.save(path,start_state=start_state,state=state,clean=clean.cpu().numpy(),baseline=base.cpu().numpy(),
                    scales=scales.cpu().numpy(),times=times.cpu().numpy(),candidates=candidates,
                    candidate_visible=(shown*255).astype(np.uint8),components=components,weights=weights,
                    scores=scores,selected=selected,seeds=seeds,teacher_examples=expected,
                    row_json=json.dumps(row))
                print('CHAIN',method,seeds,row['j'],flush=True)
            target=state;budget=1039
        # Native reference calls were incurred during offline data collection.
        self.save(final,images=np.clip(target*255,0,255).astype(np.uint8),seeds=seeds,
                  teacher_evals_per_image=budget,new_teacher_examples=self.examples-before,
                  suffix_seconds=time.perf_counter()-started,method=method)
        return self.cached(final)

    def quality(self):
        arrays={}
        for method in METHODS:
            path=self.out/'evaluation'/f'{method}.npz'
            if path.exists():a=self.cached(path)
            else:
                pieces=[self.cached(self.out/'chains'/method/f'{SPLITS["test"][lo]}_{SPLITS["test"][lo+3]}'/'final.npz') for lo in range(0,16,4)]
                images=np.concatenate([a['images'] for a in pieces])
                features=extract('dinov2_vitb14',images.astype(np.float32)/255,device=self.args.device,batch_size=self.args.batch)
                self.save(path,images=images,dino=features,seeds=SPLITS['test']);a=self.cached(path)
            arrays[method]=a
        reference=arrays['teacher1000'];metrics={};rows={}
        with np.load(B.OUT/'cache/original_features.npz',allow_pickle=False) as a:bank=a['dino']
        _,splits=B.bank();band=json.loads((B.OUT/'validation_complete.json').read_text())['bandwidth']['dino']
        for method,a in arrays.items():
            m=B.image_metrics(reference['images'].astype(np.float32)/255,a['images'].astype(np.float32)/255,reference['dino'],a['dino'])
            metrics[method]=m
            rows[method]=dict(paired={name:stats(v) for name,v in m.items()},
                dino_mmd2=D.mmd2_unbiased(a['dino'],bank[splits['val']],band),
                diversity_ratio=diversity(a['dino'])/diversity(reference['dino']),
                teacher_evals_per_image=2000 if method=='teacher1000' else 1039)
        comparisons={}
        for method,control in [('k4_rank','teacher39'),('k1_rank','teacher39'),('k4_rank','k1_rank'),
                               ('k4_first','k1_first'),('k4_rank','k4_first'),('k1_rank','k1_first')]:
            comparisons[f'{method}_minus_{control}']={name:paired_interval(metrics[method][name]-metrics[control][name]) for name in ('ssim','cosine')}
        for lo,name in [(0,'first8'),(8,'second8')]:
            mosaic([arrays[m]['images'][lo:lo+8]/255 for m in METHODS],self.out/'report'/f'{name}.png',list(METHODS))
        conditional=json.loads((self.out/'conditional_quality.json').read_text())
        likelihood={str(k):json.loads((self.out/f'conditional/k{k}_likelihood.json').read_text()) for k in (1,4)}
        density_delta=likelihood['4']['nll_per_dim']-likelihood['1']['nll_per_dim']
        result=dict(methods=rows,comparisons=comparisons,conditional_likelihood=likelihood,
                    k4_minus_k1_nll_per_dim=density_delta,
                    k4_minus_k1_conditional_energy=conditional['k4_minus_k1_energy'],
                    n_roots=16,no_seed_rejection=True,
                    practical_teacher_margin_passed=comparisons['k4_rank_minus_teacher39']['cosine']['mean']>=-.02,
                    no_acceleration_claim=True)
        B.atomic_json(self.out/'quality.json',result)
        lines=['# Actual reverse-transition student: held-out result','',
               'All16 disjoint test roots retained. Same native1000-step prefix is charged to every method. Teacher39 matches39 suffix score calls. Teacher1000 is the original native continuation. No speed claim.','',
               '| Method | Paired SSIM | Paired DINO | DINO MMD² | Diversity / native | Teacher calls |',
               '|---|---:|---:|---:|---:|---:|']
        for method,r in rows.items():
            lines.append(f'| {method} | {r["paired"]["ssim"]["mean"]:.4f} | {r["paired"]["cosine"]["mean"]:.4f} | {r["dino_mmd2"]:.5f} | {r["diversity_ratio"]:.3f} | {r["teacher_evals_per_image"]} |')
        lines.extend(['',f'K4 minus K1 conditional normalized NLL / coordinate: {density_delta:.6f} (lower is better).',
                      f'K4 minus K1 conditional feature energy: {conditional["k4_minus_k1_energy"]}.',
                      '', 'Paired SSIM rewards conditional means; use conditional density/energy and actual images alongside it.8 validation roots and16 test roots are exploratory.',
                      '','![First8 roots](report/first8.png)','![Second8 roots](report/second8.png)'])
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
        B.atomic_json(self.out/'evaluation_complete.json',dict(completed=True,images_per_method=16,
            evaluation_protocol_sha256=sha(self.out/'evaluation_protocol.json'),quality_sha256=sha(self.out/'quality.json'),
            practical_teacher_margin_passed=result['practical_teacher_margin_passed']))
        print('EVALUATION COMPLETE',json.dumps(result),flush=True)

    def run(self):
        self.conditional()
        for lo in range(0,16,4):
            seeds=SPLITS['test'][lo:lo+4]
            for method in METHODS:self.chain(method,seeds)
        self.quality()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8);args=p.parse_args()
    setup(args.device);state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(args.out/'execution_evaluate.json',state)
    try:
        evaluation=Evaluation(args);evaluation.run();state.update(status='complete',new_teacher_examples=evaluation.examples)
    except Exception as error:
        state.update(status='failed',error=repr(error));B.atomic_json(args.out/'execution_evaluate.json',state);raise
    state['completed_utc']=datetime.now(timezone.utc).isoformat();B.atomic_json(args.out/'execution_evaluate.json',state)


if __name__=='__main__':main()
