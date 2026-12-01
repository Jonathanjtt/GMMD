"""Sixteen fresh paired prefixes: calibrated GMMs and matched teacher controls."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path

import numpy as np

from gmmd import diagnostics as D,pipeline as P
from gmmd.experiments import latent_bank as B
from gmmd.experiments.ancestral_handoff import ancestral_steps
from gmmd.experiments.conditional_covariance_repair import Study as RepairStudy,OUT as REPAIR,variant_draw
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT,sha,stats
from gmmd.experiments.latent_gmm_factor import diversity
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.local_conditional_covariance import OUT as LOCAL,draw_local
from gmmd.experiments.multistep_gmm_warmstart import DIM,ve_bridge,rng_seed

OUT=ROOT/'outputs/exp6_conditional_chain_confirmation_2026-11-27'
SEEDS=tuple(range(910001,910017))
METHODS=('identity','cov010','cov050','first010','local010','teacher31','teacher600')


def paired_interval(values,seed=2711):
    values=np.asarray(values,float);rng=np.random.default_rng(seed)
    means=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(1)
    return dict(mean=float(values.mean()),bootstrap95=np.quantile(means,[.025,.975]).tolist())


class Study(RepairStudy):
    def __init__(self,args):
        from types import SimpleNamespace
        RepairStudy.__init__(self,SimpleNamespace(out=REPAIR,device=args.device,batch=args.batch))
        parent=self.protocol
        self.args,self.out=args,args.out
        selected=json.loads((REPAIR/'pilot_complete.json').read_text())
        assert selected['selected']=='cov010','The registered primary candidate changed'
        assert json.loads((LOCAL/'fit_complete.json').read_text())['completed']
        protocol=dict(code_sha256=sha(Path(__file__)),repair_protocol_sha256=sha(REPAIR/'protocol.json'),
            selection_sha256=sha(REPAIR/'pilot_complete.json'),local_protocol_sha256=sha(LOCAL/'protocol.json'),
            checkpoint_sha256=parent['checkpoint_sha256'],teacher_config=parent['teacher_config'],
            source_model_sha256=parent['model_sha256'],
            local_model_sha256={str(r['j']):sha(LOCAL/f'models/j{r["j"]:02d}/local_mfa.npz') for r in self.rows},
            bank_sha256=parent['bank_sha256'],latent_cache_sha256=parent['latent_cache_sha256'],
            schedule=self.rows,handoff=1400,methods=list(METHODS),seeds=list(SEEDS),
            seed_group_size=8,prefix='Native1400 fine updates, cached once and shared across every method.',
            inference_calls=dict(hybrid=1431,teacher31=1431,teacher600=2000),
            primary='cov010 selected using32 prior validation conditions; first010 isolates selection, cov050 is a prespecified secondary semantic-feature tradeoff, local010 uses the newly trained block correlations.',
            teacher31='Same prefix,31 continuous-sigma ancestral updates over1400..2000; matches the hybrids31 suffix teacher calls.',
            reference='Same prefix,600 native fine updates over1400..2000; reference images never enter candidate selection.',
            all_seeds='No rejection or replacement of seeds. Record representation guard failures without censoring outputs.',
            assessment='Paired PSNR/SSIM/DINO to teacher600; distribution metrics and diversity vs existing validation bank; paired bootstrap over16 prefixes. Practical matched-budget margins0.02 SSIM /0.02 DINO cosine, diversity>=90% teacher reference, exploratory rather than proof of equivalence.',
            limits='New generation seeds but adaptive model development; existing teacher bank and validation have been inspected before. Full native prefix remains dominant; no wall-clock speed claim.')
        path=self.out/'protocol.json'
        if path.exists():assert json.loads(path.read_text())==protocol
        else:
            B.atomic_json(path,protocol);(self.out/'source.py').write_bytes(Path(__file__).read_bytes())
        self.protocol=protocol

    def model(self,j):
        from gmmd.experiments.multistep_gmm_handoff import OUT as SOURCE
        path=SOURCE/f'models/j{j:02d}/mfa.npz'
        assert sha(path)==self.protocol['source_model_sha256'][str(j)]
        return read_npz(path)

    def local_model(self,j):
        path=LOCAL/f'models/j{j:02d}/local_mfa.npz'
        assert sha(path)==self.protocol['local_model_sha256'][str(j)]
        return read_npz(path)

    def chain(self,method,seeds):
        import torch
        folder=self.out/'chains'/method/f'{seeds[0]}_{seeds[-1]}';final=folder/'final.npz'
        if final.exists():return self.cached(final)
        x=self.get_prefix(seeds)
        if method.startswith('teacher'):
            gens=P.Generators([rng_seed(s,120,99) for s in seeds],'suffix',self.args.device)
            state=torch.as_tensor(x,device=self.args.device)
            before=self.teacher_examples
            if method=='teacher31':_,mean,nfe=ancestral_steps(self.teacher,state,1400,2000,31,gens,self.args.batch)
            else:_,mean,nfe=P.fine_steps(self.teacher,state,1400,2000,gens,self.args.batch)
            steps=31 if method=='teacher31' else 600
            assert nfe==self.teacher_examples-before==steps*len(seeds)
            y=mean.cpu().numpy();total=1400+steps
        else:
            for row in self.rows:
                j=row['j'];path=folder/f'j{j:02d}.npz'
                if path.exists():x=self.cached(path)['state'];continue
                before=self.teacher_examples
                raw=self.estimate(x,row['start']);clipped=np.clip(raw,0,1)
                obs=self.encode(clipped);rec=self.decode(obs)
                reconstruction=-10*np.log10(np.maximum(np.square(rec-clipped).mean((1,2,3)),1e-15))
                if method=='local010':z,comp,w=draw_local(self.local_model(j),obs,seeds,j,amplitude=.1)
                else:z,comp,w=variant_draw(self.model(j),obs,seeds,j,'cov010' if method=='first010' else method)
                images=self.decode(z.reshape(-1,DIM)).reshape(len(seeds),4,3,256,256)
                scores=self.candidate_scores(images,seeds,j)
                selected=np.zeros(len(seeds),int) if method=='first010' else np.argmin(scores,axis=1)
                clean=images[np.arange(len(seeds)),selected]
                st=self.teacher.sigma(float(self.teacher.timesteps[row['start']]))
                ss=0. if row['end']==2000 else self.teacher.sigma(float(self.teacher.timesteps[row['end']]))
                noise=np.stack([np.random.default_rng(rng_seed(s,j,20)).standard_normal((3,256,256)) for s in seeds]).astype(np.float32)
                x=ve_bridge(x,clean,st,ss,noise).astype(np.float32)
                repair=row['repair_end']-row['end']
                if repair:
                    gens=P.Generators([rng_seed(s,j,40) for s in seeds],'suffix',self.args.device)
                    state,_,nfe=P.fine_steps(self.teacher,torch.as_tensor(x,device=self.args.device),row['end'],row['repair_end'],gens,self.args.batch)
                    assert nfe==repair*len(seeds);x=state.cpu().numpy()
                assert self.teacher_examples-before==(5+repair)*len(seeds)
                assert np.isfinite(x).all() and np.isfinite(scores).all()
                self.save(path,state=x,conditioning=obs,candidate_codes=z.astype(np.float32),
                    candidates_uint8=(images*255).astype(np.uint8),chosen_clean=(clean*255).astype(np.uint8),
                    scores=scores,selected=selected,components=comp,weights=w,
                    reconstruction_psnr=reconstruction,clipping_fraction=((raw<0)|(raw>1)).mean((1,2,3)),
                    start=row['start'],end=row['end'],repair_end=row['repair_end'],teacher_examples=(5+repair)*len(seeds))
                print('CONFIRM CHAIN',method,seeds[0],j,flush=True)
            y=x;total=1431
        self.save(final,images=np.clip(y*255,0,255).astype(np.uint8),seeds=seeds,
                  teacher_evals_per_image=total,method=method)
        return self.cached(final)

    def confirm(self):
        self.load_gpu()
        for lo in range(0,len(SEEDS),8):
            seeds=list(SEEDS[lo:lo+8]);self.get_prefix(seeds)
            print('PREFIX READY',seeds,flush=True)
            for method in METHODS:self.chain(method,seeds)
        self.evaluate()

    def evaluate(self):
        from gmmd.features import extract
        B.setup_device(self.args.device)
        arrays={};original=read_npz(B.OUT/'cache/original_features.npz')['dino']
        band=json.loads((B.OUT/'validation_complete.json').read_text())['bandwidth']['dino']
        for method in METHODS:
            path=self.out/'evaluation'/f'{method}.npz'
            if path.exists():a=self.cached(path)
            else:
                pieces=[self.cached(self.out/'chains'/method/f'{SEEDS[lo]}_{SEEDS[lo+7]}'/'final.npz') for lo in (0,8)]
                images=np.concatenate([p['images'] for p in pieces]);y=images.astype(np.float32)/255
                f=extract('dinov2_vitb14',y.copy(),device=self.args.device,batch_size=self.args.batch)
                self.save(path,images=images,dino=f,seeds=SEEDS);a=self.cached(path)
            arrays[method]=a
        reference=arrays['teacher600'];target=reference['images'].astype(np.float32)/255
        rows={};paired={}
        for method,a in arrays.items():
            y=a['images'].astype(np.float32)/255
            metrics=B.image_metrics(target,y,reference['dino'],a['dino']);paired[method]=metrics
            rows[method]=dict(paired_to_teacher600={k:stats(v) for k,v in metrics.items()},
                dino_mmd2=D.mmd2_unbiased(a['dino'],original[self.splits['val']],band),
                diversity_ratio_to_reference=diversity(a['dino'])/diversity(reference['dino']),
                teacher_evals_per_image=2000 if method=='teacher600' else 1431)
            guard_failures=0;decisions=0;component_counts=[]
            if not method.startswith('teacher'):
                for row in self.rows:
                    components=[]
                    for lo in (0,8):
                        p=self.cached(self.out/'chains'/method/f'{SEEDS[lo]}_{SEEDS[lo+7]}'/f'j{row["j"]:02d}.npz')
                        guard_failures+=int(((p['reconstruction_psnr']<20)|(p['clipping_fraction']>.10)).sum())
                        decisions+=len(p['selected']);components.extend(p['components'].ravel().tolist())
                        expected=np.zeros(8,int) if method=='first010' else np.argmin(p['scores'],axis=1)
                        np.testing.assert_array_equal(p['selected'],expected)
                    component_counts.append(np.bincount(components,minlength=4).tolist())
            rows[method].update(representation_guard_failures=guard_failures,decisions=decisions,component_counts=component_counts)
        comparisons={}
        for method in ('cov010','cov050','first010','local010','identity'):
            comparisons[method]={k:paired_interval(paired[method][k]-paired['teacher31'][k]) for k in ('ssim','cosine')}
            comparisons[method]['ssim_vs_identity']=paired_interval(paired[method]['ssim']-paired['identity']['ssim'])
        result=dict(methods=rows,paired_differences_to_teacher31=comparisons,n_prefixes=16,
                    primary='cov010',validation_selected_before_generation=True,no_seed_rejection=True,
                    protocol_sha256=sha(self.out/'protocol.json'),no_wall_clock_speed_claim=True)
        B.atomic_json(self.out/'quality.json',result)
        mosaic([arrays[m]['images'][:8]/255 for m in METHODS],self.out/'report/first8.png',list(METHODS))
        mosaic([arrays[m]['images'][8:]/255 for m in METHODS],self.out/'report/second8.png',list(METHODS))
        lines=['# Sixteen fresh paired-prefix confirmation','',
               'Every method shares the same native1400-step prefixes. No seed rejection. Teacher31 matches the hybrids31 suffix calls; teacher600 is the full fine reference. All inference candidate selection is reference-free.',
               '','| Method | Paired SSIM | Paired DINO cosine | DINO diversity / reference | Teacher calls |',
               '|---|---:|---:|---:|---:|']
        for m,r in rows.items():
            lines.append(f'| {m} | {r["paired_to_teacher600"]["ssim"]["mean"]:.4f} | {r["paired_to_teacher600"]["cosine"]["mean"]:.4f} | {r["diversity_ratio_to_reference"]:.3f} | {r["teacher_evals_per_image"]} |')
        lines+=['','![First8 fixed seeds](report/first8.png)','![Second8 fixed seeds](report/second8.png)',
                '','Sixteen prefixes are exploratory. The shared1400-call prefix remains most of the generation cost. Clean-looking outputs do not establish a benefit over teacher-only sampling.']
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
        B.atomic_json(self.out/'confirmation_complete.json',dict(passed_execution=True,images_per_method=16,methods=len(METHODS),
                      source_sha256=sha(Path(__file__)),protocol_sha256=sha(self.out/'protocol.json')))
        print('CONFIRMATION COMPLETE',json.dumps(rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8);args=p.parse_args()
    state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat());B.atomic_json(args.out/'execution.json',state)
    try:Study(args).confirm();state['status']='complete'
    except Exception as error:
        state.update(status='failed',error=repr(error));B.atomic_json(args.out/'execution.json',state);raise
    state['completed_utc']=datetime.now(timezone.utc).isoformat();B.atomic_json(args.out/'execution.json',state)


if __name__=='__main__':main()
