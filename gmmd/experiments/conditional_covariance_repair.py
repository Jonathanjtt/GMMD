"""Controlled conditional-GMM covariance calibration and chained validation.

Old models/prefixes remain immutable. Positive covariance amplitudes remain
explicit GMMs; deterministic identity/means are diagnostic controls only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from gmmd import pipeline as P
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha
from gmmd.experiments.latent_gmm_factor import diversity
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.multistep_gmm_warmstart import (
    Study as Engine, DIM, condition, draw_conditional, ve_bridge, rng_seed)
from gmmd.experiments.multistep_gmm_handoff import Study as ParentStudy, OUT as SOURCE
from gmmd.experiments.handoff_extension import OUT as HANDOFF

OUT=ROOT/'outputs/exp6_conditional_covariance_repair_2026-11-27'
PILOT_SEEDS=(880001,880002)
VARIANTS=('identity','mean','component_mean','cov010','cov025','cov050','cov100')
AMPLITUDES=dict(cov010=.1,cov025=.25,cov050=.5,cov100=1.)


def variant_draw(model,observation,seeds,interval,variant,m=4):
    draws,components,weights=draw_conditional(model,observation,seeds,interval,m=m)
    _,means,_,_,_=condition(model,observation)
    if variant=='identity':
        return np.repeat(observation[:,None],m,axis=1),components,weights
    if variant=='mean':
        mean=observation+np.einsum('nk,nkd->nd',weights,means)
        return np.repeat(mean[:,None],m,axis=1),components,weights
    base=observation[:,None]+means[np.arange(len(observation))[:,None],components]
    if variant=='component_mean':
        return base,components,weights
    amplitude=AMPLITUDES[variant]
    return base+amplitude*(draws-base),components,weights


class Study(ParentStudy):
    def __init__(self,args):
        from types import SimpleNamespace
        ParentStudy.__init__(self,SimpleNamespace(out=SOURCE,audit=HANDOFF,device=args.device,batch=args.batch))
        self.parent_protocol=self.protocol
        self.args,self.out=args,args.out
        protocol=dict(code_sha256=sha(Path(__file__)),parent_protocol_sha256=sha(SOURCE/'protocol.json'),
            parent_engine_sha256=sha(ROOT/'gmmd/experiments/multistep_gmm_handoff.py'),
            analytical_engine_sha256=sha(ROOT/'gmmd/experiments/multistep_gmm_warmstart.py'),
            bank_sha256=self.parent_protocol['bank_sha256'],latent_cache_sha256=self.parent_protocol['latent_cache_sha256'],
            checkpoint_sha256=self.parent_protocol['checkpoint_sha256'],teacher_config=self.parent_protocol['teacher_config'],
            schedule=self.rows,teacher_evaluations=self.cost,variants=list(VARIANTS),amplitudes=AMPLITUDES,
            pilot_seeds=list(PILOT_SEEDS),validation_selection_ids=self.ids['val'][:32].tolist(),
            validation_confirmation_ids=self.ids['val'][32:].tolist(),
            model_sha256={str(r['j']):sha(SOURCE/f'models/j{r["j"]:02d}/mfa.npz') for r in self.rows},
            draw='Component means and weights fixed. Scale only within-component deviations by amplitude; covariance is amplitude^2 times the original positive-definite conditional covariance.',
            controls='Identity/weighted conditional mean/component mean are diagnostic controls, not successful stochastic GMMs.',
            selection='Among positive amplitudes, maximize mean paired validation SSIM across three stages on32 fixed validation conditions; require DINO diversity at least90% of identity control. Deterministic controls never win the GMM selection.',
            continuation='Same cached two native1400 prefixes, bridge noise, repairs and candidate-score noise for every variant. Original amplitude1 chains reused with hashes.',
            validation='One unranked candidate per condition, fixed draw seeds, compare to known validation endpoints. These endpoints are evaluation-only and never used to rank inference candidates.',
            limits='Adaptive exploratory calibration after inspecting two failed chains. No blind test, new fitting, student or speed claim in this pilot.')
        path=self.out/'protocol.json'
        if path.exists():
            assert json.loads(path.read_text())==protocol,'Changed calibration protocol'
        else:
            B.atomic_json(path,protocol)
            (self.out/'source.py').write_bytes(Path(__file__).read_bytes())
        self.protocol=protocol

    def model_path(self,j):
        return SOURCE/f'models/j{j:02d}/mfa.npz'

    def model(self,j):
        path=self.model_path(j)
        a=read_npz(path)
        assert str(a['protocol_sha256'])==sha(SOURCE/'protocol.json')
        assert sha(path)==self.protocol['model_sha256'][str(j)]
        return a

    def get_prefix(self,seeds):
        path=self.out/'prefix'/f'{seeds[0]}_{seeds[-1]}.npz'
        if path.exists():
            a=self.cached(path)
            np.testing.assert_array_equal(a['seeds'],seeds)
            return a['state']
        old=SOURCE/'prefix'/path.name
        if old.exists():
            a=read_npz(old)
            assert str(a['protocol_sha256'])==sha(SOURCE/'protocol.json')
            np.testing.assert_array_equal(a['seeds'],seeds)
            self.save(path,**{k:v for k,v in a.items() if k!='protocol_sha256'},parent_path=str(old),parent_sha256=sha(old))
            return a['state']
        return ParentStudy.warm_start(self,seeds)

    def chain(self,variant,seeds):
        import torch
        folder=self.out/'chains'/variant/f'{seeds[0]}_{seeds[-1]}'
        final=folder/'final.npz'
        if final.exists():
            return self.cached(final)
        # Exact unchanged amplitude1 experiment: import, never regenerate it.
        if variant=='cov100' and tuple(seeds)==PILOT_SEEDS:
            old=SOURCE/'chains/rank4'/folder.name
            for name in [*[f'j{r["j"]:02d}.npz' for r in self.rows],'final.npz']:
                source=old/name;a=read_npz(source)
                assert str(a['protocol_sha256'])==sha(SOURCE/'protocol.json')
                target=folder/name
                if not target.exists():
                    self.save(target,**{k:v for k,v in a.items() if k!='protocol_sha256'},parent_path=str(source),parent_sha256=sha(source))
            return self.cached(final)
        x=self.get_prefix(seeds)
        for row in self.rows:
            j=row['j'];path=folder/f'j{j:02d}.npz'
            if path.exists():
                x=self.cached(path)['state'];continue
            before=self.teacher_examples
            raw=self.estimate(x,row['start']);clipped=np.clip(raw,0,1)
            obs=self.encode(clipped)
            z,comp,weights=variant_draw(self.model(j),obs,seeds,j,variant)
            images=self.decode(z.reshape(-1,DIM)).reshape(len(seeds),4,3,256,256)
            scores=self.candidate_scores(images,seeds,j)
            selected=np.argmin(scores,axis=1);clean=images[np.arange(len(seeds)),selected]
            sigma_t=self.teacher.sigma(float(self.teacher.timesteps[row['start']]))
            sigma_s=0. if row['end']==2000 else self.teacher.sigma(float(self.teacher.timesteps[row['end']]))
            noise=np.stack([np.random.default_rng(rng_seed(s,j,20)).standard_normal((3,256,256)) for s in seeds]).astype(np.float32)
            x=ve_bridge(x,clean,sigma_t,sigma_s,noise).astype(np.float32)
            repair=row['repair_end']-row['end']
            if repair:
                gens=P.Generators([rng_seed(s,j,40) for s in seeds],'suffix',self.args.device)
                state,_,nfe=P.fine_steps(self.teacher,torch.as_tensor(x,device=self.args.device),row['end'],row['repair_end'],gens,self.args.batch)
                assert nfe==repair*len(seeds)
                x=state.cpu().numpy()
            assert self.teacher_examples-before==(5+repair)*len(seeds)
            assert np.isfinite(x).all() and np.isfinite(scores).all()
            self.save(path,state=x,conditioning=obs,candidate_codes=z.astype(np.float32),
                candidates_uint8=(images*255).astype(np.uint8),chosen_clean=(clean*255).astype(np.uint8),
                selected=selected,scores=scores,components=comp,weights=weights,
                start=row['start'],end=row['end'],repair_end=row['repair_end'],
                clipping_fraction=((raw<0)|(raw>1)).mean((1,2,3)),
                teacher_examples=(5+repair)*len(seeds),model_sha256=sha(self.model_path(j)))
            print('CHAIN',variant,j,'selected',selected.tolist(),flush=True)
        self.save(final,images=np.clip(x*255,0,255).astype(np.uint8),seeds=seeds,
                  teacher_evals_per_image=self.cost['total'],gmm_draws_per_image=4*len(self.rows),variant=variant)
        return self.cached(final)

    def validation(self,ids,tag):
        from gmmd.features import extract
        B.setup_device(self.args.device)
        features=read_npz(B.OUT/'cache/original_features.npz')['dino']
        rows=[]
        positions={int(i):p for p,i in enumerate(self.ids['val'])}
        for row in self.rows:
            j=row['j']
            vc=np.concatenate([read_npz(p)['codes'] for p in sorted((SOURCE/f'conditioning/j{j:02d}').glob('val_*.npz'))]).astype(float)
            obs=vc[[positions[int(i)] for i in ids]]
            target=self.images[ids].astype(np.float32)/255
            for variant in VARIANTS:
                path=self.out/'validation'/tag/f'j{j:02d}_{variant}.npz'
                if path.exists():
                    a=self.cached(path)
                else:
                    z,comp,w=variant_draw(self.model(j),obs,ids.tolist(),j,variant,m=1)
                    y=self.decode(z[:,0]);f=extract('dinov2_vitb14',y.copy(),device=self.args.device,batch_size=self.args.batch)
                    metrics=B.image_metrics(target,y,features[ids],f)
                    self.save(path,ids=ids,images=(y*255).astype(np.uint8),codes=z[:,0].astype(np.float32),
                        dino=f,components=comp,weights=w,**metrics)
                    a=self.cached(path)
                rows.append(dict(interval=j,variant=variant,psnr=float(a['psnr'].mean()),ssim=float(a['ssim'].mean()),
                                 cosine=float(a['cosine'].mean()),diversity=diversity(a['dino'])))
                print('VALIDATION',tag,j,variant,rows[-1],flush=True)
        aggregate={}
        for variant in VARIANTS:
            subset=[r for r in rows if r['variant']==variant]
            aggregate[variant]={key:float(np.mean([r[key] for r in subset])) for key in ('psnr','ssim','cosine','diversity')}
            aggregate[variant]['diversity_ratio_to_identity']=aggregate[variant]['diversity']/aggregate['identity']['diversity']
        B.atomic_json(self.out/f'validation_{tag}.json',dict(ids=ids.tolist(),rows=rows,aggregate=aggregate,
                      protocol_sha256=sha(self.out/'protocol.json')))
        return aggregate

    def pilot(self):
        self.load_gpu();self.get_prefix(list(PILOT_SEEDS))
        outputs=[]
        for variant in VARIANTS:
            a=self.chain(variant,list(PILOT_SEEDS));outputs.append(a['images']/255)
        mosaic(outputs,self.out/'report/pilot.png',list(VARIANTS))
        aggregate=self.validation(self.ids['val'][:32],'selection')
        eligible=[v for v in AMPLITUDES if aggregate[v]['diversity_ratio_to_identity']>=.9]
        selected=max(eligible,key=lambda v:aggregate[v]['ssim']) if eligible else None
        result=dict(selected=selected,eligible=eligible,validation_selection='32 conditions, three stages, paired SSIM with diversity guard',
                    deterministic_controls_not_eligible=True,aggregate=aggregate,
                    new_generation_teacher_examples=self.teacher_examples,protocol_sha256=sha(self.out/'protocol.json'))
        B.atomic_json(self.out/'pilot_complete.json',result)
        lines=['# Conditional covariance repair pilot','',f'Selected positive covariance amplitude: {selected}.','',
               'Same two cached prefixes for every method; original amplitude1 generation reused exactly. Identity/means are controls only.',
               '','![Two-path paired ablation](report/pilot.png)','',
               '| Variant | Validation SSIM | PSNR | DINO cosine | DINO diversity / identity |',
               '|---|---:|---:|---:|---:|']
        for v,r in aggregate.items():
            lines.append(f'| {v} | {r["ssim"]:.4f} | {r["psnr"]:.2f} | {r["cosine"]:.4f} | {r["diversity_ratio_to_identity"]:.3f} |')
        lines+=['','Adaptive32-condition validation calibration, not a blind test or speed benchmark. Deterministic controls cannot establish a working stochastic GMM.']
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
        print('PILOT SELECTED',selected,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['pilot','validation-confirm'])
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--device',default='cuda');parser.add_argument('--batch',type=int,default=4)
    args=parser.parse_args();path=args.out/'execution.json'
    state=json.loads(path.read_text()) if path.exists() else {}
    state.update(status=args.stage+'_running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path,state)
    try:
        study=Study(args)
        if args.stage=='pilot':study.pilot()
        else:
            study.load_gpu();study.validation(study.ids['val'][32:],'confirmation')
    except Exception as error:
        state.update(status=args.stage+'_failed',error=repr(error));B.atomic_json(path,state);raise
    state.update(status=args.stage+'_complete',completed_utc=datetime.now(timezone.utc).isoformat());B.atomic_json(path,state)


if __name__=='__main__':main()
