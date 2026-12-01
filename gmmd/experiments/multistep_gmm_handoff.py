"""Stage2: gated native VQ conditional GMM fitting and two fresh complete paths.

Uses the existing forward-noised endpoint approximation, with an explicit
on-trajectory handoff gate. It does not claim measured teacher transition fits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np

from gmmd import pipeline as P
from gmmd.experiments import latent_bank as B
from gmmd.experiments.handoff_diagnostic import OUT as AUDIT, nearest_rms, psnr
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha
from gmmd.experiments.latent_joint_mfa import expectation, initialize, fit_em
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.multistep_gmm_warmstart import (
    Study as Engine, DIM, chunks, condition, draw_conditional, ve_bridge, rng_seed, choose)

OUT = ROOT/'outputs/exp6_multistep_handoff_2026-11-27'
PARENT = ROOT/'outputs/exp6_multistep_gmm_n10_m4'
SEEDS = (880001,880002)


def schedule(handoff):
    if handoff not in (400,616,800,1000,1216,1400):
        raise ValueError('Unsupported handoff')
    rows = []
    start = handoff
    for j in range(handoff//200,10):
        end = 200*(j+1)
        if end <= start:
            continue
        repair_end = end+16 if j in (2,5,8) else end
        rows.append(dict(j=j,start=start,end=end,repair_end=repair_end))
        start = repair_end
    assert start == 2000 and len(rows) >= 2
    return rows


def budget(handoff, rows):
    repairs = sum(r['repair_end']-r['end'] for r in rows)
    return dict(prefix=handoff,conditioning=len(rows),ranking=4*len(rows),repair=repairs,
                total=handoff+5*len(rows)+repairs)


class Study(Engine):
    def __init__(self, args):
        self.args, self.out = args,args.out
        audit = args.audit
        self.audit = audit
        result = json.loads((audit/'result.json').read_text())
        assert result['passed'], 'Stage1 did not pass; refusing GMM preparation or fitting'
        assert result['protocol_sha256'] == sha(audit/'protocol.json')
        audit_protocol = json.loads((audit/'protocol.json').read_text())
        assert sha(ROOT/audit_protocol.get('code_module','gmmd/experiments/handoff_diagnostic.py')) == audit_protocol['code_sha256']
        if 'diagnostic_engine_sha256' in audit_protocol:
            assert sha(ROOT/'gmmd/experiments/handoff_diagnostic.py') == audit_protocol['diagnostic_engine_sha256']
        self.handoff = result['handoff_index']
        selected = next(r for r in result['rows'] if r['index']==self.handoff)
        assert all(selected['checks'].values())
        self.rows = schedule(self.handoff)
        self.cost = budget(self.handoff,self.rows)
        self.images,self.splits = B.bank()
        self.train = B.nested_order(self.splits['train'])
        self.ids = dict(train=self.train,val=self.splits['val'])
        cache = read_npz(B.OUT/'cache/vq_f4.npz')
        self.codes = cache['latents'].reshape(1024,-1).astype(float)
        self.mean = self.codes[self.train].mean(0)
        self.scale = float(np.sqrt(self.codes[self.train].var(0).mean()))
        self.clean = (self.codes-self.mean)/self.scale
        parent = json.loads((PARENT/'protocol.json').read_text())
        protocol = dict(code_sha256=sha(Path(__file__)),
            analytical_engine_sha256=sha(ROOT/'gmmd/experiments/multistep_gmm_warmstart.py'),
            pipeline_sha256=sha(ROOT/'gmmd/pipeline.py'),
            bank_sha256=sha(B.BANK),latent_cache_sha256=sha(B.OUT/'cache/vq_f4.npz'),
            checkpoint_sha256=parent['checkpoint_sha256'],teacher_config=parent['teacher_config'],
            handoff_result_sha256=sha(audit/'result.json'),handoff_protocol_sha256=sha(audit/'protocol.json'),
            handoff_index=self.handoff,schedule=self.rows,teacher_evaluations=self.cost,
            K=4,rank=8,dimension=DIM,pca=False,candidates=4,retain=1,seeds=list(SEEDS),
            train_ids=self.train.tolist(),val_ids=self.ids['val'].tolist(),test_unused=True,
            fit=dict(max_iter=80,tol_per_dim=1e-5,seed=20261127),
            training='Joint MFA of teacher-clean-estimate VQ codes and residual to saved clean endpoint codes; forward-noised train768 / val128. Not measured reverse-teacher transition data.',
            prefix='Native fine teacher steps until the validated handoff; full prefix cost charged. Two fresh seeds, distinct from the handoff diagnostic.',
            bridge='Conditional clean-latent GMM proposal decoded then Gaussian VE bridge; explicit advancing time and scheduled16-fine-step repairs.',
            ranking='Four candidates scored by fixed-sigma0.5 teacher denoising consistency; unvalidated image-quality proxy.',
            chain_guards=dict(min_psnr_db=20.,max_clip_fraction=.10,max_forward_distance_ratio=2.),
            fresh_prefix_guard='Check both new prefix paths against unchanged guards before preparing full training features or fitting; cache prefix for the later chain. Two extra diagnostic score examples.',
            output_scope='Fit every remaining conditional GMM and validate two complete rank4 paths; no16-image formal comparison.',
            no_bank_expansion=True,no_student_training=True,no_acceleration=True,
            parent_protocol_sha256=sha(PARENT/'protocol.json'))
        path = self.out/'protocol.json'
        if path.exists():
            assert json.loads(path.read_text()) == protocol, 'Stage2 protocol changed'
        else:
            B.atomic_json(path,protocol)
            (self.out/'source.py').write_bytes(Path(__file__).read_bytes())
        self.protocol = protocol

    def cached(self,path):
        a = read_npz(path)
        assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
        return a

    def save(self,path,**values):
        B.atomic_npz(path,protocol_sha256=sha(self.out/'protocol.json'),**values)

    def prep_part(self,row,split,lo,hi):
        path = self.prep_path(row['j'],split,lo,hi)
        ids = self.ids[split][lo:hi]
        if path.exists():
            a = self.cached(path)
            np.testing.assert_array_equal(a['ids'],ids)
            return a
        parent_path = PARENT/'conditioning'/f"j{row['j']:02d}"/path.name
        if parent_path.exists():
            parent = json.loads((PARENT/'protocol.json').read_text())
            for key in ['bank_sha256','latent_cache_sha256','checkpoint_sha256','teacher_config','train_ids','val_ids','dimension']:
                assert parent[key] == self.protocol[key], key
            assert parent['schedule'][row['j']] == row
            assert sha(PARENT/'source.py') == parent['code_sha256']
            a = read_npz(parent_path)
            assert str(a['protocol_sha256']) == sha(PARENT/'protocol.json')
            np.testing.assert_array_equal(a['ids'],ids)
            self.save(path,**{k:v for k,v in a.items() if k!='protocol_sha256'},
                      parent_path=str(parent_path),parent_sha256=sha(parent_path))
            print('REUSE',row['j'],split,lo,hi,flush=True)
            return self.cached(path)
        index = row['start'];t = float(self.teacher.timesteps[index])
        noise = np.stack([np.random.default_rng(rng_seed(i,row['j'],1)).standard_normal((3,256,256)) for i in ids]).astype(np.float32)
        x = self.images[ids].astype(np.float32)/255+self.teacher.sigma(t)*noise
        raw = self.estimate(x,index);clipped = np.clip(raw,0,1)
        codes = self.encode(clipped)
        extra = {}
        if split == 'train' and lo == 0:
            rec = self.decode(codes[:4])
            extra = dict(preview_condition=(clipped[:4]*255).astype(np.uint8),
                         preview_reconstruction=(rec*255).astype(np.uint8),
                         reconstruction_psnr=psnr(clipped[:4],rec))
        self.save(path,ids=ids,codes=codes.astype(np.float32),
                  clipping_fraction=((raw<0)|(raw>1)).mean((1,2,3)),**extra)
        print('PREP',row['j'],split,lo,hi,flush=True)
        return self.cached(path)

    def prepare(self):
        self.load_gpu()
        prefix = self.warm_start(list(SEEDS))
        raw = self.estimate(prefix,self.handoff);clipped = np.clip(raw,0,1)
        obs = self.encode(clipped);rec = self.decode(obs)
        with np.load(self.audit/f'probes/grid{self.handoff:04d}.npz') as controls:
            shift = nearest_rms(obs,controls['train_control_codes'])/max(float(controls['val_nearest_rms'].max()),1e-12)
        reconstruction = psnr(clipped,rec)
        clipping = ((raw<0)|(raw>1)).mean((1,2,3))
        checks = dict(reconstruction=bool(reconstruction.min()>=20.),clipping=bool(clipping.max()<=.10),
                      forward_distribution=bool(shift.max()<=2.))
        B.atomic_json(self.out/'fresh_prefix_check.json',dict(passed=all(checks.values()),checks=checks,
            seeds=list(SEEDS),handoff=self.handoff,reconstruction_psnr=reconstruction.tolist(),
            clipping_fraction=clipping.tolist(),forward_distance_ratio=shift.tolist(),
            additional_diagnostic_teacher_examples=len(SEEDS)))
        mosaic([clipped,rec],self.out/'report/fresh_prefix.png',['Fresh teacher-prefix estimates','Frozen VQ reconstruction'])
        assert all(checks.values()), 'Fresh prefix paths failed the handoff guard before GMM fitting'
        for row in self.rows:
            for split in ('train','val'):
                for lo,hi in chunks(len(self.ids[split])):
                    self.prep_part(row,split,lo,hi)
            train = self.conditioning(row['j'],'train')
            val = self.conditioning(row['j'],'val')
            control_path = self.out/'controls'/f"j{row['j']:02d}.npz"
            if not control_path.exists():
                self.save(control_path,train_codes=train[:32],val_codes=val[:16],
                          val_nearest_rms=nearest_rms(val[:16],train[:32]))
            else:
                self.cached(control_path)
        B.atomic_json(self.out/'prep_complete.json',dict(completed=True,train=768,val=128,
                      intervals=len(self.rows),protocol_sha256=sha(self.out/'protocol.json')))

    def fit(self):
        assert json.loads((self.out/'prep_complete.json').read_text())['completed']
        for row in self.rows:
            j = row['j'];path = self.model_path(j)
            if path.exists():
                self.model(j)
                continue
            start = time.perf_counter()
            c = self.conditioning(j,'train');residual = self.clean[self.train]-c
            x = np.concatenate([c,residual],axis=1)
            floor = np.maximum(.05*x.var(0),np.concatenate([np.full(DIM,.05),np.full(DIM,1e-6)]))
            initial = initialize(x,4,8,20261127+j,floor)
            def progress(it,ll,gain,model):
                if it == 1 or it%5 == 0:
                    p = dict(interval=j,iteration=it,train_loglik_per_dim=ll,gain_per_dim=gain)
                    B.atomic_json(path.with_name('progress.json'),p)
                    print('FIT',p,flush=True)
            model,meta = fit_em(x,initial,floor,max_iter=80,tol_per_dim=1e-5,progress=progress)
            vc = self.conditioning(j,'val');vy = self.clean[self.ids['val']]-vc
            for split,obs,target in [('train',c,residual),('val',vc,vy)]:
                joint_ll = expectation(np.concatenate([obs,target],axis=1),model)[0]
                obs_ll = condition(model,obs)[-1]
                meta[split+'_conditional_loglik_per_dim'] = float((joint_ll-obs_ll).mean()/DIM)
            _,resp,_ = expectation(x,model)
            meta.update(interval=j,fit_cpu_s=time.perf_counter()-start,K=4,rank=8,
                        assignments=np.bincount(resp.argmax(1),minlength=4).tolist())
            self.save(path,**model,train_ids=self.train,noise_floor=floor,metadata_json=json.dumps(meta))
            B.atomic_json(path.with_name('fit.json'),meta)
            print('MODEL COMPLETE',j,meta['assignments'],flush=True)
        B.atomic_json(self.out/'fit_complete.json',dict(completed=True,models=len(self.rows),
                      protocol_sha256=sha(self.out/'protocol.json')))

    def warm_start(self,seeds):
        import torch
        path = self.out/'prefix'/f'{seeds[0]}_{seeds[-1]}.npz'
        if path.exists():
            a = self.cached(path)
            assert int(a['start'])==0 and int(a['end'])==self.handoff
            assert np.isfinite(a['state']).all()
            np.testing.assert_array_equal(a['seeds'],seeds)
            return a['state']
        x = P.prior_sample(self.teacher,seeds)
        gens = P.Generators([rng_seed(s,100,50) for s in seeds],'coarse',self.args.device)
        before = self.teacher_examples
        x,_,nfe = P.fine_steps(self.teacher,x,0,self.handoff,gens,self.args.batch)
        assert self.teacher_examples-before == nfe == self.handoff*len(seeds)
        self.save(path,state=x.cpu().numpy(),seeds=seeds,start=0,end=self.handoff,
                  steps=self.handoff,actual_teacher_examples=nfe)
        return x.cpu().numpy()

    def generate(self):
        import torch
        assert json.loads((self.out/'fit_complete.json').read_text())['completed']
        self.load_gpu()
        seeds = list(SEEDS);x = self.warm_start(seeds)
        folder = self.out/'chains/rank4'/f'{seeds[0]}_{seeds[-1]}'
        for row in self.rows:
            j = row['j'];path = folder/f'j{j:02d}.npz'
            if path.exists():
                a = self.cached(path)
                assert str(a['model_sha256']) == sha(self.model_path(j))
                x = a['state'];continue
            before = self.teacher_examples
            raw = self.estimate(x,row['start']);clipped = np.clip(raw,0,1)
            obs = self.encode(clipped);rec = self.decode(obs)
            reconstruction = psnr(clipped,rec)
            clipping = ((raw<0)|(raw>1)).mean((1,2,3))
            controls = self.cached(self.out/'controls'/f'j{j:02d}.npz')
            shift = nearest_rms(obs,controls['train_codes'])/max(float(controls['val_nearest_rms'].max()),1e-12)
            checks = dict(reconstruction=bool(reconstruction.min()>=20.),clipping=bool(clipping.max()<=.10),
                          forward_distribution=bool(shift.max()<=2.))
            check = dict(interval=j,index=row['start'],reconstruction_psnr=reconstruction.tolist(),
                         clipping_fraction=clipping.tolist(),forward_distance_ratio=shift.tolist(),checks=checks)
            B.atomic_json(folder/f'j{j:02d}_conditioning.json',check)
            mosaic([clipped,rec],self.out/f'report/conditioning_j{j:02d}.png',['Actual chained teacher estimate','VQ reconstruction'])
            assert all(checks.values()), f'Actual chain conditioning guard failed at interval{j}: {check}'
            z,comp,weights = draw_conditional(self.model(j),obs,seeds,j)
            images = self.decode(z.reshape(-1,DIM)).reshape(len(seeds),4,3,256,256)
            scores = self.candidate_scores(images,seeds,j)
            selected = choose(scores,'rank4');clean = images[np.arange(len(seeds)),selected]
            sigma_t = self.teacher.sigma(float(self.teacher.timesteps[row['start']]))
            sigma_s = 0. if row['end']==2000 else self.teacher.sigma(float(self.teacher.timesteps[row['end']]))
            noise = np.stack([np.random.default_rng(rng_seed(s,j,20)).standard_normal((3,256,256)) for s in seeds]).astype(np.float32)
            x = ve_bridge(x,clean,sigma_t,sigma_s,noise).astype(np.float32)
            repair = row['repair_end']-row['end']
            if repair:
                gens = P.Generators([rng_seed(s,j,40) for s in seeds],'suffix',self.args.device)
                state,_,nfe = P.fine_steps(self.teacher,torch.as_tensor(x,device=self.args.device),row['end'],row['repair_end'],gens,self.args.batch)
                assert nfe == repair*len(seeds)
                x = state.cpu().numpy()
            assert self.teacher_examples-before == (5+repair)*len(seeds)
            assert np.isfinite(x).all() and np.isfinite(scores).all()
            self.save(path,state=x,conditioning=obs,candidate_codes=z.astype(np.float32),
                      candidates_uint8=(images*255).astype(np.uint8),selected=selected,scores=scores,
                      components=comp,weights=weights,chosen_clean=(clean*255).astype(np.uint8),
                      start=row['start'],end=row['end'],repair_end=row['repair_end'],
                      teacher_examples_by_role=np.array([len(seeds),4*len(seeds),repair*len(seeds)]),
                      conditioning_reconstruction_psnr=reconstruction,conditioning_clip_fraction=clipping,
                      forward_distance_ratio=shift,model_sha256=sha(self.model_path(j)))
            print('CHAIN',j,'selected',selected.tolist(),'PSNR',reconstruction.tolist(),flush=True)
        final = folder/'final.npz'
        if not final.exists():
            self.save(final,images=np.clip(x*255,0,255).astype(np.uint8),seeds=seeds,
                      teacher_evals_per_image=self.cost['total'],gmm_intervals=len(self.rows),
                      gmm_draws_per_image=4*len(self.rows))
        stages = [self.cached(folder/f'j{r["j"]:02d}.npz') for r in self.rows]
        mosaic([p['chosen_clean']/255 for p in stages],self.out/'report/trajectory.png',
               [f'Interval{r["j"]+1}: selected proposal' for r in self.rows])
        panels,labels = [],[]
        for row,p in zip(self.rows,stages):
            for b in range(len(seeds)):
                panels.append(p['candidates_uint8'][b]/255)
                labels.append(f'Interval{row["j"]+1} path{b+1} selected{int(p["selected"][b])+1}')
        mosaic(panels,self.out/'report/candidates.png',labels)
        mosaic([self.cached(final)['images']/255],self.out/'report/final.png',['Two complete rank4 paths'])
        self.verify()

    def verify(self):
        prefix = self.cached(self.out/'prefix'/f'{SEEDS[0]}_{SEEDS[-1]}.npz')
        assert int(prefix['actual_teacher_examples']) == len(SEEDS)*self.handoff
        nfe = int(prefix['actual_teacher_examples']);decisions = 0
        for row in self.rows:
            model = self.model(row['j'])
            meta = json.loads(str(model['metadata_json']))
            assert meta['monotonic_loglik'] and (model['noise']>=model['noise_floor']).all()
            np.testing.assert_allclose(model['weights'].sum(),1.,atol=1e-12)
            path = self.out/'chains/rank4'/f'{SEEDS[0]}_{SEEDS[-1]}'/f'j{row["j"]:02d}.npz'
            a = self.cached(path)
            assert str(a['model_sha256']) == sha(self.model_path(row['j']))
            assert (int(a['start']),int(a['end']),int(a['repair_end'])) == (row['start'],row['end'],row['repair_end'])
            assert np.isfinite(a['state']).all() and np.isfinite(a['scores']).all()
            z,c,w = draw_conditional(model,a['conditioning'],list(SEEDS),row['j'])
            np.testing.assert_allclose(z,a['candidate_codes'],atol=1e-5,rtol=1e-6)
            np.testing.assert_array_equal(c,a['components'])
            np.testing.assert_allclose(w,a['weights'],atol=1e-12)
            np.testing.assert_array_equal(a['selected'],choose(a['scores'],'rank4'))
            np.testing.assert_array_equal(a['teacher_examples_by_role'],[2,8,2*(row['repair_end']-row['end'])])
            nfe += int(a['teacher_examples_by_role'].sum());decisions += len(SEEDS)
        assert nfe == len(SEEDS)*self.cost['total']
        final = self.cached(self.out/'chains/rank4'/f'{SEEDS[0]}_{SEEDS[-1]}'/'final.npz')
        np.testing.assert_array_equal(final['images'],np.clip(a['state']*255,0,255).astype(np.uint8))
        audit = dict(passed=True,paths=2,models=len(self.rows),decisions=decisions,
                     teacher_evals_per_image=self.cost['total'],total_logical_teacher_examples=nfe,
                     protocol_sha256=sha(self.out/'protocol.json'),candidate_draws_verified=True,
                     no_formal_quality_comparison=True,no_acceleration_claim=True)
        B.atomic_json(self.out/'chain_smoke_complete.json',audit)
        lines = ['# Stage2: conditional GMM chain smoke','',
                 f'Validated native fine teacher prefix:0..{self.handoff}; {len(self.rows)} conditional GMM intervals,4 candidates each, two fresh complete paths.',
                 '',f'Teacher evaluations per image: {self.cost}. No acceleration claim.',
                 '','All conditional MFA fits, candidate draws, selection indices and logical call counts were audited from saved arrays.',
                 '','![Selected proposals](report/trajectory.png)','![Final two paths](report/final.png)',
                 '','This is a two-path execution check, not evidence of good image quality. Forward endpoint training remains an approximation; candidate ranking remains unvalidated.',
                 '','The16-image three-method comparison is a later stage and has not been launched.']
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prep','fit','chain-smoke'])
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--audit',type=Path,default=AUDIT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=4)
    args = p.parse_args()
    path = args.out/'execution.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    state['status'] = args.stage+'_running'
    state.setdefault('stages',{})[args.stage] = dict(job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path,state)
    try:
        study = Study(args)
        if args.stage=='prep': study.prepare()
        elif args.stage=='fit': study.fit()
        else: study.generate()
        state.update(status=args.stage+'_complete')
        state['stages'][args.stage]['completed_utc'] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        state.update(status=args.stage+'_failed',error=repr(error))
        B.atomic_json(path,state)
        raise
    B.atomic_json(path,state)


if __name__=='__main__':
    main()
