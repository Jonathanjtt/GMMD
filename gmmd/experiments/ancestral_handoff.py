"""Four-path bounded test of coarse ancestral VE prefixes at grid400."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from gmmd import pipeline as P
from gmmd.experiments import latent_bank as B
from gmmd.experiments.handoff_diagnostic import SEEDS, psnr
from gmmd.experiments.handoff_extension import OUT as AUDIT
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.multistep_gmm_handoff import Study as ParentStudy, OUT as SOURCE
from gmmd.experiments.multistep_gmm_warmstart import rng_seed

OUT=ROOT/'outputs/exp6_ancestral_handoff_2026-11-27'


def ancestral_steps(teacher,x,start,end,steps,gens,batch=4):
    """Coarse VE ancestral update using continuous marginal sigma at grid boundaries.

    Unlike Euler reverse diffusion, the Gaussian bridge innovation variance is
    sigma_s^2*(1-sigma_s^2/sigma_t^2). Tweedie mean uses the same continuous sigma
    as the model's score conditioning. No raw-state clipping or VQ is involved.
    """
    import torch
    count=0;mean=x
    with torch.no_grad():
        for a,b in P.coarse_blocks(start,end,steps):
            st=teacher.sigma(float(teacher.timesteps[a]))
            ss=0. if b==teacher.sde.N else teacher.sigma(float(teacher.timesteps[b]))
            score,n=P._score(teacher,x,teacher.timesteps[a],batch)
            mean=x+(st**2-ss**2)*score
            std=ss*np.sqrt(max(0.,1-(ss/st)**2))
            x=mean+std*gens.randn(x.shape[1:]).to(x.dtype)
            count+=n
    return x,mean,count


class Study(ParentStudy):
    def __init__(self,args):
        from types import SimpleNamespace
        ParentStudy.__init__(self,SimpleNamespace(out=SOURCE,audit=AUDIT,device=args.device,batch=args.batch))
        parent=self.protocol
        self.args,self.out=args,args.out
        protocol=dict(code_sha256=sha(Path(__file__)),parent_protocol_sha256=sha(SOURCE/'protocol.json'),
            checkpoint_sha256=parent['checkpoint_sha256'],teacher_config=parent['teacher_config'],
            bank_sha256=parent['bank_sha256'],latent_cache_sha256=parent['latent_cache_sha256'],
            seeds=list(SEEDS),start=0,end=400,steps=[32,64],
            marginal='Continuous sigma(t) at both coarse-block boundaries; Tweedie mean/score and noise convention match.',
            purpose='Separate coarse reverse-diffusion innovation variance from representation and learned-score errors.',
            guards=dict(min_psnr_db=20.,max_clip_fraction=.10),
            comparisons='Reuse original four-path fine400 state and first-two-path coarse32 measurements; never regenerate old prefixes.',
            maximum_new_teacher_examples=400,no_gmm_fit=True,no_bank_expansion=True)
        path=self.out/'protocol.json'
        if path.exists():assert json.loads(path.read_text())==protocol
        else:
            B.atomic_json(path,protocol);(self.out/'source.py').write_bytes(Path(__file__).read_bytes())
        self.protocol=protocol

    def run(self):
        self.load_gpu();rows=[];panels=[];labels=[]
        for steps in (32,64):
            path=self.out/f'ancestral{steps}.npz'
            if path.exists():a=self.cached(path)
            else:
                x=P.prior_sample(self.teacher,list(SEEDS))
                gens=P.Generators([rng_seed(s,100,50) for s in SEEDS],'coarse',self.args.device)
                before=self.teacher_examples
                x,_,nfe=ancestral_steps(self.teacher,x,0,400,steps,gens,self.args.batch)
                assert self.teacher_examples-before==nfe==steps*len(SEEDS)
                state=x.cpu().numpy();raw=self.estimate(state,400);clipped=np.clip(raw,0,1)
                codes=self.encode(clipped);rec=self.decode(codes)
                self.save(path,state=state,seeds=SEEDS,raw_estimate=raw,conditioning=clipped,
                    reconstruction=rec,codes=codes,reconstruction_psnr=psnr(clipped,rec),
                    clipping_fraction=((raw<0)|(raw>1)).mean((1,2,3)),
                    state_std=state.std((1,2,3)),new_teacher_examples=nfe+len(SEEDS))
                a=self.cached(path)
            passed=bool(a['reconstruction_psnr'].min()>=20. and a['clipping_fraction'].max()<=.10)
            row=dict(steps=steps,state_std=a['state_std'].tolist(),
                     expected_sigma=self.teacher.sigma(float(self.teacher.timesteps[400])),
                     reconstruction_psnr=a['reconstruction_psnr'].tolist(),clipping_fraction=a['clipping_fraction'].tolist(),
                     engineering_gate_passed=passed)
            rows.append(row);panels.extend([a['conditioning'],a['reconstruction']]);labels.extend([f'Ancestral{steps}: teacher estimate at400','VQ reconstruction'])
            print('ANCESTRAL',json.dumps(row),flush=True)
        mosaic(panels,self.out/'comparison.png',labels)
        result=dict(rows=rows,passed=any(r['engineering_gate_passed'] for r in rows),
                    new_teacher_examples=sum(int(self.cached(self.out/f'ancestral{s}.npz')['new_teacher_examples']) for s in (32,64)),
                    protocol_sha256=sha(self.out/'protocol.json'),
                    limitation='Four paths; engineering reconstruction gate, not a GMM quality claim or a causal proof about all prior failures.')
        assert result['new_teacher_examples']<=400
        B.atomic_json(self.out/'result.json',result)
        (self.out/'REPORT.md').write_text('# Coarse ancestral handoff check\n\n'+json.dumps(result,indent=2)+'\n\n![Comparison](comparison.png)\n')
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=4);args=p.parse_args()
    state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(args.out/'execution.json',state)
    try:
        result=Study(args).run();state.update(status='complete',gate_passed=result['passed'])
    except Exception as error:
        state.update(status='failed',error=repr(error));B.atomic_json(args.out/'execution.json',state);raise
    state['completed_utc']=datetime.now(timezone.utc).isoformat();B.atomic_json(args.out/'execution.json',state)


if __name__=='__main__':main()
