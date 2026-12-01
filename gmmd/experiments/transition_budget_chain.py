"""Matched full-chain check of the validation-selected optimization extension."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from gmmd import diagnostics as D, pipeline as P
from gmmd.experiments import latent_bank as B, transition_student as S
from gmmd.experiments import transition_student_evaluation as E
from gmmd.experiments.ancestral_handoff import ancestral_steps
from gmmd.experiments.conditional_chain_confirmation import paired_interval
from gmmd.experiments.latent_feasibility import ROOT, sha, stats
from gmmd.experiments.latent_gmm_factor import diversity
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.transition_budget_extension import OUT as TRAINED
from gmmd.features import extract

OUT=TRAINED/'chain_evaluation'
METHODS=('k1_first','k1_rank','k4_first','k4_rank')


class Evaluation(E.Evaluation):
    def __init__(self,args):
        self.args,self.out=args,args.out
        parent=json.loads((S.OUT/'protocol.json').read_text())
        protocol=dict(source_sha256=sha(Path(__file__)),
            parent_protocol_sha256=sha(S.OUT/'protocol.json'),
            engine_sha256=sha(ROOT/'gmmd/experiments/transition_student_evaluation.py'),
            training_protocol_sha256=sha(TRAINED/'protocol.json'),
            methods=list(METHODS),test_roots=S.SPLITS['test'],
            checkpoints={str(k):sha(TRAINED/f'models/k{k}/best.pt') for k in (1,4)},
            reused_controls={m:sha(S.OUT/f'evaluation/{m}.npz') for m in E.METHODS},
            design='Same16 previously inspected Exp7 test roots, same4-candidate noise, ranking and16 teacher repair updates;39 suffix calls/image. Original teacher39/native and4k images reused. No fresh-population confirmation or acceleration claim.',
            selection='Only validation NLL selects checkpoints; all four methods and all16 roots reported. Extension was motivated by unfinished training, not selected by test outcomes.')
        path=self.out/'protocol.json'
        if path.exists():assert json.loads(path.read_text())==protocol
        else:B.atomic_json(path,protocol);(self.out/'source.py').write_bytes(Path(__file__).read_bytes())
        self.teacher=S.load_teacher(parent,args.device);self.examples=0
        original=self.teacher._score_fn
        def counted(x,t):self.examples+=len(x);return original(x,t)
        self.teacher._score_fn=counted
        self.models={}
        for k in (1,4):
            packet=torch.load(TRAINED/f'models/k{k}/best.pt',map_location=args.device,weights_only=False)
            assert packet['protocol_sha256']==sha(TRAINED/'protocol.json')
            model=S.MixtureStudent(k).to(args.device).eval();model.load_state_dict(packet['model'])
            model.requires_grad_(False);self.models[k]=model
        self.rank_time=np.log(.5/self.teacher.sde.sigma_min)/np.log(self.teacher.sde.sigma_max/self.teacher.sde.sigma_min)
        # Inherited save/cache helpers bind every artifact to this protocol.
        (self.out/'evaluation_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        B.setup_device(args.device)

    @torch.no_grad()
    def chain(self,method,seeds):
        folder=self.out/'chains'/method/f'{seeds[0]}_{seeds[-1]}'
        if (folder/'final.npz').exists():return self.cached(folder/'final.npz')
        state=np.concatenate([S.read(S.OUT,S.OUT/f'data/test/{s}_j0.npz')['state'] for s in seeds])
        model=self.models[int(method[1])];before=self.examples
        for row in S.ROWS:
            path=folder/f'j{row["j"]}.npz'
            if path.exists():state=self.cached(path)['state'];continue
            local_before=self.examples;start=state.copy()
            clean,base,scales,times=self.input_parameters(state,row)
            params=model(torch.as_tensor(state,device=self.args.device),clean,scales,times)
            residual,components,weights=S.draw(params,seeds,row['j'])
            candidates=base.cpu().numpy()[:,None]+scales[:,2].cpu().numpy()[:,None,None,None,None]*residual.reshape(len(seeds),4,3,256,256)
            scores,shown=self.rank(candidates,seeds,row)
            selected=np.argmin(scores,1) if method.endswith('rank') else np.zeros(len(seeds),int)
            state=candidates[np.arange(len(seeds)),selected]
            if row['repair_end']>row['end']:
                gens=P.Generators([S.seed_for(s,30+row['j']) for s in seeds],'suffix',self.args.device)
                state=P.fine_steps(self.teacher,torch.as_tensor(state,device=self.args.device),row['end'],row['repair_end'],gens,self.args.batch)[0].cpu().numpy()
            expected=(1+(4 if row['end']==2000 else 8)+row['repair_end']-row['end'])*len(seeds)
            assert self.examples-local_before==expected
            assert np.isfinite(state).all() and np.isfinite(scores).all()
            self.save(path,start_state=start,state=state,clean=clean.cpu().numpy(),baseline=base.cpu().numpy(),
                scales=scales.cpu().numpy(),times=times.cpu().numpy(),candidates=candidates,components=components,weights=weights,
                candidate_visible=(shown*255).astype(np.uint8),scores=scores,selected=selected,seeds=seeds,
                teacher_examples=expected,row_json=json.dumps(row))
            print('BUDGET CHAIN',method,seeds,row['j'],flush=True)
        self.save(folder/'final.npz',images=np.clip(state*255,0,255).astype(np.uint8),seeds=seeds,
                  teacher_evals_per_image=1039,new_teacher_examples=self.examples-before)
        return self.cached(folder/'final.npz')

    def quality(self):
        arrays={f'old_{m}':S.read(S.OUT,S.OUT/f'evaluation/{m}.npz') for m in METHODS}
        arrays.update({m:S.read(S.OUT,S.OUT/f'evaluation/{m}.npz') for m in ('teacher39','teacher1000')})
        for method in METHODS:
            path=self.out/f'evaluation/{method}.npz'
            if not path.exists():
                images=np.concatenate([self.cached(self.out/f'chains/{method}/{S.SPLITS["test"][lo]}_{S.SPLITS["test"][lo+3]}/final.npz')['images'] for lo in range(0,16,4)])
                self.save(path,images=images,seeds=S.SPLITS['test'],dino=extract('dinov2_vitb14',images.astype(np.float32)/255,device=self.args.device,batch_size=self.args.batch))
            arrays[f'new_{method}']=self.cached(path)
        ref=arrays['teacher1000'];metrics={};summary={}
        with np.load(B.OUT/'cache/original_features.npz',allow_pickle=False) as f:bank=f['dino']
        _,splits=B.bank();band=json.loads((B.OUT/'validation_complete.json').read_text())['bandwidth']['dino']
        for method,a in arrays.items():
            m=B.image_metrics(ref['images'].astype(np.float32)/255,a['images'].astype(np.float32)/255,ref['dino'],a['dino']);metrics[method]=m
            summary[method]=dict(paired={k:stats(v) for k,v in m.items()},dino_mmd2=D.mmd2_unbiased(a['dino'],bank[splits['val']],band),diversity_ratio=diversity(a['dino'])/diversity(ref['dino']))
        pairs=[(f'new_{m}',f'old_{m}') for m in METHODS]+[(f'new_{m}','teacher39') for m in METHODS]+[('new_k4_rank','new_k1_rank'),('new_k4_first','new_k1_first')]
        comparisons={f'{a}_minus_{b}':{k:paired_interval(metrics[a][k]-metrics[b][k]) for k in ('ssim','cosine')} for a,b in pairs}
        result=dict(methods=summary,comparisons=comparisons,n_roots=16,no_seed_rejection=True,no_acceleration_claim=True,
                    limits='Reused previously inspected roots; descriptive optimization-budget control, not new population confirmation.')
        B.atomic_json(self.out/'quality.json',result)
        order=['teacher1000','teacher39']+[f'{age}_{m}' for m in METHODS for age in ('old','new')]
        for lo,name in [(0,'first8'),(8,'second8')]:mosaic([arrays[m]['images'][lo:lo+8]/255 for m in order],self.out/f'report/{name}.png',order)
        B.atomic_json(self.out/'evaluation_complete.json',dict(completed=True,quality_sha256=sha(self.out/'quality.json'),new_teacher_examples_this_invocation=self.examples))
        print('BUDGET QUALITY',json.dumps(result),flush=True)

    def run(self):
        for lo in range(0,16,4):
            for method in METHODS:self.chain(method,S.SPLITS['test'][lo:lo+4])
        self.quality()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8);args=p.parse_args();S.setup(args.device)
    state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'));path=args.out/'execution.json';B.atomic_json(path,state)
    try:Evaluation(args).run();state['status']='complete'
    except Exception as e:state.update(status='failed',error=repr(e));B.atomic_json(path,state);raise
    B.atomic_json(path,state)


if __name__=='__main__':main()
