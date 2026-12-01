"""Bounded lower-noise follow-up after every original handoff failed.

Preserves the failed experiment and its guards, reuses its four grid1000
states, and adds only grid1216/1400. This is an adaptive diagnostic follow-up.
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
from gmmd.experiments.handoff_diagnostic import Study as ParentStudy, OUT as PARENT, SEEDS, GUARDS, decide
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha

OUT = ROOT/'outputs/exp6_handoff_lownoise_2026-11-27'
INDICES = (1216,1400)


class Study(ParentStudy):
    def __init__(self,args):
        self.args,self.out = args,args.out
        result = json.loads((PARENT/'result.json').read_text())
        assert not result['passed'] and result['protocol_sha256']==sha(PARENT/'protocol.json')
        self.images,self.splits = B.bank()
        self.train = B.nested_order(self.splits['train'])
        cache = read_npz(B.OUT/'cache/vq_f4.npz')
        self.codes = cache['latents'].reshape(1024,-1).astype(float)
        self.mean = self.codes[self.train].mean(0)
        self.scale = float(np.sqrt(self.codes[self.train].var(0).mean()))
        self.clean = (self.codes-self.mean)/self.scale
        protocol = json.loads((PARENT/'protocol.json').read_text())
        protocol.update(code_sha256=sha(Path(__file__)),code_module='gmmd/experiments/handoff_extension.py',
            parent_result_sha256=sha(PARENT/'result.json'),
            parent_protocol_sha256=sha(PARENT/'protocol.json'),
            diagnostic_engine_sha256=sha(ROOT/'gmmd/experiments/handoff_diagnostic.py'),
            reused_state=str(PARENT/'states/grid1000.npz'),reused_state_sha256=sha(PARENT/'states/grid1000.npz'),
            indices=list(INDICES),maximum_new_teacher_examples=3000,
            adaptation='All400/616/800/1000 failed; keep all guards unchanged and test only1216/1400 using the same four trajectories. This selection is adaptive and not blind validation.')
        path = self.out/'protocol.json'
        if path.exists():
            assert json.loads(path.read_text())==protocol
        else:
            B.atomic_json(path,protocol)
            (self.out/'source.py').write_bytes(Path(__file__).read_bytes())
        self.protocol = protocol

    def prefixes(self):
        import torch
        from gmmd.experiments.multistep_gmm_warmstart import rng_seed
        old = read_npz(PARENT/'states/grid1000.npz')
        assert str(old['protocol_sha256'])==sha(PARENT/'protocol.json')
        np.testing.assert_array_equal(old['seeds'],SEEDS)
        path = self.out/'states/grid1000.npz'
        if not path.exists():
            self.save(path,state=old['state'],seeds=SEEDS,index=1000,new_teacher_examples=0,
                      parent_sha256=sha(PARENT/'states/grid1000.npz'))
        for start,end in ((1000,1216),(1216,1400)):
            path = self.out/f'states/grid{end:04d}.npz'
            if path.exists():
                self.cached(path)
                continue
            a = self.cached(self.out/f'states/grid{start:04d}.npz')
            x = torch.as_tensor(a['state'],device=self.args.device)
            gens = P.Generators([rng_seed(s,100,50) for s in SEEDS],'coarse',self.args.device)
            for _ in range(start):
                gens.randn(self.teacher.image_shape)
            before = self.teacher_examples
            x,_,nfe = P.fine_steps(self.teacher,x,start,end,gens,self.args.batch)
            assert self.teacher_examples-before==nfe==(end-start)*len(SEEDS)
            self.save(path,state=x.cpu().numpy(),seeds=SEEDS,index=end,new_teacher_examples=nfe,
                      parent_sha256=sha(self.out/f'states/grid{start:04d}.npz'))
            print('PREFIX',end,'new_teacher_examples',nfe,flush=True)

    def run(self):
        self.load_gpu();self.prefixes()
        rows = []
        for index in INDICES:
            p = self.probe(index)
            checks = dict(reconstruction=bool(p['reconstruction_psnr'].min()>=GUARDS['min_psnr_db']),
                clipping=bool(p['clipping_fraction'].max()<=GUARDS['max_clip_fraction']),
                forward_distribution=bool(p['forward_distance_ratio'].max()<=GUARDS['max_forward_distance_ratio']),
                accumulation=bool(p['accumulation_max_error'].max()<=GUARDS['max_accumulation_error']))
            row = dict(index=index,sigma=float(p['sigma']),discrete_sigma=float(p['discrete_sigma']),
                state_std=p['state_std'].tolist(),reconstruction_psnr=p['reconstruction_psnr'].tolist(),
                clipping_fraction=p['clipping_fraction'].tolist(),forward_distance_ratio=p['forward_distance_ratio'].tolist(),
                accumulation_max_error=p['accumulation_max_error'].tolist(),checks=checks)
            if all(checks.values()):
                c = self.continuation(index,p)
                row.update(continuation_cosine=c['continuation_cosine'].tolist(),continuation_psnr=c['continuation_psnr'].tolist())
                checks['continuation_cosine'] = bool(c['continuation_cosine'].min()>=GUARDS['min_continuation_cosine'])
                checks['continuation_psnr'] = bool(c['continuation_psnr'].min()>=GUARDS['min_continuation_psnr_db'])
            else:
                checks['continuation_cosine'] = checks['continuation_psnr'] = False
            rows.append(row)
            B.atomic_json(self.out/'progress.json',dict(rows=rows,current_teacher_examples=self.teacher_examples))
            print('PROBE',json.dumps(row),flush=True)
        decision = decide(rows)
        new_examples = sum(int(self.cached(p)['new_teacher_examples']) for p in (self.out/'states').glob('*.npz'))
        new_examples += len(INDICES)*(len(SEEDS)+48)
        new_examples += sum(int(self.cached(p)['new_teacher_examples']) for p in (self.out/'continuations').glob('*.npz'))
        assert new_examples<=self.protocol['maximum_new_teacher_examples']
        result = dict(**decision,rows=rows,guards=GUARDS,new_teacher_examples=new_examples,
                      protocol_sha256=sha(self.out/'protocol.json'),
                      limitation='Adaptive lower-noise follow-up, same four paths and unchanged engineering guards; not a new blind evaluation.')
        B.atomic_json(self.out/'result.json',result)
        lines = ['# Lower-noise handoff follow-up','',
                 f'Passed: {decision["passed"]}; handoff: {decision.get("handoff_index")}.','',
                 '| Grid | Sigma | Minimum PSNR | Maximum clipping | Continuation minimum PSNR | Pass |',
                 '|---|---:|---:|---:|---:|---|']
        for r in rows:
            lines.append(f'| {r["index"]} | {r["sigma"]:.3f} | {min(r["reconstruction_psnr"]):.2f} | {max(r["clipping_fraction"]):.3f} | {min(r.get("continuation_psnr",[0])):.2f} | {all(r["checks"].values())} |')
        lines += ['',result['limitation'],'',f'New teacher examples: {new_examples}. No GMM fitted in this diagnostic.']
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
        print('DECISION',json.dumps(decision),flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch',type=int,default=4)
    args = parser.parse_args()
    state = dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(args.out/'execution.json',state)
    try:
        result = Study(args).run()
        state.update(status='complete',gate_passed=result['passed'],completed_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        state.update(status='failed',error=repr(error));B.atomic_json(args.out/'execution.json',state);raise
    B.atomic_json(args.out/'execution.json',state)


if __name__=='__main__':
    main()
