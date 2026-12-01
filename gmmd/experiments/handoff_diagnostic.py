"""Bounded on-trajectory VQ handoff audit; never fits a GMM on a failed handoff."""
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
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.multistep_gmm_warmstart import Study as Engine, rng_seed

OUT = ROOT/'outputs/exp6_handoff_audit_2026-11-27'
OLD = ROOT/'outputs/exp6_prefix_accuracy_2paths'
INDICES = (400, 616, 800, 1000)
SEEDS = (850001, 850002, 870003, 870004)
GUARDS = dict(min_psnr_db=20., max_clip_fraction=.10,
              max_forward_distance_ratio=2., min_continuation_cosine=.95,
              min_continuation_psnr_db=20., max_accumulation_error=.001)


def psnr(a, b):
    return -10*np.log10(np.maximum(np.square(a.astype(float)-b).mean((1,2,3)), 1e-15))


def nearest_rms(x, reference):
    # Avoid n*m*d temporaries; normalized native VQ coordinates, no PCA.
    sq = np.square(x).sum(1)[:,None]+np.square(reference).sum(1)[None]-2*x@reference.T
    return np.sqrt(np.maximum(sq.min(1), 0)/x.shape[1])


def decide(rows):
    for row in rows:
        if all(row['checks'].values()):
            return dict(passed=True, handoff_index=row['index'],
                        prefix_steps=row['index'], prefix_kind='native_fine',
                        selection='Earliest prespecified index passing every per-path guard.')
    return dict(passed=False, handoff_index=None,
                reason='No prespecified handoff passed all representation, shift and continuation checks.')


class Study(Engine):
    def __init__(self, args):
        self.args, self.out = args, args.out
        self.images, self.splits = B.bank()
        self.train = B.nested_order(self.splits['train'])
        cache = read_npz(B.OUT/'cache/vq_f4.npz')
        self.codes = cache['latents'].reshape(1024,-1).astype(float)
        self.mean = self.codes[self.train].mean(0)
        self.scale = float(np.sqrt(self.codes[self.train].var(0).mean()))
        self.clean = (self.codes-self.mean)/self.scale
        parent = json.loads((OLD/'protocol.json').read_text())
        protocol = dict(code_sha256=sha(Path(__file__)),
            engine_sha256=sha(ROOT/'gmmd/experiments/multistep_gmm_warmstart.py'),
            pipeline_sha256=sha(ROOT/'gmmd/pipeline.py'),
            bank_sha256=sha(B.BANK), latent_cache_sha256=sha(B.OUT/'cache/vq_f4.npz'),
            checkpoint_sha256=parent['checkpoint_sha256'], teacher_config=parent['teacher_config'],
            reused_state=str(OLD/'fine400_state.npz'), reused_state_sha256=sha(OLD/'fine400_state.npz'),
            reused_protocol_sha256=sha(OLD/'protocol.json'), indices=list(INDICES), seeds=list(SEEDS),
            train_control_ids=self.train[:32].tolist(), val_control_ids=self.splits['val'][:16].tolist(),
            guards=GUARDS, continuation_steps=64,
            continuation_probe='Compare native noisy state with state+(VQ_reconstruction-clipped_clean_estimate), paired identical suffix noise; not a GMM or quality ranking.',
            distribution_probe='Nearest train-control RMS in standardized native codes, relative to held-out forward-control maximum. Small-sample engineering guard, not proof of matched distributions.',
            prefix='Native original reverse-diffusion predictor; same RNG continued from cached400 by advancing400 draws without teacher calls.',
            precision='Model fp32, TF32 disabled; compare fp32/fp64 Tweedie accumulation at identical fp32 score.',
            limits='Four paths,32 train/16 validation forward controls; existing validation inspected previously; no bank expansion, student, speed claim or GMM fit.',
            maximum_new_teacher_examples=6000)
        path = self.out/'protocol.json'
        if path.exists():
            assert json.loads(path.read_text()) == protocol, 'Diagnostic source or inputs changed'
        else:
            B.atomic_json(path, protocol)
        self.protocol = protocol

    def cached(self, path):
        a = read_npz(path)
        assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
        return a

    def save(self, path, **values):
        B.atomic_npz(path, protocol_sha256=sha(self.out/'protocol.json'), **values)

    def prefixes(self):
        import torch
        old = read_npz(OLD/'fine400_state.npz')
        assert str(old['protocol_sha256']) == sha(OLD/'protocol.json')
        np.testing.assert_array_equal(old['seeds'], SEEDS[:2])
        path = self.out/'states/grid0400.npz'
        if not path.exists():
            fresh = list(SEEDS[2:])
            x = P.prior_sample(self.teacher, fresh)
            gens = P.Generators([rng_seed(s,100,50) for s in fresh], 'coarse', self.args.device)
            before = self.teacher_examples
            x, _, nfe = P.fine_steps(self.teacher,x,0,400,gens,self.args.batch)
            assert self.teacher_examples-before == nfe == 800
            self.save(path, state=np.concatenate([old['state'],x.cpu().numpy()]), seeds=SEEDS,
                      index=400, new_teacher_examples=nfe, reused_teacher_examples=800,
                      parent_sha256=sha(OLD/'fine400_state.npz'))
        for start, end in zip(INDICES[:-1], INDICES[1:]):
            path = self.out/f'states/grid{end:04d}.npz'
            if path.exists():
                self.cached(path)
                continue
            a = self.cached(self.out/f'states/grid{start:04d}.npz')
            x = torch.as_tensor(a['state'],device=self.args.device)
            gens = P.Generators([rng_seed(s,100,50) for s in SEEDS],'coarse',self.args.device)
            # Restore the exact stochastic stream used by the saved prefix.
            for _ in range(start):
                gens.randn(self.teacher.image_shape)
            before = self.teacher_examples
            x, _, nfe = P.fine_steps(self.teacher,x,start,end,gens,self.args.batch)
            assert self.teacher_examples-before == nfe == (end-start)*len(SEEDS)
            self.save(path,state=x.cpu().numpy(),seeds=SEEDS,index=end,new_teacher_examples=nfe,
                      parent_sha256=sha(self.out/f'states/grid{start:04d}.npz'))
            print('PREFIX',end,'new_teacher_examples',nfe,flush=True)

    def probe(self, index):
        import torch
        path = self.out/f'probes/grid{index:04d}.npz'
        if path.exists():
            return self.cached(path)
        a = self.cached(self.out/f'states/grid{index:04d}.npz')
        state = a['state']
        t = float(self.teacher.timesteps[index]); sigma = self.teacher.sigma(t)
        x = torch.as_tensor(state,device=self.args.device)
        score = self.teacher.score(x,t)
        raw32 = x+sigma**2*score
        raw64 = x.double()+sigma**2*score.double()
        error = (raw32.double()-raw64).abs().flatten(1).max(1).values.cpu().numpy()
        raw = raw32.cpu().numpy(); clipped = np.clip(raw,0,1)
        codes = self.encode(clipped); rec = self.decode(codes)
        controls = []
        for split, ids in [('train',self.train[:32]),('val',self.splits['val'][:16])]:
            noise = np.stack([np.random.default_rng(rng_seed(i,index,71)).standard_normal((3,256,256)) for i in ids]).astype(np.float32)
            noisy = self.images[ids].astype(np.float32)/255+sigma*noise
            estimate = self.estimate(noisy,index)
            condition = np.clip(estimate,0,1); z = self.encode(condition)
            controls.append(z)
        val_distance = nearest_rms(controls[1],controls[0])
        actual_distance = nearest_rms(codes,controls[0])
        ratio = actual_distance/max(float(val_distance.max()),1e-12)
        self.save(path, state_std=state.std((1,2,3)),sigma=sigma,
                  discrete_sigma=P.step_sigmas(self.teacher,index)[0],
                  raw_estimate=raw,conditioning=clipped,reconstruction=rec,codes=codes,
                  reconstruction_psnr=psnr(clipped,rec),
                  clipping_fraction=((raw<0)|(raw>1)).mean((1,2,3)),
                  accumulation_max_error=error,train_control_codes=controls[0],val_control_codes=controls[1],
                  actual_nearest_rms=actual_distance,val_nearest_rms=val_distance,forward_distance_ratio=ratio)
        mosaic([clipped,rec],self.out/f'report/grid{index:04d}.png',
               [f'Native teacher estimate at{index}', 'Frozen VQ reconstruction'])
        return self.cached(path)

    def continuation(self, index, probe):
        import torch
        path = self.out/f'continuations/grid{index:04d}.npz'
        if path.exists():
            return self.cached(path)
        state = self.cached(self.out/f'states/grid{index:04d}.npz')['state']
        outputs = []
        before = self.teacher_examples
        for variant in (state,state+probe['reconstruction']-probe['conditioning']):
            gens = P.Generators([rng_seed(s,index,72) for s in SEEDS], 'suffix', self.args.device)
            _, mean, nfe = P.coarse_steps(self.teacher,torch.as_tensor(variant,device=self.args.device),
                                        index,2000,64,gens,self.args.batch)
            assert nfe == 64*len(SEEDS)
            outputs.append(np.clip(mean.cpu().numpy(),0,1))
        assert self.teacher_examples-before == 512
        B.setup_device(self.args.device)
        from gmmd.features import extract
        features = [extract('dinov2_vitb14',y.copy(),device=self.args.device,batch_size=self.args.batch) for y in outputs]
        cosine = (features[0]*features[1]).sum(1)/(np.linalg.norm(features[0],axis=1)*np.linalg.norm(features[1],axis=1))
        self.save(path,reference=outputs[0],roundtrip=outputs[1],
                  dino_reference=features[0],dino_roundtrip=features[1],
                  continuation_cosine=cosine,continuation_psnr=psnr(*outputs),new_teacher_examples=512)
        mosaic(outputs,self.out/f'report/continuation{index:04d}.png',
               ['Teacher continuation: original state','Same noise: VQ perturbation of clean signal'])
        return self.cached(path)

    def run(self):
        self.load_gpu()
        self.prefixes()
        rows = []
        for index in INDICES:
            p = self.probe(index)
            checks = dict(reconstruction=bool(p['reconstruction_psnr'].min() >= GUARDS['min_psnr_db']),
                clipping=bool(p['clipping_fraction'].max() <= GUARDS['max_clip_fraction']),
                forward_distribution=bool(p['forward_distance_ratio'].max() <= GUARDS['max_forward_distance_ratio']),
                accumulation=bool(p['accumulation_max_error'].max() <= GUARDS['max_accumulation_error']))
            row = dict(index=index,sigma=float(p['sigma']),discrete_sigma=float(p['discrete_sigma']),
                state_std=p['state_std'].tolist(),reconstruction_psnr=p['reconstruction_psnr'].tolist(),
                clipping_fraction=p['clipping_fraction'].tolist(),
                forward_distance_ratio=p['forward_distance_ratio'].tolist(),
                accumulation_max_error=p['accumulation_max_error'].tolist(),checks=checks)
            if all(checks.values()):
                c = self.continuation(index,p)
                row.update(continuation_cosine=c['continuation_cosine'].tolist(),
                           continuation_psnr=c['continuation_psnr'].tolist())
                checks['continuation_cosine'] = bool(c['continuation_cosine'].min() >= GUARDS['min_continuation_cosine'])
                checks['continuation_psnr'] = bool(c['continuation_psnr'].min() >= GUARDS['min_continuation_psnr_db'])
            else:
                checks['continuation_cosine'] = False
                checks['continuation_psnr'] = False
            rows.append(row)
            B.atomic_json(self.out/'progress.json',dict(rows=rows,current_teacher_examples=self.teacher_examples))
            print('PROBE',json.dumps(row),flush=True)
        decision = decide(rows)
        new_examples = sum(int(self.cached(p)['new_teacher_examples']) for p in (self.out/'states').glob('*.npz'))
        new_examples += len(INDICES)*(len(SEEDS)+48)
        new_examples += sum(int(self.cached(p)['new_teacher_examples']) for p in (self.out/'continuations').glob('*.npz'))
        assert new_examples <= self.protocol['maximum_new_teacher_examples']
        result = dict(**decision, rows=rows,guards=GUARDS,new_teacher_examples=new_examples,
                      protocol_sha256=sha(self.out/'protocol.json'),
                      limitation='Engineering gate on four trajectories, not a quality claim or a statistical equivalence test.')
        B.atomic_json(self.out/'result.json',result)
        lines = ['# VQ handoff audit','',f'Passed: {decision["passed"]}; selected handoff: {decision.get("handoff_index")}.','',
                 '| Grid | Sigma | Minimum PSNR | Maximum clipping | Maximum shift ratio | Pass |',
                 '|---|---:|---:|---:|---:|---|']
        for r in rows:
            lines.append(f'| {r["index"]} | {r["sigma"]:.3f} | {min(r["reconstruction_psnr"]):.2f} | {max(r["clipping_fraction"]):.3f} | {max(r["forward_distance_ratio"]):.3f} | {all(r["checks"].values())} |')
        lines += ['',result['limitation'],'','Native fine prefixes are for quality validation; their full cost must be charged. No acceleration claim.',
                  '',f'New teacher examples: {new_examples}; reused fine-prefix examples:800.']
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
        print('DECISION',json.dumps(decision),flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch',type=int,default=4)
    args = parser.parse_args()
    state = dict(status='running',job=os.environ.get('SLURM_JOB_ID'),
                 started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(args.out/'execution.json',state)
    try:
        study = Study(args)
        result = study.run()
        state.update(status='complete',gate_passed=result['passed'],
                     completed_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        state.update(status='failed',error=repr(error))
        B.atomic_json(args.out/'execution.json',state)
        raise
    B.atomic_json(args.out/'execution.json',state)


if __name__ == '__main__':
    main()
