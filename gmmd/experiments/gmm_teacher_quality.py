"""Small quality-only fallback: saved GMM proposals plus teacher denoising.

No acceleration, new GMM fitting, teacher-bank expansion or student training.
Six predefined16-image validation-only conditions, including a mean-image control.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha
from gmmd.experiments.latent_gmm_factor import OUT as PREVIOUS, diversity
from gmmd.experiments.latent_joint_mfa import OUT as JOINT
from gmmd.experiments.latent_local_covariance import mosaic

OUT = ROOT/'outputs/exp6_gmm_teacher_quality_pilot'
CHECKPOINT = ROOT/'data/checkpoints/ve/celebahq_256_ncsnpp_continuous/checkpoint_48.pth'
SOURCES = ('local4', 'joint', 'mean')
SIGMAS = (.15, .5)
N = 16
STEPS = 64


def forward_noise(teacher, proposals, index, seeds):
    """Use the continuous teacher marginal exactly; do not clip noisy states."""
    import torch
    from gmmd.pipeline import Generators
    x = torch.as_tensor(proposals, dtype=torch.float32, device=teacher.device)
    t = float(teacher.timesteps[index])
    mean, std = teacher.sde.marginal_prob(x, torch.full((len(x),), t, device=x.device))
    noise = Generators(seeds, 'prefix', teacher.device).randn(teacher.image_shape)
    return mean+std[:,None,None,None]*noise


def refine(teacher, proposals, index, seeds, batch):
    from gmmd.pipeline import Generators, coarse_steps
    noisy = forward_noise(teacher, proposals, index, seeds)
    _, mean, nfe = coarse_steps(teacher, noisy, index, teacher.sde.N, STEPS,
        Generators(seeds, 'suffix', teacher.device), batch_size=batch)
    assert nfe == len(proposals)*STEPS
    raw = mean.detach().cpu().numpy()
    assert np.isfinite(raw).all()
    return np.clip(raw,0,1), dict(nfe_per_image=STEPS, nfe_total=nfe,
        raw_min=float(raw.min()), raw_max=float(raw.max()),
        clipping_fraction=float(((raw<0)|(raw>1)).mean()))


class Pilot:
    def __init__(self, out, device, batch):
        self.out, self.device, self.batch = out, device, batch
        self.images, self.splits = B.bank()
        self.source_paths = dict(local4=PREVIOUS/'models/local4_t050/val_seed710001.npz',
            joint=JOINT/'models/joint_k8/val_seed710001.npz')
        self.proposals = {key:read_npz(path)['images'][:N].astype(np.float32)/255 for key,path in self.source_paths.items()}
        mean = self.images[self.splits['train']].astype(np.float64).mean(0).astype(np.float32)/255
        self.proposals['mean'] = np.repeat(mean[None],N,axis=0)
        self.seeds = np.arange(840001,840001+N).tolist()
        teacher_proto = json.loads((B.BANK.parent/'protocol.json').read_text())
        protocol = dict(n=N, sources=list(SOURCES), requested_sigmas=list(SIGMAS), reverse_steps=STEPS,
            evaluation='Validation-only pilot:16 generated images against existing128 teacher validation features; no test or significance claim',
            proposal_files={key:dict(path=str(path),sha256=sha(path)) for key,path in self.source_paths.items()},
            proposal_selection='Local4/0.5 was previously selected; joint_k8 selected by completed joint-study validation. Not selected anew here.',
            mean_control='Pixelwise training768 mean, repeated16 times; tests whether GMM proposals add useful structure',
            checkpoint_sha256=teacher_proto['checkpoint_sha256'], config=teacher_proto['config'],
            bank_sha256=teacher_proto.get('bank_sha256',sha(B.BANK)),
            joint_audit_sha256=sha(JOINT/'audit.json'), code_sha256=sha(Path(__file__)),
            teacher_seeds=self.seeds, coupling='Same per-image prefix/suffix streams across sources/sigmas; independent from GMM draws',
            input='RGB[0,1], config centered=False. Add continuous VE marginal noise at snapped grid time, no intermediate clipping.',
            sampler='Existing pipeline.coarse_steps:64 reverse-diffusion SMLD blocks from selected teacher index to2000; last predictor mean',
            precision='FP32, TF32 disabled; EMA checkpoint; no Langevin corrector',
            smoke='First2 local4/sigma0.15 images reused in full16-image batch',
            no_acceleration=True, no_student_training=True, no_bank_expansion=True,
            interpretation='Final output is GMM-proposal plus teacher, not itself a pure GMM draw or a learned conditional GMM transition')
        path = out/'protocol.json'
        if path.exists():
            assert json.loads(path.read_text()) == protocol, 'Changed protocol/source'
        else:
            B.atomic_json(path,protocol)
        self.protocol = protocol

    def load_teacher(self):
        from gmmd.teachers.score_sde.teacher import ScoreSDETeacher
        assert sha(CHECKPOINT) == self.protocol['checkpoint_sha256']
        self.teacher = ScoreSDETeacher.from_config(self.protocol['config'],CHECKPOINT,
            device=self.device,allow_tf32=False)
        assert not self.teacher.config.data.centered
        self.schedule = {}
        for sigma in SIGMAS:
            sde = self.teacher.sde
            target_t = np.log(sigma/sde.sigma_min)/np.log(sde.sigma_max/sde.sigma_min)
            index, t = self.teacher.grid_index(target_t)
            self.schedule[str(sigma)] = dict(index=index,t=t,forward_sigma=self.teacher.sigma(t))
        import torch
        B.atomic_json(self.out/'teacher_runtime.json',dict(teacher=self.teacher.describe(),schedule=self.schedule,
            gpu=torch.cuda.get_device_name() if self.device.startswith('cuda') else 'CPU',
            job=os.environ.get('SLURM_JOB_ID'),batch=self.batch))

    @staticmethod
    def tag(source, sigma):
        return f'{source}_s{int(sigma*100):03d}'

    def generate(self, source, sigma, smoke=False):
        tag = self.tag(source,sigma)
        folder = self.out/'conditions'/tag
        pieces = []
        for lo,hi in [(0,2),(2,N)]:
            if smoke and lo == 2:
                break
            path = folder/f'part{lo:02d}_{hi:02d}.npz'
            if path.exists():
                a = read_npz(path)
                assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
            else:
                y,row = refine(self.teacher,self.proposals[source][lo:hi],self.schedule[str(sigma)]['index'],
                    self.seeds[lo:hi],self.batch)
                B.atomic_npz(path,images=np.clip(y*255,0,255).astype(np.uint8),
                    teacher_seeds=np.asarray(self.seeds[lo:hi]),metadata_json=json.dumps(row),
                    protocol_sha256=sha(self.out/'protocol.json'))
                a = read_npz(path)
                print('REFINED',tag,lo,hi,row,flush=True)
            pieces.append(a)
        if smoke:
            B.atomic_json(self.out/'smoke_complete.json',dict(passed=True,n=2,tag=tag,reused_in_full=True))
            return
        path = folder/'samples.npz'
        if not path.exists():
            B.atomic_npz(path,images=np.concatenate([p['images'] for p in pieces]),
                teacher_seeds=np.asarray(self.seeds),protocol_sha256=sha(self.out/'protocol.json'))

    def evaluate(self):
        import torch
        del self.teacher
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()
        B.setup_device(self.device)
        from gmmd.features import extract
        original = read_npz(B.OUT/'cache/original_features.npz')['dino']
        from gmmd.features import extract as pixel_extract
        pixel = pixel_extract('pixel',self.images[self.splits['val']].astype(np.float32)/255,downsample=8)
        band = json.loads((B.OUT/'validation_complete.json').read_text())['bandwidth']
        rows = {}
        for source in SOURCES:
            for sigma in [None,*SIGMAS]:
                tag = source+'_uncorrected' if sigma is None else self.tag(source,sigma)
                path = self.out/'features'/f'{tag}.npz'
                if path.exists():
                    a = read_npz(path)
                else:
                    if sigma is None:
                        y = self.proposals[source]
                    else:
                        y = read_npz(self.out/'conditions'/tag/'samples.npz')['images'].astype(np.float32)/255
                    # Reuse cached uncorrected GMM features instead of recomputing them.
                    if sigma is None and source in self.source_paths:
                        saved = read_npz(self.source_paths[source])
                        features = {key:saved[key][:N] for key in ['dino','pixel']}
                    else:
                        features = dict(dino=extract('dinov2_vitb14',y.copy(),device=self.device,batch_size=self.batch),
                                        pixel=extract('pixel',y,downsample=8))
                    B.atomic_npz(path,**features,protocol_sha256=sha(self.out/'protocol.json'))
                    a = read_npz(path)
                row = {key:dict(mmd2=D.mmd2_unbiased(a[key],ref,band[key]),
                    swd=D.sliced_wasserstein(a[key],ref,128,seed=725)['mean'],
                    diversity_ratio=diversity(a[key])/diversity(ref))
                    for key,ref in [('dino',original[self.splits['val']]),('pixel',pixel)]}
                rows[tag] = row
                print('QUALITY',tag,row['dino'],flush=True)
        B.atomic_json(self.out/'quality.json',dict(models=rows,n_generated=N,n_reference=128,
            validation_only=True,preliminary=True,protocol_sha256=sha(self.out/'protocol.json')))

    def report(self):
        result = json.loads((self.out/'quality.json').read_text())
        folder = self.out/'report'
        for source in SOURCES:
            rows = [self.proposals[source][:8]]
            rows += [read_npz(self.out/'conditions'/self.tag(source,sigma)/'samples.npz')['images'][:8]/255 for sigma in SIGMAS]
            mosaic(rows,folder/f'{source}_comparison.png',
                [source+': uncorrected proposal']+[f'{source} + teacher: sigma={sigma},64 steps' for sigma in SIGMAS])
        lines = ['# GMM + teacher: small quality-only fallback','',
            'Joint GMM fitting did not resolve damaged generated images. This pilot checks whether teacher denoising '
            'can repair saved GMM proposals, and whether they help relative to the mean-image control. '
            'It does not measure acceleration or train a student.','',
            'Each condition uses16 proposals and the same64 teacher steps. Two predefined noise levels0.15/0.5 are snapped '
            'to the original teacher grid; exact continuous VE forward noise is added without clipping. '
            'The existing coarse reverse-diffusion sampler then returns its last predictor mean. '
            'All conditions share matched per-image noise streams. The mean control uses only training images.','',
            'This follows the add-noise/denoise idea in [SDEdit](https://sde-image-editing.github.io/). '
            'The final hybrid distribution is not a pure GMM or a conditional GMM transition.','',
            '| Condition | Validation DINO MMD² ↓ | SWD ↓ | Diversity / teacher |','|---|---:|---:|---:|']
        for tag,row in result['models'].items():
            d = row['dino']
            lines.append(f"| {tag} | {d['mmd2']:.5f} | {d['swd']:.4f} | {d['diversity_ratio']:.3f} |")
        for source in SOURCES:
            lines += ['',f'![First8 images per condition: {source}](report/{source}_comparison.png)']
        lines += ['','## Limits','',
            'Only16 images per condition against128 existing validation references: the estimates are noisy and exploratory. '
            'No formal test set, repeated generation batches, parameter selection, quality-matched speed comparison or acceleration claim. '
            'Uncorrected GMM features are reused from existing full128-image evaluations, taking the same first16 proposals. '
            'Corrected features use saved uint8 images. More realistic images alone do not establish distribution matching or '
            'a useful contribution from GMM: compare against the matched mean control and inspect diversity.']
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['smoke','all'])
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch',type=int,default=4)
    args = parser.parse_args()
    path = args.out/'execution.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    state['status'] = args.stage+'_running'
    state.setdefault('stages',{})[args.stage] = dict(job=os.environ.get('SLURM_JOB_ID','interactive'),
        started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path,state)
    try:
        pilot = Pilot(args.out,args.device,args.batch)
        pilot.load_teacher()
        pilot.generate('local4',.15,smoke=True)
        if args.stage == 'all':
            for source in SOURCES:
                for sigma in SIGMAS:
                    pilot.generate(source,sigma)
            pilot.evaluate(); pilot.report()
    except Exception as error:
        state.update(status=args.stage+'_failed',error=repr(error))
        B.atomic_json(path,state)
        raise
    state['status'] = args.stage+'_complete'
    state['stages'][args.stage]['completed_utc'] = datetime.now(timezone.utc).isoformat()
    B.atomic_json(path,state)


if __name__ == '__main__':
    main()
