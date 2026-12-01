"""No-PCA VQ pilot: add shared spatial correlations to a saved diagonal GMM.

This is a covariance-only extension, not a new joint EM fit. Every coordinate,
component mean, weight and marginal variance is retained from the baseline.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import Engine, read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha, stats

OUT = ROOT / 'outputs/exp6_vq_local_covariance_n1024'
BASE = 'vq_f4_n768_r0_diag_k16'


def mosaic(rows, path, labels):
    """Put short row descriptions above images rather than overlapping y labels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n=len(rows[0])
    fig,axes=plt.subplots(len(rows),n,figsize=(2*n,2.35*len(rows)),squeeze=False)
    for r,(images,label) in enumerate(zip(rows,labels)):
        for c,im in enumerate(images):
            axes[r,c].imshow(np.clip(im.transpose(1,2,0),0,1))
            axes[r,c].set_axis_off()
        axes[r,0].set_title(label,loc='left',fontsize=11,pad=8)
    fig.subplots_adjust(left=.01,right=.995,bottom=.01,top=.94,wspace=.025,hspace=.25)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def spatial_blocks(shape, side):
    c, h, w = shape
    if h % side or w % side:
        raise ValueError('Block side must divide both spatial dimensions')
    grid = np.arange(c*h*w).reshape(c, h, w)
    return np.stack([grid[:, y:y+side, x:x+side].reshape(-1)
                     for y in range(0, h, side) for x in range(0, w, side)])


def assignments(x, fit):
    logp = np.stack([np.log(w) - .5*(np.log(v).sum()+((x-m)**2/v).sum(1))
                     for w, m, v in zip(fit['weights'], fit['means'], fit['covariances'])], axis=1)
    return logp.argmax(1)


def fit_correlations(x, fit, blocks):
    from sklearn.covariance import LedoitWolf
    labels = assignments(x, fit)
    residual = (x-fit['means'][labels])/np.sqrt(fit['covariances'][labels])
    factors, shrinkages = [], []
    for ids in blocks:
        estimator = LedoitWolf(assume_centered=True, store_precision=False).fit(residual[:, ids])
        cov = estimator.covariance_
        scale = np.sqrt(np.diag(cov))
        correlation = cov/scale[:, None]/scale[None, :]
        np.testing.assert_allclose(np.diag(correlation), 1., atol=1e-12)
        factors.append(np.linalg.cholesky(correlation))
        shrinkages.append(estimator.shrinkage_)
    return np.asarray(factors), np.asarray(shrinkages), labels


def draw(fit, blocks, factors, n, seed):
    rng = np.random.default_rng(seed)
    component = rng.choice(len(fit['weights']), n, p=fit['weights'])
    noise = rng.standard_normal((n, fit['means'].shape[1]))
    for ids, factor in zip(blocks, factors):
        noise[:, ids] = noise[:, ids] @ factor.T
    return fit['means'][component]+noise*np.sqrt(fit['covariances'][component]), component


class Pilot:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.base_folder = args.source/'models'/BASE
        self.fit = read_npz(self.base_folder/'gmm.npz')
        protocol = dict(source=str(args.source), source_protocol_sha256=sha(args.source/'protocol.json'),
            base_model=BASE, base_model_sha256=sha(self.base_folder/'gmm.npz'),
            latent_cache_sha256=sha(args.source/'cache/vq_f4.npz'),
            representation='frozen VQ f4 continuous prequant codes; quantize on decode',
            dimension=12288, pca=False, n_train=768, n_val=128, n_test=128,
            block_sides=[4, 8], covariance='Location-specific block correlations shared across components; component-specific diagonal scales',
            estimator='LedoitWolf shrinkage on pooled hard-assigned standardized training residuals; normalize diagonal to one',
            fixed='All 16 component means, weights and marginal variances reused without EM refit',
            selection='Minimum validation DINO MMD2 among block4/block8; compare selected model with saved diagonal baseline',
            validation_seed=710001, test_seeds=[720001,720002,720003], n_generated=128,
            smoke='First 8 block4 validation draws, cached and reused in the 128-draw validation batch',
            heldout_caveat='Existing validation/test splits reused; test was inspected in prior studies, not a new blind test',
            no_teacher_generation=True, no_encoding=True, no_student_training=True)
        p=self.out/'protocol.json'
        if p.exists():
            recorded=json.loads(p.read_text())
            assert {k:v for k,v in recorded.items() if k!='source'}=={k:v for k,v in protocol.items() if k!='source'}, 'Refusing changed protocol'
            protocol=recorded
        else:
            B.atomic_json(p, protocol)
        self.protocol = protocol
        # Fit the small correlation blocks on CPU even when GPU decoding is queued.
        cache=read_npz(args.source/'cache/vq_f4.npz')
        self.shape=cache['latents'].shape[1:]
        codes=cache['latents'].reshape(1024,-1).astype(np.float64)
        self.train=self.fit['train_ids']
        manifest=json.loads((args.source/'protocol.json').read_text())
        np.testing.assert_array_equal(self.train,B.nested_order(np.asarray(manifest['splits']['train'])))
        mean=codes[self.train].mean(0)
        scale=float(np.sqrt(codes[self.train].var(0).mean()))
        self.transform=dict(mean=mean,scale=scale)
        self.data=(codes-mean)/scale
        self.engine=None
        assert tuple(self.shape)==(3,64,64)

    def ensure_engine(self):
        if self.engine is not None:
            return
        args=self.args
        self.engine = Engine(SimpleNamespace(out=args.source, device=args.device, batch=args.batch))
        self.engine.load('vq_f4')
        import torch
        runtime=dict(job_id=os.environ.get('SLURM_JOB_ID','interactive'),
                     node=os.environ.get('SLURMD_NODENAME','unknown'),
                     gpu=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu',
                     torch_version=torch.__version__,device=args.device,batch=args.batch,
                     code_sha256=sha(Path(__file__)),precision='fp32; TF32 disabled')
        B.atomic_json(self.out/f'runtime_{runtime["job_id"]}.json',runtime)
        print('RUNTIME',runtime,flush=True)
        np.testing.assert_array_equal(self.train,self.engine.order[:768])
        np.testing.assert_array_equal(self.engine.shape,self.shape)

    def model(self, side):
        folder = self.out/'models'/f'block{side}'
        p = folder/'correlations.npz'
        if p.exists():
            result = read_npz(p)
            assert str(result['protocol_sha256']) == sha(self.out/'protocol.json')
            return result
        blocks = spatial_blocks(self.shape, side)
        start = time.perf_counter()
        factors, shrinkages, labels = fit_correlations(self.data[self.train], self.fit, blocks)
        elapsed = time.perf_counter()-start
        counts = np.bincount(labels, minlength=16)
        np.testing.assert_array_equal(counts, json.loads((self.base_folder/'results.json').read_text())['training_assignments'])
        row = dict(side=side, dim=12288, block_dimension=blocks.shape[1], blocks=len(blocks),
                   fit_cpu_s=elapsed, shrinkage=stats(shrinkages),
                   training_assignments=counts.tolist(),
                   covariance_storage_bytes=int(factors.nbytes),
                   correlation_offdiagonal_rms=float(np.sqrt(np.mean([
                       np.mean((f@f.T-np.eye(len(f)))**2) for f in factors]))))
        B.atomic_npz(p, blocks=blocks, factors=factors, shrinkages=shrinkages,
                     train_ids=self.train, metadata_json=json.dumps(row),
                     protocol_sha256=sha(self.out/'protocol.json'))
        B.atomic_json(folder/'fit.json', row)
        print('FIT', side, row, flush=True)
        return read_npz(p)

    def batch(self, side, split, seed, stop=128):
        model = self.model(side)
        folder = self.out/'models'/f'block{side}'
        path = folder/f'{split}_seed{seed}.npz'
        if stop == 128 and path.exists():
            return json.loads(str(read_npz(path)['evaluation_json']))
        self.ensure_engine()
        start = time.perf_counter()
        z, component = draw(self.fit, model['blocks'], model['factors'], 128, seed)
        draw_ms = 1000*(time.perf_counter()-start)/128
        z = z*self.transform['scale']+self.transform['mean']
        pieces=[]
        for lo, hi in [(0,8), (8,128)]:
            if lo >= stop:
                break
            part_path = folder/f'{split}_seed{seed}_part{lo:03d}_{hi:03d}.npz'
            if part_path.exists():
                part = read_npz(part_path)
                assert str(part['protocol_sha256']) == sha(self.out/'protocol.json')
            else:
                y, decode_ms = B.decode(self.engine.model, z[lo:hi], self.engine.shape, self.args.device, self.args.batch)
                features = self.engine.features(y)
                B.atomic_npz(part_path, images=np.clip(y*255,0,255).astype(np.uint8),
                             dino=features['dino'], pixel=features['pixel'], components=component[lo:hi],
                             decode_ms=decode_ms, draw_ms=draw_ms,
                             protocol_sha256=sha(self.out/'protocol.json'))
                part = read_npz(part_path)
                print('DECODED', side, split, seed, lo, hi, flush=True)
            np.testing.assert_array_equal(part['components'], component[lo:hi])
            pieces.append(part)
        if stop == 8:
            smoke = dict(passed=True, side=side, n=8, reused_in_validation=True,
                         finite_features=bool(np.isfinite(pieces[0]['dino']).all()))
            assert smoke['finite_features']
            B.atomic_json(self.out/'smoke_complete.json',smoke)
            return smoke
        combined = {key:np.concatenate([part[key] for part in pieces])
                    for key in ['images','dino','pixel','components']}
        ids = self.engine.splits[split]
        result = {key:dict(mmd2=D.mmd2_unbiased(combined[key], ref[ids], self.engine.bandwidth[key]),
                          swd=D.sliced_wasserstein(combined[key],ref[ids],128,seed=725)['mean'])
                  for key,ref in [('dino',self.engine.original),('pixel',self.engine.pixel)]}
        unit=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
        f=unit(combined['dino']); similarity=f@unit(self.engine.original[self.train]).T
        nearest=self.train[similarity.argmax(1)]
        matched=(f@unit(self.engine.original[self.train[:128]]).T).max(1)
        heldout=(f@unit(self.engine.original[ids]).T).max(1)
        result.update(seed=seed,n_generated=128,n_reference=128,
                      nearest_train_cosine=stats(similarity.max(1)),matched_nn_gap=stats(matched-heldout),
                      unique_nearest_training_images=len(set(nearest.tolist())),
                      fraction_train_cosine_above_099=float((similarity.max(1)>.99).mean()),
                      costs_ms=dict(draw_cpu=draw_ms,
                                    decode_gpu=sum(float(p['decode_ms'])*len(p['images']) for p in pieces)/128))
        B.atomic_npz(path,**combined,nearest_training_ids=nearest,evaluation_json=json.dumps(result),
                     protocol_sha256=sha(self.out/'protocol.json'))
        mosaic([combined['images'][:8].astype(np.float32)/255,
                self.engine.images[nearest[:8]].astype(np.float32)/255],path.with_suffix('.png'),
               [f'VQ no PCA block{side} {split}: generated','Nearest training images (not generated)'])
        print('EVALUATED',side,split,seed,result['dino'],flush=True)
        return result

    def validate(self):
        path=self.out/'validation_complete.json'
        if path.exists():
            return json.loads(path.read_text())
        rows={str(side):self.batch(side,'val',710001) for side in [4,8]}
        chosen=min(rows,key=lambda s:rows[s]['dino']['mmd2'])
        result=dict(models=rows,selected_side=int(chosen),protocol_sha256=sha(self.out/'protocol.json'),
                    baseline=json.loads((self.base_folder/'results.json').read_text())['validation'])
        B.atomic_json(path,result)
        print('VALIDATION COMPLETE',chosen,flush=True)
        return result

    def mean_control(self):
        """Visual diagnosis only: decode component centres without random noise."""
        path=self.out/'component_means.npz'
        if path.exists():
            return
        self.ensure_engine()
        z=self.fit['means']*self.transform['scale']+self.transform['mean']
        y,ms=B.decode(self.engine.model,z,self.shape,self.args.device,self.args.batch)
        B.atomic_npz(path,images=np.clip(y*255,0,255).astype(np.uint8),
                     weights=self.fit['weights'],decode_ms=ms,
                     protocol_sha256=sha(self.out/'protocol.json'))
        mosaic([y[:8],y[8:]],path.with_suffix('.png'),
               ['Component means 0-7 (no random noise)','Component means 8-15 (no random noise)'])

    def test(self):
        path=self.out/'test_complete.json'
        if path.exists():
            return
        selected=json.loads((self.out/'validation_complete.json').read_text())
        selection_sha=sha(self.out/'validation_complete.json')
        side=selected['selected_side']
        runs=[self.batch(side,'test',seed) for seed in self.protocol['test_seeds']]
        assert selection_sha==sha(self.out/'validation_complete.json')
        summary={key:{metric:stats([r[key][metric] for r in runs]) for metric in ['mmd2','swd']}
                 for key in ['dino','pixel']}
        B.atomic_json(path,dict(selected_side=side,runs=runs,summary=summary,
                              selection_sha256=selection_sha,protocol_sha256=sha(self.out/'protocol.json')))
        print('TEST COMPLETE',summary,flush=True)


def report(out, source):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    val=json.loads((out/'validation_complete.json').read_text())
    test=json.loads((out/'test_complete.json').read_text())
    assert test['selection_sha256']==sha(out/'validation_complete.json')
    baseline=json.loads((source/'models'/BASE/'test_summary.json').read_text())
    controls=json.loads((source/'test_complete.json').read_text())['controls']
    side=test['selected_side']
    directory=out/'report';directory.mkdir(exist_ok=True)
    rows=[('Diagonal (reused)',baseline['summary']), (f'Local block{side}',test['summary'])]
    fig,axes=plt.subplots(1,2,figsize=(8,3.5))
    for ax,metric in zip(axes,['mmd2','swd']):
        ax.bar([r[0] for r in rows],[r[1]['dino'][metric]['mean'] for r in rows],
               yerr=[r[1]['dino'][metric]['sd'] for r in rows],color=['#777777','#327c9b'],capsize=4)
        ax.axhline(np.mean([c['dino'][metric] for c in controls]),ls=':',color='#555555',label='Teacher comparison')
        ax.set_ylabel(f'Test DINO {metric} (lower is better)');ax.legend(fontsize=8)
    fig.suptitle('VQ f4, no PCA, K=16, train768; bars = generation MC SD')
    fig.tight_layout();fig.savefig(directory/'metrics.png',dpi=180);plt.close(fig)
    a=read_npz(source/'models'/BASE/'test_seed720001.npz')
    b=read_npz(out/'models'/f'block{side}'/'test_seed720001.npz')
    images,_=B.bank()
    mosaic([a['images'][:8]/255,b['images'][:8]/255,images[b['nearest_training_ids'][:8]]/255],
           directory/'test_comparison.png',
           ['Diagonal GMM: generated',f'Local block{side}: generated','Nearest training images for local model (not generated)'])
    v0=read_npz(source/'models'/BASE/'val_seed710001.npz')
    v4=read_npz(out/'models/block4/val_seed710001.npz')
    v8=read_npz(out/'models/block8/val_seed710001.npz')
    mosaic([v0['images'][:8]/255,v4['images'][:8]/255,v8['images'][:8]/255],directory/'validation_comparison.png',
           ['Diagonal: generated validation','Local block4: generated validation','Local block8: generated validation'])
    lines=['# No-PCA VQ local covariance pilot','',
        'VQ f4 remains frozen. All 12,288 coordinates are retained. No PCA, teacher generation, encoding or student training was performed.','',
        '## Purpose and new concept','',
        'A diagonal Gaussian samples each latent coordinate independently after choosing a component. '
        'This pilot allows nearby latent positions and their three channels to vary together. '
        'The 4x4 and 8x8 blocks correspond to 48 and 192 coordinates. Blocks are nonoverlapping; '
        'cross-block residual correlations remain zero. Each mixture component still has its own global mean and coordinate variances.','',
        'To avoid estimating a covariance from tiny components, correlation matrices are pooled across '
        'all 768 training residuals, separately at each spatial block, and shared across the 16 components. '
        'Ledoit-Wolf shrinkage pulls unstable estimates toward a diagonal matrix. Each block is normalized '
        'to correlation form so baseline coordinate variances remain unchanged. This is a covariance-only '
        'extension of the saved diagonal GMM, not a joint EM refit.','',
        '[Estimator documentation](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html)','',
        '## Validation (128 generated / 128 reference)','',
        '| Model | DINO MMD² | DINO SWD | New covariance fit CPU s |',
        '|---|---:|---:|---:|',
        f"| Diagonal (reused) | {val['baseline']['dino']['mmd2']:.5f} | {val['baseline']['dino']['swd']:.4f} | 0 (reused) |"]
    for s,result in val['models'].items():
        fit=json.loads((out/'models'/f'block{s}'/'fit.json').read_text())
        lines.append(f"| Local block{s} | {result['dino']['mmd2']:.5f} | {result['dino']['swd']:.4f} | {fit['fit_cpu_s']:.3f} |")
    lines.extend(['','![First eight validation draws, no cherry picking](report/validation_comparison.png)','',
                  f'Block{side} was selected by validation DINO MMD² before this pilot’s test generation.','',
                  '## Visual diagnostic: component means','',
                  'These 16 images decode the saved component centres with no random perturbation. '
                  'They are a visual diagnostic, not random draws or a generation-quality metric. '
                  'Compare their structure with the random samples to distinguish a weak centre from damaged perturbations.','',
                  '![All component means, no random noise](component_means.png)','',
                  '## Test: same existing 128 references, three independent 128-draw seeds','',
                  '| Model | DINO MMD² mean ± MC SD | DINO SWD mean ± MC SD |',
                  '|---|---:|---:|'])
    for name,result in rows:
        m=result['dino']['mmd2'];w=result['dino']['swd']
        lines.append(f"| {name} | {m['mean']:.5f} ± {m['sd']:.5f} | {w['mean']:.4f} ± {w['sd']:.4f} |")
    lines.extend(['','## Costs','',
                  '| Model | CPU draw ms/image | GPU decode ms/image |',
                  '|---|---:|---:|'])
    for name,runs in [('Diagonal (reused)',baseline['runs']), (f'Local block{side}',test['runs'])]:
        lines.append(f"| {name} | {np.mean([r['costs_ms']['draw_cpu'] for r in runs]):.3f} | "
                     f"{np.mean([r['costs_ms']['decode_gpu'] for r in runs]):.3f} |")
    lines.append('\nThe saved diagonal baseline ran on L40S; this pilot’s GPU is recorded in runtime JSON. '
                 'These are observed timings rather than a repeated speed benchmark. Timings exclude feature extraction and I/O.')
    lines.extend(['','![Metrics](report/metrics.png)','', '![First eight test draws](report/test_comparison.png)','',
        '## Limits','',
        'The original 768/128/128 split is reused. Test references were inspected in earlier experiments; '
        'this is not a fresh blind holdout. MC SD measures generation randomness, not dataset uncertainty. '
        'DINO metrics alone do not establish good image quality. The same component IDs and base Gaussian '
        'noise seeds are used for covariance comparisons; old diagonal outputs are reused unchanged. '
        'The method has local correlation and no residual correlation across block boundaries. '
        'All numerical values and outputs are saved; interpret the displayed samples before claiming success.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    centres=read_npz(out/'component_means.npz')
    mosaic([centres['images'][:8]/255,centres['images'][8:]/255],out/'component_means.png',
           ['Component centres 0-7: no random noise','Component centres 8-15: no random noise'])
    B.atomic_json(out/'completed.json',dict(completed=True,selected_side=side,
                  protocol_sha256=sha(out/'protocol.json'),test_sha256=sha(out/'test_complete.json')))
    print('REPORT COMPLETE',out,flush=True)


def execute(args):
    if args.stage=='report':
        report(args.out,args.source);return
    pilot=Pilot(args)
    if args.stage=='fit':
        for side in [4,8]:
            pilot.model(side)
        return
    if args.stage in ['smoke','all']:
        pilot.batch(4,'val',710001,stop=8)
    if args.stage in ['validate','all']:
        pilot.validate()
        pilot.mean_control()
    if args.stage in ['test','all']:
        pilot.test()
    if args.stage=='all':
        report(args.out,args.source)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','smoke','validate','test','all','report'])
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--source',type=Path,default=B.OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=4)
    args=p.parse_args()
    path=args.out/'execution.json'

    def status(state,error=None):
        saved=json.loads(path.read_text()) if path.exists() else {}
        saved.setdefault('stages',{})[args.stage]=dict(state=state,
            utc=datetime.now(timezone.utc).isoformat(),job=os.environ.get('SLURM_JOB_ID','interactive'))
        if error:
            saved['stages'][args.stage]['error']=error
        saved['status']=f'{args.stage}_{state}'
        if args.stage=='all' and state=='complete':
            saved['status']='gpu_evaluation_complete_audit_pending'
        if args.stage=='report' and state=='complete' and (args.out/'audit.json').exists():
            saved['status']='complete'
        B.atomic_json(path,saved)

    status('running')
    try:
        execute(args)
    except Exception as error:
        status('failed',repr(error))
        raise
    status('complete')


if __name__=='__main__':
    main()
