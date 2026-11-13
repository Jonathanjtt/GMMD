"""Summarize saved results; plots never rerun encoders or mixture fitting."""
from pathlib import Path
import csv
import json

import numpy as np


def report(out):
    out=Path(out)
    val=json.loads((out/'validation_complete.json').read_text())
    test=json.loads((out/'test_complete.json').read_text())
    from gmmd.experiments.latent_feasibility import sha
    assert test['selection_sha256']==sha(out/'validation_complete.json')
    directory=out/'report';directory.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'spherical':'#28618e','diag':'#d37b35','full':'#46885d'}
    sizes=[64,128,256,512,768]
    controls={key:{metric:float(np.mean([c[key][metric] for c in test['controls']]))
                   for metric in ['mmd2','swd']} for key in ['dino','pixel']}
    rows=[]
    for tag,result in test['models'].items():
        model=val['models'][tag];runs=result['runs']
        rows.append(dict(method=tag,rep=model['rep'],n=model['n'],rank=model['rank'],cov=model['cov'],K=model['K'],
          val_mmd2=model['validation']['dino']['mmd2'],test_mmd2=result['summary']['dino']['mmd2']['mean'],
          test_mmd2_mc_sd=result['summary']['dino']['mmd2']['sd'],test_swd=result['summary']['dino']['swd']['mean'],
          test_swd_mc_sd=result['summary']['dino']['swd']['sd'],singletons=model['singleton_components'],
          singleton_weight=model['singleton_weight'],effective_components=model['effective_components'],
          fit_cpu_s=model['fit_s'],nearest_train_cosine=np.mean([x['nearest_train_cosine']['mean'] for x in runs]),
          matched_nn_gap=np.mean([x['matched_nn_gap']['mean'] for x in runs]),
          fraction_train_cosine_above_099=np.mean([x['fraction_train_cosine_above_099'] for x in runs]),
          decode_gpu_ms=np.mean([x['costs_ms']['decode_gpu'] for x in runs]),
          draw_cpu_ms=np.mean([x['costs_ms']['draw_cpu'] for x in runs])))
    with (directory/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    lookup={r['method']:r for r in rows}

    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for cov in colors:
        chosen=[lookup[test['groups'][f'vq_f4_size_n{n}_r16_{cov}']] for n in sizes]
        assert all(r['K']==4 and r['rank']==16 for r in chosen)
        for ax,metric,sd in [(axes[0],'test_mmd2','test_mmd2_mc_sd'),(axes[1],'test_swd','test_swd_mc_sd')]:
            ax.errorbar(sizes,[r[metric] for r in chosen],yerr=[r[sd] for r in chosen],
                        color=colors[cov],marker='o',capsize=2,label=cov)
    for ax,key,title in zip(axes,['mmd2','swd'],['Test DINO MMD²','Test DINO SWD']):
        ax.axhline(controls['dino'][key],ls=':',color='gray',label='Teacher comparison')
        ax.set_xlabel('Training images');ax.set_ylabel(title+' (lower is better)');ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle('Matched data/covariance comparison: VQ f4, PCA16, K=4; bars = generation MC SD')
    fig.tight_layout();fig.savefig(directory/'data_covariance_curve.png',dpi=200);fig.savefig(directory/'data_covariance_curve.pdf');plt.close(fig)

    recon=[]
    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for ax,rep in zip(axes,['vq_f4','kl_f8']):
        ns=sizes if rep=='vq_f4' else [768]
        native=json.loads((out/'cache'/f'{rep}_summary.json').read_text())['metrics']['val']['ssim']['mean']
        for n in ns:
            path=out/'representations'/rep/f'n{n}'
            candidates=[]
            for p in sorted(path.glob('reconstruction_rank*.json')):
                r=json.loads(p.read_text());recon.append(r);candidates.append(r)
            candidates.sort(key=lambda x:x['rank'])
            ax.plot([r['rank'] for r in candidates],[r['metrics']['ssim']['mean'] for r in candidates],marker='o',label=f'n={n}')
        ax.axhline(native,color='gray',ls=':',label='Native AE')
        ax.set_title(rep);ax.set_xlabel('PCA rank');ax.set_ylabel('Validation SSIM');ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.suptitle('Representation loss before fitting any GMM');fig.tight_layout()
    fig.savefig(directory/'pca_reconstruction.png',dpi=200);fig.savefig(directory/'pca_reconstruction.pdf');plt.close(fig)

    # Plot saved native/PCA round trips for the same faces; never decode again.
    from gmmd.experiments import latent_bank as B
    from gmmd.experiments.latent_feasibility import mosaic
    images,splits=B.bank();ids=splits['val'][:6];native_images={}
    for p in (out/'encoded/vq_f4').glob('block*.npz'):
        with np.load(p,allow_pickle=False) as a:
            common=set(ids.tolist())&set(a['ids'].tolist())
            if common:
                index={int(j):i for i,j in enumerate(a['ids'])};y=a['reconstructed_uint8']
                for j in common:native_images[j]=y[index[j]].astype(np.float32)/255
    assert len(native_images)==len(ids)
    previews=[]
    for rank in [16,64]:
        with np.load(out/f'representations/vq_f4/n768/reconstruction_rank{rank}.npz',allow_pickle=False) as a:
            np.testing.assert_array_equal(a['preview_ids'][:6],ids);previews.append(a['preview_images'][:6])
    mosaic([images[ids].astype(np.float32)/255,np.stack([native_images[int(i)] for i in ids]),*previews],
        directory/'reconstruction_examples.png',['Teacher','Native VQ f4','PCA16 (train768)','PCA64 (train768)'])

    lines=['# Exp6 continuation: more teacher data and richer covariance','',
      'The earlier teacher expansion is complete: its 1,024-image bank was audited. No teacher samples were regenerated in this continuation. '
      'The exact original64 codes/features were reused. Training768 / validation128 / test128 are disjoint.','',
      'The VQ size curves keep PCA16 and K=4 fixed. Spherical, diagonal and full covariance are matched '
      'at each training size. K=1 is a validation control. Full covariance is restricted to PCA dimensions ≤64.','',
      'PCA is refitted on each training subset. Consequently the size curves measure the total effect of data '
      'on the PCA-plus-GMM pipeline, not the effect of mixture-fitting sample count with a frozen PCA basis. '
      'Within each size, all covariance families share exactly the same PCA transform.','',
      'PCA/normalization use each training subset only. All ranks and model choices were saved before test evaluation. '
      'Test errors below average three independent generated128 batches against the same test128 references. '
      'The reported SD reflects generation randomness; it is not a population confidence interval.','',
      '![Data and covariance](report/data_covariance_curve.png)','',
      '## Does more data help the fixed-rank mixture?','',
      '| Covariance | n64 test MMD² | n768 test MMD² | n64 SWD | n768 SWD |','|---|---:|---:|---:|---:|']
    for cov in colors:
        a=lookup[test['groups'][f'vq_f4_size_n64_r16_{cov}']];b=lookup[test['groups'][f'vq_f4_size_n768_r16_{cov}']]
        lines.append(f"| {cov} | {a['test_mmd2']:.5f} | {b['test_mmd2']:.5f} | {a['test_swd']:.4f} | {b['test_swd']:.4f} |")
    lines.extend(['',f"Same-count teacher128/test128 comparison: DINO MMD² {controls['dino']['mmd2']:.5f}; SWD {controls['dino']['swd']:.4f}. This is a finite-sample comparison, not a theoretical floor.",'',
      '## Does the less destructive representation help?','',
      '![Reconstruction](report/pca_reconstruction.png)','',
      '| Representation | n | rank | Validation SSIM | Validation PSNR |','|---|---:|---:|---:|---:|'])
    for r in recon:lines.append(f"| {r['representation']} | {r['n']} | {r['rank']} | {r['metrics']['ssim']['mean']:.4f} | {r['metrics']['psnr']['mean']:.2f} |")
    lines.extend(['','![Same six validation faces through native and PCA representations](report/reconstruction_examples.png)',''])
    lines.extend(['','## Native K16: component occupancy and training resemblance','',
      'The old KL K16 model had 11 singleton components from 32 fitting images. The following models use 768 fitting images. '
      'The old test metrics used a different reference set and are not directly compared numerically.','',
      '| Representation | Covariance | Singleton components | Singleton weight | Effective components | Test MMD² | Nearest training cosine | Matched NN gap |',
      '|---|---|---:|---:|---:|---:|---:|---:|'])
    for rep in ['vq_f4','kl_f8']:
        for cov in ['spherical','diag']:
            r=lookup[test['groups'][f'{rep}_native_n768_{cov}']]
            lines.append(f"| {rep} | {cov} | {r['singletons']} | {r['singleton_weight']:.4f} | {r['effective_components']:.2f} | {r['test_mmd2']:.5f} | {r['nearest_train_cosine']:.4f} | {r['matched_nn_gap']:.4f} |")
    lines.extend(['','## Validation-selected full-data candidates',''])
    for rep in ['vq_f4','kl_f8']:
        candidates=[r for r in rows if r['rep']==rep and r['n']==768]
        winner=min(candidates,key=lambda r:r['val_mmd2'])
        lines.extend([f"- {rep}: `{winner['method']}`; test MMD² {winner['test_mmd2']:.5f} ± {winner['test_mmd2_mc_sd']:.5f}; SWD {winner['test_swd']:.4f}.",'',
                      f"![Unselected first eight draws and nearest training images](models/{winner['method']}/test_seed720001.png)",''])
    lines.extend(['## Costs, interpretation and limits','',
      f"Selected-model mixture fit CPU seconds: {min(r['fit_cpu_s'] for r in rows):.3f}–{max(r['fit_cpu_s'] for r in rows):.3f}. "
      f"Decoder GPU ms/image: {min(r['decode_gpu_ms'] for r in rows):.2f}–{max(r['decode_gpu_ms'] for r in rows):.2f}. "
      'Compute timings exclude transfers, feature extraction, metrics and I/O; full-covariance draws include a Cholesky factorization.','',
      'Inspect the grids before calling any method satisfactory. Lower MMD can coexist with blurred, distorted or training-like images. '
      'Nearest-training cosine alone is not a copy detector; its absolute value also depends on training-bank size. '
      'The NN gap instead compares equally sized training/held-out candidate banks for each evaluated model.','',
      'More data and directional covariance are tested here. Student amortization is deferred until the underlying distribution model is useful. '
      'A teacher/GMM hybrid remains a separate transition experiment: the clean unconditional latent GMM cannot directly replace a conditional noisy-state transition. '
      'Exp5’s j3–j5 target swaps motivate retaining teacher steps at mid noise, but this has not been revalidated for latent models.','',
      'See `report/results.csv`, `protocol.json`, `validation_complete.json` and `test_complete.json` for numerical details. '
      'Saved PCA/GMM parameters and generation batches support exact reuse.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (directory/'summary.json').write_text(json.dumps(dict(controls=controls,models=rows,reconstruction=recon),indent=2)+'\n')
    print('REPORT COMPLETE',out/'REPORT.md',flush=True)


if __name__=='__main__':
    import argparse
    from gmmd.experiments.latent_bank import OUT
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT)
    report(p.parse_args().out)
