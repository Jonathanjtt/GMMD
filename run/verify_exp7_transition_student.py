"""Saved-only audit of disjoint roots, data provenance and complete GMM chains."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_student import (
    OUT,ROWS,SPLITS,MixtureStudent,draw,read,seed_for,setup)
from gmmd.experiments.transition_student_evaluation import METHODS,energy


def audit(out,check_draws=False):
    protocol=json.loads((out/'protocol.json').read_text())
    assert sha(ROOT/'gmmd/experiments/transition_student.py')==protocol['source_sha256']==sha(out/'source.py')
    assert sha(ROOT/'gmmd/pipeline.py')==protocol['pipeline_sha256']
    assert sha(Path(protocol['checkpoint']))==protocol['checkpoint_sha256']
    for a in SPLITS:
        for b in SPLITS:
            if a!=b:assert not set(SPLITS[a])&set(SPLITS[b])
    count=0;files={};teacher_examples=0
    for shard in range(4):
        meta=json.loads((out/f'collect_shard{shard}_complete.json').read_text())
        assert meta['completed'] and meta['protocol_sha256']==sha(out/'protocol.json')
        teacher_examples+=meta['new_teacher_examples']
        for p,digest in meta['files_sha256'].items():
            assert sha(out/p)==digest and p not in files;files[p]=digest
    for split,seeds in SPLITS.items():
        for seed in seeds:
            previous=None
            for row in ROWS:
                p=out/'data'/split/f'{seed}_j{row["j"]}.npz';a=read(out,p)
                assert str(p.relative_to(out)) in files
                assert int(a['seed'])==seed and json.loads(str(a['row_json']))==row
                assert a['state'].shape==(1,3,256,256)
                assert a['targets'].shape==(protocol['branches'][split],3,256,256)
                for key in ('state','clean','baseline','targets','next_anchor','scales'):assert np.isfinite(a[key]).all()
                np.testing.assert_array_equal(a['branch_seeds'],[seed_for(seed,20+row['j'],b) for b in range(len(a['targets']))])
                if previous is not None:np.testing.assert_array_equal(a['state'],previous)
                if row['repair_end']==row['end'] and row['end']!=2000:
                    np.testing.assert_array_equal(a['next_anchor'][0],a['targets'][0])
                previous=a['next_anchor'];count+=1
    assert count==264 and len(files)==264
    # Resume metadata counts this invocation only. Credit hash-verified retained
    # work separately; cancelled in-flight calls were not fully metered.
    resumed_examples=teacher_examples
    resume_path=out/'resume_manifest.json'
    discarded_inflight_unmetered=False
    if resume_path.exists():
        resume=json.loads(resume_path.read_text())
        for name,digest in resume['existing_files_sha256'].items():assert sha(out/name)==digest
        assert resumed_examples==resume['expected_new_teacher_examples']
        teacher_examples+=resume['retained_teacher_examples']
        discarded_inflight_unmetered=True
    assert teacher_examples==310088
    eval_protocol=json.loads((out/'evaluation_protocol.json').read_text())
    assert eval_protocol['evaluation_source_sha256']==sha(out/'evaluation_source.py')==sha(ROOT/'gmmd/experiments/transition_student_evaluation.py')
    quality=json.loads((out/'quality.json').read_text());arrays={};decisions=0
    models={};draw_checked=0
    for k in (1,4):
        p=out/f'models/k{k}/best.pt'
        assert sha(p)==eval_protocol['models'][str(k)]
        meta=json.loads((p.parent/'fit_complete.json').read_text())
        assert meta['steps']==4000 and meta['model_sha256']==sha(p)
        checkpoint=torch.load(p,map_location='cpu',weights_only=False)
        assert checkpoint['protocol_sha256']==sha(out/'protocol.json')
        # Checkpoint choice can be recomputed without looking at any test result.
        best_row=min(checkpoint['history'],key=lambda r:r['validation']['nll_per_dim'])
        assert best_row['step']==checkpoint['step']
        if check_draws:
            m=MixtureStudent(k).eval();m.load_state_dict(checkpoint['model']);models[k]=m
    for method in METHODS:
        p=out/'evaluation'/f'{method}.npz';arrays[method]=read(out,p)
        np.testing.assert_array_equal(arrays[method]['seeds'],SPLITS['test'])
        assert arrays[method]['images'].shape==(16,3,256,256)
        for lo in range(0,16,4):
            seeds=SPLITS['test'][lo:lo+4];folder=out/'chains'/method/f'{seeds[0]}_{seeds[-1]}'
            final=read(out,folder/'final.npz')
            assert int(final['teacher_evals_per_image'])==(2000 if method=='teacher1000' else 1039)
            np.testing.assert_array_equal(final['images'],arrays[method]['images'][lo:lo+4])
            if method.startswith('teacher'):continue
            previous=None
            for row in ROWS:
                a=read(out,folder/f'j{row["j"]}.npz')
                expected=np.argmin(a['scores'],1) if method.endswith('rank') else np.zeros(4,int)
                np.testing.assert_array_equal(a['selected'],expected)
                if previous is not None:np.testing.assert_array_equal(a['start_state'],previous)
                if row['repair_end']==row['end']:
                    np.testing.assert_array_equal(a['state'],a['candidates'][np.arange(4),expected])
                expected_calls=(1+(4 if row['end']==2000 else 8)+row['repair_end']-row['end'])*4
                assert int(a['teacher_examples'])==expected_calls
                if check_draws and lo==0:
                    with torch.no_grad():
                        k=int(method[1]);params=models[k](*[torch.as_tensor(a[name]) for name in ('start_state','clean','scales','times')])
                    residual,labels,weights=draw(params,seeds,row['j'])
                    generated=a['baseline'][:,None]+a['scales'][:,2,None,None,None,None]*residual.reshape(4,4,3,256,256)
                    np.testing.assert_array_equal(labels,a['components'])
                    # CPU/GPU convolution roundoff, not a distribution-temperature change.
                    np.testing.assert_allclose(generated,a['candidates'],atol=3e-4,rtol=5e-4)
                    np.testing.assert_allclose(weights,a['weights'],atol=1e-5)
                    draw_checked+=4
                previous=a['state'];decisions+=4
    ref=arrays['teacher1000'];metrics={}
    for method,a in arrays.items():
        m=B.image_metrics(ref['images'].astype(np.float32)/255,a['images'].astype(np.float32)/255,ref['dino'],a['dino'])
        metrics[method]=m
        for key,values in m.items():np.testing.assert_allclose(values.mean(),quality['methods'][method]['paired'][key]['mean'],atol=1e-10)
    for name,record in quality['comparisons'].items():
        a,b=name.split('_minus_')
        for metric in ('ssim','cosine'):
            from gmmd.experiments.conditional_chain_confirmation import paired_interval
            assert paired_interval(metrics[a][metric]-metrics[b][metric])==record[metric]
    for seed in SPLITS['test']:
        for row in ROWS:
            a=read(out,out/'conditional'/f'{seed}_j{row["j"]}.npz')
            m=json.loads(str(a['metrics_json']))
            for k in (1,4):np.testing.assert_allclose(energy(a[f'k{k}_features'],a['teacher_features']),m['models'][str(k)]['energy'],atol=1e-12)
    execution=json.loads((out/'execution_evaluate.json').read_text())
    assert execution['status']=='complete' and execution['new_teacher_examples']==4272
    result=dict(passed=True,data_files=count,disjoint_roots={k:len(v) for k,v in SPLITS.items()},
                decisions=decisions,draws_recomputed=draw_checked,usable_data_teacher_examples=teacher_examples,
                resumed_new_teacher_examples=resumed_examples,cancelled_inflight_work_unmetered=discarded_inflight_unmetered,
                evaluation_new_teacher_examples=execution['new_teacher_examples'],all_test_roots_retained=True,
                checkpoint_selection_validation_only=True,protocol_sha256=sha(out/'protocol.json'),
                quality_sha256=sha(out/'quality.json'),practical_teacher_margin_passed=quality['practical_teacher_margin_passed'])
    assert decisions==192
    B.atomic_json(out/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--check-draws',action='store_true');a=p.parse_args()
    setup('cpu');audit(a.out,a.check_draws)
