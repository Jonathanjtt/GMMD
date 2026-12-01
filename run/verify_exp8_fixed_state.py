"""Independent saved-result checks for the fixed-condition diagnosis."""
import json
from pathlib import Path

import numpy as np
import torch

from gmmd.experiments import latent_bank as B
from gmmd.experiments.fixed_state_gmm import (
    OUT,SEEDS,ROWS,METHODS,PARENT,read,parent_case,data,transform,sample,fresh_seed,setup)
from gmmd.experiments.fixed_state_evaluation import ALL,spatial_metrics
from gmmd.experiments.transition_student_evaluation import energy
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_budget_extension import OUT as EXTENDED
from gmmd.experiments.coarse_mixture_control import NAME as COARSE


def verify(out=OUT):
    protocol=json.loads((out/'protocol.json').read_text())
    assert sha(out/'source.py')==sha(ROOT/'gmmd/experiments/fixed_state_gmm.py')==protocol['source_sha256']
    assert sha(PARENT/'protocol.json')==protocol['parent_protocol_sha256']
    evaluation=json.loads((out/'evaluation_protocol.json').read_text())
    assert sha(out/'evaluation_source.py')==sha(ROOT/'gmmd/experiments/fixed_state_evaluation.py')==evaluation['source_sha256']
    for name,digest in evaluation['old_nn_sha256'].items():
        source=EXTENDED if name.startswith('nn20k') else PARENT
        assert sha(source/f'models/k{name[-1]}/best.pt')==digest
    coarse_protocol=json.loads((out/'coarse_control_protocol.json').read_text())
    assert sha(out/'coarse_control_source.py')==sha(ROOT/'gmmd/experiments/coarse_mixture_control.py')==coarse_protocol['source_sha256']
    coarse_complete=json.loads((out/'coarse_control_complete.json').read_text())
    for name,digest in coarse_complete['files_sha256'].items():assert sha(out/name)==digest
    count=0;files={};models=0;draws=0
    for case in range(4):
        meta=json.loads((out/f'case{case}_complete.json').read_text())
        assert meta['completed'] and meta['seed']==SEEDS[case]
        count+=meta['new_teacher_examples']
        for name,digest in meta['files_sha256'].items():
            assert sha(out/name)==digest and name not in files;files[name]=digest
    assert count==236160
    for seed in SEEDS:
        for row in ROWS:
            j=row['j'];parent=parent_case(seed,j);targets=data(out,seed,j)
            np.testing.assert_array_equal(targets[:4],parent['targets'])
            all_seeds=[]
            for path in sorted((out/f'data/{seed}/j{j}').glob('b*.npz')):
                a=read(out,path);ids=a['branches']
                if int(ids[0])>=4:
                    np.testing.assert_array_equal(a['branch_seeds'],[fresh_seed(seed,j,int(i)) for i in ids])
                    assert int(a['new_teacher_examples'])==len(ids)*(row['end']-row['start'])
                else:assert str(a['parent_sha256'])==protocol['fixed_state_sha256'][f'{seed}_j{j}']
                all_seeds.extend(a['branch_seeds'].tolist())
            assert len(set(all_seeds))==64
            mean=targets[:32].astype(float).mean(0)
            for method in METHODS:
                m=read(out,out/f'models/{seed}/j{j}/{method}.npz')
                k=int(method[-1]);rank=4 if 'factor' in method else 0
                assert m['means'].shape==(k,196608) and m['loadings'].shape==(k,196608,rank)
                assert (m['noise']>0).all() and (m['noise']>=m['floor']).all()
                assert (m['weights']>0).all();np.testing.assert_allclose(m['weights'].sum(),1,atol=1e-12)
                history=json.loads(str(m['metadata_json']))
                selected=min(history['history'],key=lambda r:r['val_nll_per_dim'])
                assert selected['iteration']==history['selected_iteration']
                assert np.diff([r['train_loglik_per_dim'] for r in history['history']]).min()>=-1e-7
                if k==1:
                    pixel_mean=transform(torch.as_tensor(m['means'][0]),str(m['basis']),True).numpy()
                    physical=parent['baseline'][0]+float(parent['scales'][2])*pixel_mean.reshape(3,256,256)
                    np.testing.assert_allclose(physical,mean,atol=1e-6,rtol=1e-6)
                if seed==SEEDS[0] and j in (0,2):
                    z,labels=sample(m,32,fresh_seed(seed,j,500+k))
                    physical=(parent['baseline']+float(parent['scales'][2])*z.reshape(32,3,256,256)).astype(np.float32)
                    saved=read(out,out/f'evaluation/{seed}/j{j}/{method}_draws.npz')
                    np.testing.assert_array_equal(labels,saved['component_ids'])
                    np.testing.assert_allclose(physical[:4],saved['raw_first4'],atol=1e-6,rtol=1e-6)
                    draws+=32
                models+=1
            m=read(out,out/f'models/{seed}/j{j}/{COARSE}.npz')
            fine=np.ones(196608,bool);fine[m['coarse_indices']]=False
            assert len(m['coarse_indices'])==3072 and m['means'].shape==(4,196608)
            np.testing.assert_array_equal(m['means'][:,fine],np.repeat(m['means'][:1,fine],4,axis=0))
            np.testing.assert_array_equal(m['noise'][:,fine],np.repeat(m['noise'][:1,fine],4,axis=0))
            assert (m['noise']>0).all();models+=1
    val=json.loads((out/'val_metrics.json').read_text())['records']
    test=json.loads((out/'test_metrics.json').read_text())['records']
    selection=json.loads((out/'selection.json').read_text())
    validation_scores={m:float(np.mean([r['conditional_energy'] for r in val if r['method']==m])) for m in METHODS}
    assert selection['selected']==min(validation_scores,key=validation_scores.get)
    validation_scores[COARSE]=float(np.mean([r['conditional_energy'] for r in val if r['method']==COARSE]))
    assert selection['selected_with_adaptive_control']==min(validation_scores,key=validation_scores.get)
    assert selection['source_metrics_sha256']==sha(out/'val_metrics.json')
    quality=json.loads((out/'quality.json').read_text())
    for split,records in [('val',val),('test',test)]:
        assert len(records)==12*len(ALL)
        for r in records:
            folder=out/f'evaluation/{r["seed"]}/j{r["j"]}'
            target=read(out,folder/f'target_{split}.npz')
            np.testing.assert_array_equal(target['branch_ids'],np.arange(32,48) if split=='val' else np.arange(48,64))
            generated=read(out,folder/f'{r["method"]}_draws.npz')
            np.testing.assert_allclose(energy(generated['features'],target['features']),r['conditional_energy'],atol=1e-12)
    for method in ALL:
        mean=float(np.mean([r['conditional_energy'] for r in test if r['method']==method]))
        np.testing.assert_allclose(mean,quality['methods'][method]['energy'],atol=1e-12)
    result=dict(passed=True,new_transition_teacher_examples=count,models_verified=models,
                direct_draws_recomputed=draws,all64_branches_retained_per_case=True,
                k1_means_equal_across_covariance_controls=True,selection_validation_only=True,
                protocol_sha256=sha(out/'protocol.json'),quality_sha256=sha(out/'quality.json'),
                scope='Fixed-condition diagnostic, not unseen-condition generalization or acceleration')
    B.atomic_json(out/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':setup('cpu');verify()
