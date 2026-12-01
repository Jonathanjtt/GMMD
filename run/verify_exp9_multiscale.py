"""Saved-only provenance, candidate sampling and metric audit for Exp9."""
import json
import numpy as np
import torch
from gmmd.experiments import latent_bank as B,transition_student as S,fixed_state_gmm as F
from gmmd.experiments.multiscale_transition import OUT
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_student_evaluation import energy
from gmmd.experiments.conditional_chain_confirmation import paired_interval

S.setup('cpu');p=json.loads((OUT/'protocol.json').read_text())
assert p['source_sha256']==sha(OUT/'source.py')==sha(ROOT/'gmmd/experiments/multiscale_transition.py')
assert p['parent_source_sha256']==sha(ROOT/'gmmd/experiments/transition_student.py')
quality=json.loads((OUT/'quality.json').read_text());arrays={};decisions=draws=examples=conditional_draws=0;checkpoints={}
for objective in ('nll','energy'):
    group=OUT/f'evaluation/{objective}';ep=json.loads((group/'protocol.json').read_text());models={}
    assert ep['source_sha256']==sha(group/'source.py')==sha(ROOT/'gmmd/experiments/multiscale_transition_evaluation.py')
    assert ep['chain_engine_sha256']==sha(ROOT/'gmmd/experiments/transition_budget_chain.py')
    assert ep['parent_chain_engine_sha256']==sha(ROOT/'gmmd/experiments/transition_student_evaluation.py')
    assert ep['training_protocol_sha256']==sha(OUT/'protocol.json')
    assert ep['feature_engine_sha256']==sha(ROOT/'gmmd/features.py')
    for k in (1,4):
        path=OUT/f'models/{objective}/k{k}/best.pt';packet=torch.load(path,map_location='cpu',weights_only=False)
        assert sha(path)==ep['checkpoints'][str(k)]
        assert packet['protocol_sha256']==sha(OUT/'protocol.json')
        assert packet['step']==min(packet['history'],key=lambda r:r['validation']['score'])['step']
        assert json.loads((path.parent/'fit_complete.json').read_text())['steps']==4000
        model=S.MixtureStudent(k).eval();model.load_state_dict(packet['model']);models[k]=model
        checkpoints[f'{objective}_k{k}']=dict(path=str(path.relative_to(OUT)),sha256=sha(path),selected_step=packet['step'])
    for method in ('k1_first','k1_rank','k4_first','k4_rank'):
        images=[]
        for lo in range(0,16,4):
            seeds=S.SPLITS['test'][lo:lo+4];folder=group/f'chains/{method}/{seeds[0]}_{seeds[-1]}'
            previous=np.concatenate([S.read(S.OUT,S.OUT/f'data/test/{seed}_j0.npz')['state'] for seed in seeds])
            for row in S.ROWS:
                a=S.read(group,folder/f'j{row["j"]}.npz');np.testing.assert_array_equal(previous,a['start_state'])
                selected=np.argmin(a['scores'],1) if method.endswith('rank') else np.zeros(4,int)
                np.testing.assert_array_equal(selected,a['selected'])
                calls=(1+(4 if row['end']==2000 else 8)+row['repair_end']-row['end'])*4
                assert int(a['teacher_examples'])==calls;examples+=calls
                if row['end']==row['repair_end']:np.testing.assert_array_equal(a['state'],a['candidates'][np.arange(4),selected])
                if lo==0:
                    with torch.no_grad():params=models[int(method[1])](*[torch.as_tensor(a[key]) for key in ('start_state','clean','scales','times')])
                    z,labels,weights=S.draw(params,seeds,row['j'])
                    generated=a['baseline'][:,None]+a['scales'][:,2,None,None,None,None]*z.reshape(4,4,3,256,256)
                    np.testing.assert_array_equal(labels,a['components']);np.testing.assert_allclose(generated,a['candidates'],atol=3e-4,rtol=5e-4)
                    np.testing.assert_allclose(weights,a['weights'],atol=1e-5);draws+=4
                previous=a['state'];decisions+=4
            final=S.read(group,folder/'final.npz');np.testing.assert_array_equal(final['images'],np.clip(previous*255,0,255).astype(np.uint8))
            assert int(final['teacher_evals_per_image'])==1039;images.append(final['images'])
        a=S.read(group,group/f'features/{method}.npz');np.testing.assert_array_equal(a['images'],np.concatenate(images));np.testing.assert_array_equal(a['seeds'],S.SPLITS['test'])
        arrays[f'{objective}_{method}']=a
    rows=json.loads((group/'conditional_quality.json').read_text())['records'];assert len(rows)==24
    for r in rows:
        seed,j,k=r['seed'],r['j'],r['k'];a=S.read(group,group/f'conditional/{seed}_j{j}_k{k}.npz')
        target=F.read(F.OUT,F.OUT/f'evaluation/{seed}/j{j}/target_test.npz')['features']
        np.testing.assert_allclose(energy(a['features'],target),r['energy'],atol=1e-12)
        assert int(a['teacher_examples'])==(32 if j<2 else 0);examples+=int(a['teacher_examples'])
        if seed==F.SEEDS[0] and j in (0,2):
            parent=F.parent_case(seed,j);batch=S.prepare_batch([parent],[0],[0],'cpu')
            with torch.no_grad():params=models[k](*batch[:4])
            z,labels,_=S.draw(params,[F.fresh_seed(seed,j,400)],j,m=32)
            raw=(parent['baseline'][:,None]+float(parent['scales'][2])*z.reshape(1,32,3,256,256))[0]
            np.testing.assert_array_equal(labels[0],a['labels']);np.testing.assert_allclose(raw[:4],a['raw_first4'],atol=3e-4,rtol=5e-4);conditional_draws+=32
    for k in (1,4):
        selected=[r for r in rows if r['k']==k]
        np.testing.assert_allclose(np.mean([r['energy'] for r in selected]),quality['conditional'][f'{objective}_k{k}']['energy'],atol=1e-12)
from gmmd.experiments.transition_budget_extension import OUT as BASE
for method in ('k1_first','k1_rank','k4_first','k4_rank'):arrays[f'base_{method}']=S.read(BASE/'chain_evaluation',BASE/f'chain_evaluation/evaluation/{method}.npz')
for method in ('teacher39','teacher1000'):arrays[method]=S.read(S.OUT,S.OUT/f'evaluation/{method}.npz')
ref=arrays['teacher1000'];metrics={}
for method,a in arrays.items():
    m=B.image_metrics(ref['images'].astype(np.float32)/255,a['images'].astype(np.float32)/255,ref['dino'],a['dino']);metrics[method]=m
    for key,value in m.items():np.testing.assert_allclose(value.mean(),quality['methods'][method]['paired'][key]['mean'],atol=1e-10)
for name,value in quality['comparisons'].items():
    a,b=name.split('_minus_')
    for key in ('ssim','cosine'):assert value[key]==paired_interval(metrics[a][key]-metrics[b][key])
assert decisions==384 and draws==96 and conditional_draws==256 and examples==6016
B.atomic_json(OUT/'audit.json',dict(passed=True,decisions=decisions,chain_draws_recomputed=draws,
    conditional_draws_recomputed=conditional_draws,new_teacher_examples=examples,quality_sha256=sha(OUT/'quality.json')))
B.atomic_json(OUT/'model_packet/manifest.json',dict(checkpoints=checkpoints,
    model_class='gmmd.experiments.transition_student.MixtureStudent',sampler='gmmd.experiments.transition_student.draw',
    protocol_sha256=sha(OUT/'protocol.json'),recommended_for_acceleration=False,
    note='Experimental matched objective controls; inspect quality, all images and limitations. Checkpoint paths are relative to experiment root.'))
print('MULTISCALE AUDIT PASSED',decisions,draws,conditional_draws,examples)
