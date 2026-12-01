"""Saved-only audit of continued-training candidate draws and matched chains."""
import json
import numpy as np
import torch

from gmmd.experiments import latent_bank as B, transition_student as S
from gmmd.experiments.transition_budget_extension import OUT as TRAINED
from gmmd.experiments.transition_budget_chain import OUT, METHODS
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.conditional_chain_confirmation import paired_interval

S.setup('cpu')
p=json.loads((OUT/'protocol.json').read_text())
assert p['source_sha256']==sha(OUT/'source.py')==sha(ROOT/'gmmd/experiments/transition_budget_chain.py')
assert p['engine_sha256']==sha(ROOT/'gmmd/experiments/transition_student_evaluation.py')
assert p['parent_protocol_sha256']==sha(S.OUT/'protocol.json')
assert p['training_protocol_sha256']==sha(TRAINED/'protocol.json')
for method,digest in p['reused_controls'].items():assert sha(S.OUT/f'evaluation/{method}.npz')==digest
models={}
for k in (1,4):
    path=TRAINED/f'models/k{k}/best.pt';assert sha(path)==p['checkpoints'][str(k)]
    packet=torch.load(path,map_location='cpu',weights_only=False)
    assert packet['protocol_sha256']==sha(TRAINED/'protocol.json')
    assert packet['step']==min(packet['history'],key=lambda r:r['validation']['nll_per_dim'])['step']
    models[k]=S.MixtureStudent(k).eval();models[k].load_state_dict(packet['model'])
arrays={f'old_{m}':S.read(S.OUT,S.OUT/f'evaluation/{m}.npz') for m in METHODS}
arrays.update({m:S.read(S.OUT,S.OUT/f'evaluation/{m}.npz') for m in ('teacher39','teacher1000')})
decisions=draws=examples=0
for method in METHODS:
    all_images=[]
    for lo in range(0,16,4):
        seeds=S.SPLITS['test'][lo:lo+4];folder=OUT/f'chains/{method}/{seeds[0]}_{seeds[-1]}'
        previous=np.concatenate([S.read(S.OUT,S.OUT/f'data/test/{seed}_j0.npz')['state'] for seed in seeds])
        for row in S.ROWS:
            a=S.read(OUT,folder/f'j{row["j"]}.npz')
            np.testing.assert_array_equal(a['start_state'],previous)
            selected=np.argmin(a['scores'],1) if method.endswith('rank') else np.zeros(4,int)
            np.testing.assert_array_equal(selected,a['selected'])
            assert a['candidates'].shape==(4,4,3,256,256)
            expected=(1+(4 if row['end']==2000 else 8)+row['repair_end']-row['end'])*4
            assert int(a['teacher_examples'])==expected;examples+=expected
            if row['repair_end']==row['end']:np.testing.assert_array_equal(a['state'],a['candidates'][np.arange(4),selected])
            if lo==0:
                with torch.no_grad():params=models[int(method[1])](*[torch.as_tensor(a[key]) for key in ('start_state','clean','scales','times')])
                residual,labels,weights=S.draw(params,seeds,row['j'])
                generated=a['baseline'][:,None]+a['scales'][:,2,None,None,None,None]*residual.reshape(4,4,3,256,256)
                np.testing.assert_array_equal(labels,a['components'])
                np.testing.assert_allclose(generated,a['candidates'],atol=3e-4,rtol=5e-4)
                np.testing.assert_allclose(weights,a['weights'],atol=1e-5);draws+=4
            decisions+=4;previous=a['state']
        final=S.read(OUT,folder/'final.npz');np.testing.assert_array_equal(final['images'],np.clip(previous*255,0,255).astype(np.uint8))
        assert int(final['teacher_evals_per_image'])==1039;all_images.append(final['images'])
    a=S.read(OUT,OUT/f'evaluation/{method}.npz');np.testing.assert_array_equal(a['seeds'],S.SPLITS['test'])
    np.testing.assert_array_equal(a['images'],np.concatenate(all_images));arrays[f'new_{method}']=a
assert decisions==192 and draws==48 and examples==2496
quality=json.loads((OUT/'quality.json').read_text());ref=arrays['teacher1000'];metrics={}
for method,a in arrays.items():
    m=B.image_metrics(ref['images'].astype(np.float32)/255,a['images'].astype(np.float32)/255,ref['dino'],a['dino']);metrics[method]=m
    for key,value in m.items():np.testing.assert_allclose(value.mean(),quality['methods'][method]['paired'][key]['mean'],atol=1e-10)
for name,value in quality['comparisons'].items():
    a,b=name.split('_minus_')
    for key in ('ssim','cosine'):assert value[key]==paired_interval(metrics[a][key]-metrics[b][key])
B.atomic_json(OUT/'audit.json',dict(passed=True,decisions=decisions,recomputed_draws=draws,
    new_teacher_examples=examples,quality_sha256=sha(OUT/'quality.json')))
print('BUDGET CHAIN AUDIT PASSED',decisions,draws,examples)
