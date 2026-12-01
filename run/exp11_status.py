"""Read-only Exp11 status; no Torch import and no scheduler mutations."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'
print('Output:',OUT)
for relative in ['submission.json','sanity/progress.json','sanity/result.json',
                 'optimization_v2/sanity/progress.json','optimization_v2/sanity/result.json','models/k1/result.json',
                 'models/k4/result.json','validation/gate.json','result.json']:
    path=OUT/relative
    if not path.exists():continue
    value=json.loads(path.read_text())
    if relative.endswith('sanity/result.json'):value={k:value[k] for k in ['completed','passed','next_action']}
    elif relative.endswith('result.json') and '/k' in relative:
        value={k:value[k] for k in ['completed','selected_step','steps','train_nll_reduction','val_gain_over_gaussian_reference','learning_gate_passed']}
    elif relative=='validation/gate.json':value={k:value[k] for k in ['passed','reason']}
    elif relative=='result.json':value={k:value[k] for k in ['status','reason']}
    print(relative,json.dumps(value,ensure_ascii=False))
print('Saved data:',{s:len(list((OUT/'data'/s).glob('*.npz'))) for s in ['train','val','test']})
for k in (1,4):
    path=OUT/f'models/k{k}/history.json'
    if path.exists():
        last=json.loads(path.read_text())[-1]
        print(f'K{k}: step {last["step"]}; full train NLL={last["train"]["nll"]:.6f}; full val NLL={last["val"]["nll"]:.6f}')
if (OUT/'submission.json').exists():
    manifest=json.loads((OUT/'submission.json').read_text())
    ids=[manifest['sanity_job'],*manifest['jobs'].values()]
    subprocess.run(['squeue','-j',','.join(map(str,ids)),'-o','%.18i %.26j %.10T %.10M %R'],check=False)
