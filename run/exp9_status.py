"""Read-only Exp9 progress; no torch import or cluster mutation."""
import json
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[1];out=root/'outputs/exp9_multiscale_energy_2026-11-29'
result={'models':{},'failures':{}}
for objective in ('nll','energy'):
    for k in (1,4):
        name=f'{objective}_k{k}';folder=out/f'models/{objective}/k{k}'
        path=folder/'history.json';history=json.loads(path.read_text()) if path.exists() else []
        best=min(history,key=lambda r:r['validation']['score']) if history else None
        result['models'][name]=dict(latest_step=history[-1]['step'] if history else None,
            selected_step=best['step'] if best else None,best_validation=best['validation']['score'] if best else None,
            complete=(folder/'fit_complete.json').exists())
for path in out.glob('execution*.json'):
    state=json.loads(path.read_text())
    if state['status']=='failed':result['failures'][path.name]=state
result['evaluation_complete']=(out/'evaluation_complete.json').exists()
result['audit_passed']=json.loads((out/'audit.json').read_text())['passed'] if (out/'audit.json').exists() else None
submission=out/'submission.json'
if submission.exists():
    jobs=','.join(json.loads(submission.read_text()).values())
    query=subprocess.run(['squeue','-h','-j',jobs,'-o','%i %j %T %M %R'],capture_output=True,text=True)
    result['queue']=query.stdout.splitlines()
print(json.dumps(result,indent=2))
