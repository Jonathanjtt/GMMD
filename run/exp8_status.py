"""Fast read-only progress for Exp8, without importing Torch."""
import json
from pathlib import Path
import subprocess

out=Path(__file__).resolve().parents[1]/'outputs/exp8_fixed_state_diagnostic_2026-11-29'
load=lambda p:json.loads(p.read_text()) if p.exists() else None
cases={str(i):load(out/f'case{i}_complete.json') is not None for i in range(4)}
audit=load(out/'audit.json');quality=load(out/'quality.json')
state=dict(phase='complete' if audit and audit.get('passed') else ('evaluating' if all(cases.values()) else 'collecting_and_fitting'),
           cases_complete=cases,data_blocks=len(list((out/'data').glob('*/j*/b*.npz'))),total_data_blocks=108,
           models=len(list((out/'models').glob('*/j*/*.npz'))),total_models=84,
           evaluation_complete=bool(load(out/'evaluation_complete.json')),
           failures={p.stem:load(p) for p in out.glob('execution_*.json') if load(p).get('status')=='failed'})
if quality:state['quality']=dict(selected=quality['selected_on_validation'],local_fit_improvement_gate=quality['local_fit_improvement_gate'])
try:state['queue']=subprocess.check_output(['squeue','-h','-u','jt4994','-o','%i %j %T %M %R'],text=True).strip().splitlines()
except subprocess.SubprocessError:state['queue']='unavailable'
print(json.dumps(state,indent=2))
