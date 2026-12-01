"""Read current Exp7 progress without importing Torch or touching experiment data."""
import json
from pathlib import Path
import subprocess

out=Path(__file__).resolve().parents[1]/'outputs/exp7_real_transition_student_2026-11-27'
load=lambda p:json.loads(p.read_text()) if p.exists() else None
files=list((out/'data').glob('*/*_j*.npz'))
training={}
for k in (1,4):
    folder=out/'models'/f'k{k}';history=load(folder/'history.json') or []
    training[str(k)]=dict(step=history[-1]['step'] if history else 0,total_steps=4000,
                         complete=bool(load(folder/'fit_complete.json')),
                         best_validation_nll=min([r['validation']['nll_per_dim'] for r in history],default=None))
audit=load(out/'audit.json');quality=load(out/'quality.json')
phase='complete' if audit and audit.get('passed') else ('evaluating' if all(r['complete'] for r in training.values()) else ('training' if len(files)==264 else 'collecting'))
pause=load(out/'pause.json')
if pause and pause.get('status')=='paused_by_user':phase='paused_by_user'
result=dict(phase=phase,interval_files=len(files),total_interval_files=264,training=training,
            evaluation_complete=bool(load(out/'evaluation_complete.json')),audit_passed=bool(audit and audit.get('passed')),
            failures={p.stem:load(p) for p in out.glob('execution_*.json') if load(p).get('status')=='failed'})
if quality:result['quality']=dict(practical_teacher_margin_passed=quality['practical_teacher_margin_passed'],
                                  k4_minus_k1_nll_per_dim=quality['k4_minus_k1_nll_per_dim'])
try:result['queue']=subprocess.check_output(['squeue','-h','-u','jt4994','-o','%i %j %T %M %R'],text=True).strip().splitlines()
except subprocess.SubprocessError:result['queue']='unavailable'
print(json.dumps(result,indent=2))
