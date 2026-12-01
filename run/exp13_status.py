"""Read-only Exp13 stage and scheduler status; no Torch imports."""
import json
from pathlib import Path
import subprocess

OUT=Path(__file__).resolve().parents[1]/'outputs/exp13_conditional_mean_2026-11-30'
probe=OUT/'probe_result.json'
if probe.exists():
    result=json.loads(probe.read_text())
    print('Offline mean-label diagnostic: completed',result['completed'],'RAW proxy gate passed',result['passed'],flush=True)
    print('Validation',json.dumps(result['summaries']['val']),flush=True)
phase=OUT/'mean_training'
for arm in ['branches','proxy']:
    folder=phase/'models'/arm
    history=folder/'history.json'
    if history.exists():
        row=json.loads(history.read_text())[-1]
        print('Pooled-mean training',arm,'step',row['step'],'train/val excess MSE',
              row['train']['excess_mean_mse'],row['val']['excess_mean_mse'],
              'val pooled16 excess MSE',row['val']['pooled_excess_mean_mse16'],flush=True)
    result=folder/'result.json'
    if result.exists():
        d=json.loads(result.read_text())
        print(arm,'completed',d['completed'],'selected',d['selected_step'],'generation eligible',d['eligible_for_generation'],flush=True)
for name in ['validation/eligibility.json','validation/result.json','result.json']:
    path=phase/name
    if path.exists():
        d=json.loads(path.read_text())
        if name=='result.json':d={k:v for k,v in d.items() if k!='validation'}
        print(name,json.dumps(d),flush=True)
jobs={}
for root in [OUT,phase]:
    path=root/'submission.json'
    if path.exists():jobs.update(json.loads(path.read_text())['jobs'])
subprocess.run(['squeue','-u','jt4994','-o','%.18i %.32j %.12T %.12M %R'],check=False)
if jobs:
    subprocess.run(['sacct','-X','-j',','.join(map(str,jobs.values())),
                    '--format=JobID,JobName%32,State,Elapsed,ExitCode','-P'],check=False)
