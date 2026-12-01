"""Read-only stage-aware status of the completed Exp11 review and its controls."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp11_review_2026-11-30'
manifest=json.loads((OUT/'submission.json').read_text())
for stage,job in manifest['jobs'].items():
    print(stage,job,manifest['stages'][stage],flush=True)
for name in ['diagnostic_complete.json','diagnostic_progress.json',
             'budget_validation/progress.json','budget_validation/result.json']:
    p=OUT/name
    if p.exists():
        value=json.loads(p.read_text())
        if name.endswith('result.json'):
            value={k:v for k,v in value.items() if k!='rows'}
        print(name,json.dumps(value,ensure_ascii=False),flush=True)
subprocess.run(['squeue','-u','jt4994','-o','%.18i %.28j %.12T %.12M %R'],check=False)
subprocess.run(['sacct','-j',','.join(map(str,manifest['jobs'].values())),
                '--format=JobID,JobName%26,State,Elapsed,ExitCode','-P'],check=False)
