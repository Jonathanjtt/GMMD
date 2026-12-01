"""Read-only Exp14 status without Torch imports."""
import json
from pathlib import Path
import subprocess

OUT=Path(__file__).resolve().parents[1]/'outputs/exp14_frozen_mean_covariance_2026-11-30'
batch=OUT/'batch2'
roots=[OUT]
if (batch/'protocol.json').exists():
    OUT=batch;roots=[OUT/f'rank{r}' for r in [4,16]]
    report=OUT/'REPORT.json'
    print('Automated batch: max48000 full updates; diagnostic -> fits -> validation -> REPORT.md',flush=True)
    if report.exists():
        d=json.loads(report.read_text());print('Automatic report complete',d['automated_report_complete'],'audit errors',d['audit_errors'],flush=True)
for root in roots:
    for rel in ['diagnostic/result.json','models/native/result.json','models/composite/result.json','validation/result.json','result.json']:
        path=root/rel
        if path.exists():
            d=json.loads(path.read_text())
            print(root.name,rel,{k:v for k,v in d.items() if k in ['completed','passed','steps','selected_step','eligible_for_generation','reason','status','final_mmd2','final_cosine','conditional_energy']},flush=True)
    for arm in ['native','composite']:
        path=root/f'models/{arm}/history.json'
        if path.exists():
            row=json.loads(path.read_text())[-1];print(root.name,arm,'latest',row['step'],{k:row['val'][k] for k in ['native','composite','excess_mean_mse','calibration_error']},flush=True)
subprocess.run(['squeue','-u','jt4994','-o','%.18i %.32j %.12T %.12M %R'],check=False)
path=OUT/'submission.json'
if path.exists():
    jobs=json.loads(path.read_text())['jobs']
    subprocess.run(['sacct','-X','-j',','.join(map(str,jobs.values())),'--format=JobID,JobName%32,State,Elapsed,ExitCode','-P'],check=False)
