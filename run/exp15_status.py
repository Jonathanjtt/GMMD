"""Lightweight Exp15 scheduler and complete-stage status, no Torch imports."""
import json
from pathlib import Path
import subprocess

OUT=Path(__file__).resolve().parents[1]/'outputs/exp15_fixed_diagonal_2026-11-30'
for rank in [4,16]:
    folder=OUT/f'rank{rank}'
    for rel in ['direct/result.json','models/native/result.json','models/composite/result.json','validation/result.json']:
        path=folder/rel
        if path.exists():
            d=json.loads(path.read_text());print(rank,rel,{k:v for k,v in d.items() if k in ['completed','steps','selected_step','empirical_gate_passed','eligible_for_generation','generated','final_mmd2','final_cosine']},flush=True)
    for arm in ['native','composite']:
        p=folder/f'models/{arm}/history.json'
        if p.exists():
            row=json.loads(p.read_text())[-1]
            print(rank,arm,'latest',row['step'],'elapsed',round(row.get('seconds',0)),'val',{k:row['val'][k] for k in ['native','composite','calibration_error']},flush=True)
report=OUT/'REPORT.json'
if report.exists():print('Automatic report',json.loads(report.read_text())['automated_report_complete'],flush=True)
subprocess.run(['squeue','-u','jt4994','-o','%.18i %.32j %.12T %.12M %R'],check=False)
p=OUT/'submission.json'
if p.exists():
    jobs=json.loads(p.read_text())['jobs']
    subprocess.run(['sacct','-X','-j',','.join(map(str,jobs.values())),'--format=JobID,JobName%32,State,Elapsed,ExitCode','-P'],check=False)
