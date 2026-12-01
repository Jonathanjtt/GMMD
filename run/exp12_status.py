"""Read-only Exp12 status without Torch imports or scheduler mutations."""
import json
from pathlib import Path
import subprocess

OUT=Path(__file__).resolve().parents[1]/'outputs/exp12_single_segment_recovery_2026-11-30/revision2'
print('Output',OUT,flush=True)
for name in ['diagnostic/result.json','validation/eligibility.json','validation/result.json','audit.json','result.json']:
    path=OUT/name
    if path.exists():
        d=json.loads(path.read_text())
        if name=='diagnostic/result.json':d={k:v for k,v in d.items() if k!='results'}
        if name=='result.json':d={k:v for k,v in d.items() if k not in ['models','validation']}
        print(name,json.dumps(d,ensure_ascii=False),flush=True)
for stage in ['diagnostic','models']:
    for folder in sorted((OUT/stage).glob('*_k*')):
        path=folder/'history.json'
        if path.exists():
            h=json.loads(path.read_text());last=h[-1]
            print(stage,folder.name,'step',last['step'],'train/val native',last['train']['native'],last['val']['native'],
                'val composite',last['val']['composite'],'val excess_mean_mse',last['val']['excess_mean_mse'],
                'val calibration_error',last['val']['calibration_error'],flush=True)
manifest=json.loads((OUT/'submission.json').read_text())
subprocess.run(['squeue','-u','jt4994','-o','%.18i %.29j %.12T %.12M %R'],check=False)
subprocess.run(['sacct','-j',','.join(map(str,manifest['jobs'].values())),
    '--format=JobID,JobName%29,State,Elapsed,ExitCode','-P'],check=False)
