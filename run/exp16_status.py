"""Read-only Exp16 stage/history status without importing Torch."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/exp16_data_budget_confirmation_2026-12-01'
for path in sorted(OUT.glob('execution_*.json')):
    print(path.name, json.loads(path.read_text()), flush=True)
for folder in sorted((OUT/'cases').glob('*')):
    print('Root', folder.name, 'branch chunks', len(list(folder.glob('branches_*.npz'))), '/16',
          'selected models', len(list((folder/'models').glob('*.npz'))), '/9',
          'evaluated', (folder/'evaluation.npz').exists(), flush=True)
for folder in sorted((OUT/'neural').glob('*')):
    path = folder/'history.json'
    if path.exists():
        row = json.loads(path.read_text())[-1]
        print(folder.name, 'latest step', row['step'], 'train NLL', row['train']['native'],
              'val NLL', row['val']['native'], 'complete', (folder/'result.json').exists(), flush=True)
path = OUT/'REPORT.json'
if path.exists():
    d = json.loads(path.read_text()); print('REPORT', {k: d[k] for k in ['completed', 'roots', 'errors']}, flush=True)
subprocess.run(['squeue', '-u', 'jt4994', '-o', '%.18i %.32j %.12T %.12M %R'], check=False)
path = OUT/'submission.json'
if path.exists():
    jobs = json.loads(path.read_text())['jobs']
    subprocess.run(['sacct', '-X', '-j', ','.join(map(str, jobs.values())),
                    '--format=JobID,JobName%32,State,Elapsed,ExitCode', '-P'], check=False)
