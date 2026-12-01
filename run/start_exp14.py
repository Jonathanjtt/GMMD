"""Submit bounded Exp14 with diagnostic, paired fits and gated validation."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp14_frozen_mean_covariance_2026-11-30'
assert (OUT/'protocol.json').exists()
path=OUT/'submission.json'
record=json.loads(path.read_text()) if path.exists() else dict(jobs={},
    scope='Four-root covariance-only fit gate, then matched6000-update native/composite covariance fits with selected Exp13 mean fixed; gated validation; no test, collection or four jumps.')


def submit(key,args,deps=()):
    if key in record['jobs']:return record['jobs'][key]
    cmd=['sbatch','--parsable','--job-name=gmmd-exp14-'+key,'--time=01:30:00']
    if deps:cmd+=['--dependency=afterok:'+':'.join(map(str,deps)),'--kill-on-invalid-dep=yes']
    cmd+=['run/exp11_gmm_first.sbatch','gmmd.experiments.frozen_mean_covariance_training',*args]
    job=int(subprocess.check_output(cmd,cwd=ROOT,text=True).strip().split(';')[0])
    record['jobs'][key]=job
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)
    print(key,job,flush=True);return job


diagnostic=submit('diagnostic',['diagnostic'])
fits=[submit(a,['fit','--arm',a],[diagnostic]) for a in ['native','composite']]
submit('validation',['evaluate'],fits)
