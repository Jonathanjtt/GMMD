"""Launch the registered bounded mean-control phase, persisting each accepted job."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp13_conditional_mean_2026-11-30/mean_training'
assert (OUT/'protocol.json').exists(),'Register and freeze protocol first.'
path=OUT/'submission.json'
record=json.loads(path.read_text()) if path.exists() else dict(jobs={},stages={},
    preflight='Three numerical tests passed: bridge identity, projected-mean MSE identity and preservation of frozen covariance.',
    scope='Two matched6000-update pooled-mean fits, fixed high-frequency mean/covariance, validation generation only after mean gates; no test or four-jump training.')

def submit(key,stage,arguments,dependency=None):
    if key in record['jobs']:return record['jobs'][key]
    cmd=['sbatch','--parsable','--job-name=gmmd-exp13-'+key,
         '--time='+('01:30:00' if key=='validation' else '01:00:00')]
    if dependency:cmd+=['--dependency=afterok:'+':'.join(map(str,dependency)),'--kill-on-invalid-dep=yes']
    cmd+=['run/exp11_gmm_first.sbatch','gmmd.experiments.conditional_mean_training',*arguments]
    answer=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
    job=int(answer.split(';')[0]);record['jobs'][key]=job;record['stages'][key]=stage
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(path)
    print(key,job,flush=True);return job

fits=[submit('mean_'+arm,'Pooled-mean train from '+arm+' labels; full train/val monitoring.',['fit','--arm',arm]) for arm in ['branches','proxy']]
submit('validation','Conditional and final validation for eligible checkpoints only.',['evaluate'],fits)
