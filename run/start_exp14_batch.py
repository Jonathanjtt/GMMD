"""Submit the whole rank diagnosis/train/validate/report DAG exactly once."""
import json
import hashlib
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp14_frozen_mean_covariance_2026-11-30/batch2'
assert (OUT/'protocol.json').exists(),'Freeze batch protocol first'
source_paths=['run/start_exp14_batch.py','run/report_exp14_batch.py','run/exp14_batch_report.sbatch','run/exp14_status.py']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=dict(protocol_sha256=sha(OUT/'protocol.json'),sources={rel:sha(ROOT/rel) for rel in source_paths})
manifest_path=OUT/'automation_manifest.json'
if manifest_path.exists():assert json.loads(manifest_path.read_text())==manifest,'Frozen batch automation changed'
else:
    for rel in source_paths:
        dest=OUT/'automation_sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
path=OUT/'submission.json'
record=json.loads(path.read_text()) if path.exists() else dict(jobs={},dependencies={},
    scope='Two rank diagnostics, four fits up to12000 updates with plateau stopping, independently gated validation, unconditional final CPU diagnosis/report. No manual release between stages.')


def submit(key,arguments,deps=(),condition='afterok',report=False):
    if key in record['jobs']:return record['jobs'][key]
    cmd=['sbatch','--parsable','--job-name=gmmd-exp14b-'+key,'--time='+('00:30:00' if report else '02:00:00')]
    if deps:cmd+=['--dependency='+condition+':'+':'.join(map(str,deps)),'--kill-on-invalid-dep=yes']
    if report:cmd+=['run/exp14_batch_report.sbatch']
    else:cmd+=['run/exp11_gmm_first.sbatch','gmmd.experiments.batched_covariance_training',*arguments]
    job=int(subprocess.check_output(cmd,cwd=ROOT,text=True).strip().split(';')[0])
    record['jobs'][key]=job;record['dependencies'][key]=dict(condition=condition,jobs=list(deps))
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)
    print(key,job,flush=True);return job


validations=[]
for rank in [4,16]:
    diagnostic=submit(f'r{rank}_diagnostic',['diagnostic','--rank',str(rank)])
    fits=[submit(f'r{rank}_{arm}',['fit','--rank',str(rank),'--arm',arm],[diagnostic]) for arm in ['native','composite']]
    validations.append(submit(f'r{rank}_validation',['evaluate','--rank',str(rank)],fits,'afterany'))
submit('report',[],validations,'afterany',report=True)
