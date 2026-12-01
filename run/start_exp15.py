"""Idempotent complete Exp15 batch, at most four concurrent GPU stages."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/exp15_fixed_diagonal_2026-11-30'
assert (OUT/'protocol.json').exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sources=['run/start_exp15.py','run/report_exp15.py','run/exp15_status.py','run/exp15_report.sbatch','run/review_exp13.py']
manifest=dict(protocol_sha256=sha(OUT/'protocol.json'),sources={rel:sha(ROOT/rel) for rel in sources})
path=OUT/'automation_manifest.json'
if path.exists():assert json.loads(path.read_text())==manifest
else:
    for rel in sources:
        dest=OUT/'automation_sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    path.write_text(json.dumps(manifest,indent=2)+'\n')
path=OUT/'submission.json'
record=json.loads(path.read_text()) if path.exists() else dict(jobs={'counterfactual':json.loads((OUT/'counterfactual/submission.json').read_text())['job']},dependencies={},
    scope='Counterfactual attribution; two unamortized factor fits; four independent full-data factor-only fits up to12000 updates each; calibrated validation; unconditional automatic report. No scientific diagnostic gate cancels full fits.')


def submit(key,arguments,deps=(),report=False):
    if key in record['jobs']:return record['jobs'][key]
    limit='00:30:00' if report else ('00:20:00' if key.endswith('direct') else '01:00:00')
    cmd=['sbatch','--parsable','--job-name=gmmd-exp15-'+key,'--time='+limit]
    if deps:cmd+=['--dependency=afterany:'+':'.join(map(str,deps)),'--kill-on-invalid-dep=yes']
    if report:cmd+=['run/exp15_report.sbatch']
    else:cmd+=['run/exp11_gmm_first.sbatch','gmmd.experiments.fixed_diagonal_recovery',*arguments]
    job=int(subprocess.check_output(cmd,cwd=ROOT,text=True).strip().split(';')[0]);record['jobs'][key]=job;record['dependencies'][key]=list(deps)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)
    print(key,job,flush=True);return job


counter=record['jobs']['counterfactual'];last=[]
for rank in [4,16]:
    direct=submit(f'r{rank}_direct',['direct','--rank',str(rank)],[counter])
    native=submit(f'r{rank}_native',['fit','--rank',str(rank),'--arm','native'],[counter])
    composite=submit(f'r{rank}_composite',['fit','--rank',str(rank),'--arm','composite'],[direct])
    validation=submit(f'r{rank}_validation',['evaluate','--rank',str(rank)],[native,composite])
    last.extend([direct,validation])
submit('report',[],last,report=True)
