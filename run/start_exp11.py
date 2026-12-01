"""Submit a bounded dependency chain; persist every accepted job immediately."""
import json
from pathlib import Path
import subprocess
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'
MANIFEST=OUT/'submission.json'


def write(value):
    temp=MANIFEST.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(MANIFEST)


def main():
    if MANIFEST.exists():
        manifest=json.loads(MANIFEST.read_text())
    else:
        manifest=dict(started_utc=datetime.now(timezone.utc).isoformat(),sanity_job=25133282,
            superseded_sanity_jobs=[25132718,25133003],superseded_jobs='Parent submission.json; dependencies cancelled after the unchanged synthetic gates failed. No real teacher data was collected.',jobs={},
            output=str(OUT),preflight='6 independent exact-density, gradient, global-sampling, empirical-initialization, teacher-free target-round-trip and explicit conditional-mean path tests passed.',
            scope='Known-distribution check -> single800:1184 transition collection -> genuine K1/K4 training -> repair validation -> gated single-interval test -> audit. No automatic four-jump deployment.',
            source='gmmd/experiments/gmm_first_training_v2.py')
        write(manifest)
    def submit(label,mode,dependencies,extra=(),cpu=False):
        if label in manifest['jobs']:return manifest['jobs'][label]
        command=['sbatch','--parsable',f'--job-name=gmmd-exp11-{label}',
                 '--dependency=afterok:'+':'.join(str(j) for j in dependencies),'--kill-on-invalid-dep=yes']
        if cpu:
            command+=['--partition=cpu_short','--gres=none','--time=00:30:00','--mem=8G']
        command+=['run/exp11_gmm_first.sbatch','gmmd.experiments.gmm_first_training_v2',mode,*extra]
        if cpu:command+=['--device=cpu']
        job=int(subprocess.check_output(command,cwd=ROOT,text=True).strip().split(';')[0])
        manifest['jobs'][label]=job;write(manifest);print(label,job,flush=True)
        return job
    collection=[submit(f'collect{i}','collect',[manifest['sanity_job']],['--shard',str(i)]) for i in range(4)]
    training=[submit(f'train-k{k}','fit',collection,['--k',str(k)]) for k in (1,4)]
    validation=submit('validate','validate',training)
    test=submit('test','test',[validation])
    submit('finalize','finalize',[test],cpu=True)


if __name__=='__main__':main()
