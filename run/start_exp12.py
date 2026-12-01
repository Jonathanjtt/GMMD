"""Submit the bounded diagnostic -> paired training -> validation chain."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp12_single_segment_recovery_2026-11-30/revision2'
PATH=OUT/'submission.json'


def write(value):
    temp=PATH.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(PATH)


def main():
    if PATH.exists():manifest=json.loads(PATH.read_text())
    else:
        manifest=dict(started_utc=datetime.now(timezone.utc).isoformat(),jobs={},
            preflight='Eight exact-density/gradient/global-sampling/initialization/conditioning, projected-covariance/composite-gradient and conditional-artifact preservation tests pass.',
            stages={'diagnostic':'4 fixed TRAIN roots, original8 targets; empirical fitting only, no teacher calls.',
                    'train':'4 matched arms: native/composite exact likelihood objectives xK1/K4; original256 train and64 validation roots; no collection or test.',
                    'validation':'Only arms passing preregistered metric gate generate; conditional8 draws/root and final images on16 existing validation roots; reuse cached native and reasonable same-budget teacher.'},
            scope='Single800:1184 GMM jump +16 teacher updates +800 teacher final suffix. No four-jump training and no new test access.',
            source='gmmd/experiments/single_segment_recovery.py')
        write(manifest)
    def submit(label,mode,dependencies=(),extra=(),limit='01:00:00',cpu=False,dependency_kind='afterok',module='gmmd.experiments.single_segment_recovery'):
        if label in manifest['jobs']:return manifest['jobs'][label]
        command=['sbatch','--parsable',f'--job-name=gmmd-exp12-{label}',f'--time={limit}']
        if dependencies:command+=[f'--dependency={dependency_kind}:'+':'.join(map(str,dependencies)),'--kill-on-invalid-dep=yes']
        if cpu:command+=['--partition=cpu_short','--gres=none','--mem=8G']
        command+=['run/exp11_gmm_first.sbatch',module,mode,*extra]
        job=int(subprocess.check_output(command,cwd=ROOT,text=True).strip().split(';')[0])
        manifest['jobs'][label]=job;write(manifest);print(label,job,flush=True);return job
    diagnostic=submit('diagnostic','diagnostic',limit='00:30:00')
    fits=[submit(f'{objective}-k{k}','train',[diagnostic],['--objective',objective,'--k',str(k)])
          for k in (1,4) for objective in ['native','composite']]
    validation=submit('validation','evaluate',fits,limit='02:00:00')
    submit('audit','run',[validation],limit='00:15:00',cpu=True,dependency_kind='afterany',module='gmmd.experiments.single_segment_recovery_audit')


if __name__=='__main__':main()
