"""Submit one bounded Exp16 batch: <=4 simultaneous GPU jobs, idempotent IDs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/exp16_data_budget_confirmation_2026-12-01'


def main():
    protocol = json.loads((OUT/'protocol.json').read_text())
    assert len(protocol['neural_arms']) == 8 and len(protocol['seeds']) == 16
    path = OUT/'submission.json'
    record = json.loads(path.read_text()) if path.exists() else dict(
        submitted_utc=datetime.now(timezone.utc).isoformat(), jobs={}, dependencies={},
        scope='4 workers:16 fresh roots x128 branches,96 fitted distributions+48 exact '
              'moment controls,8 fixed neural budget fits; then4 independent-root '
              'evaluation workers and1 CPU report. No automatic next round.',
        maximum_concurrent_gpus=4, gpu_walltime_caps=dict(worker_hours=4, evaluation_hours=2),
        preflight='Targeted density,gradient,full-moment,sampling,data-isolation,root-paired '
                  'MMD and known-mixture recoverability tests; results in preflight.json.')

    def submit(name, mode, shard=0, dependencies=(), cpu=False):
        if name in record['jobs']:
            return record['jobs'][name]
        limit = ('00:30:00' if cpu else ('00:10:00' if mode == 'preflight' else
                 ('04:00:00' if mode == 'worker' else '02:00:00')))
        command = ['sbatch', '--parsable', '--job-name=gmmd-exp16-'+name, '--time='+limit]
        if dependencies:
            command += ['--dependency='+('afterany:' if cpu else 'afterok:')+
                        ':'.join(map(str, dependencies)), '--kill-on-invalid-dep=yes']
        if cpu:
            command += ['--partition=cpu_short', '--gres=none', '--mem=16G']
        command += ['run/exp11_gmm_first.sbatch', 'gmmd.experiments.data_budget_confirmation',
                    mode, '--shard', str(shard)]
        job = int(subprocess.check_output(command, cwd=ROOT, text=True).strip().split(';')[0])
        record['jobs'][name] = job; record['dependencies'][name] = list(dependencies)
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(record, indent=2)+'\n'); tmp.replace(path)
        print(name, job, flush=True)
        return job

    preflight = submit('gpu_preflight', 'preflight')
    workers = [submit(f'worker{i}', 'worker', i, [preflight]) for i in range(4)]
    evaluations = [submit(f'evaluate{i}', 'evaluate', i, workers) for i in range(4)]
    submit('report', 'report', dependencies=[preflight]+workers+evaluations, cpu=True)


if __name__ == '__main__':
    main()
