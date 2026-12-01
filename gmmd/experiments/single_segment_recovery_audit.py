"""CPU provenance/completeness audit; never calls teacher or trains a model."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/exp12_single_segment_recovery_2026-11-30/revision2'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def register():
    protocol=dict(stage='CPU integrity/completeness audit only; no teacher,training,test reads or scientific success gate',
        source_sha256=sha(Path(__file__)),training_protocol_sha256=sha(OUT/'protocol.json'))
    path=OUT/'audit_protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:
        write(path,protocol)
        destination=OUT/'audit_source.py';destination.write_bytes(Path(__file__).read_bytes())
    return protocol


def run():
    protocol=register();parent=json.loads((OUT/'protocol.json').read_text())
    for rel,digest in parent['sources'].items():
        assert sha(OUT/'sources'/rel)==digest
        assert sha(ROOT/rel)==digest
    diagnostic_path=OUT/'diagnostic/result.json'
    diagnostic=json.loads(diagnostic_path.read_text()) if diagnostic_path.exists() else None
    if not diagnostic or not diagnostic['passed']:
        packet=dict(completed=True,status='stopped_at_empirical_fit_check',
            reason=diagnostic['reason'] if diagnostic else 'Diagnostic did not finish; inspect execution manifest/logs.',
            protocol_sha256=protocol['training_protocol_sha256'],audit_protocol_sha256=sha(OUT/'audit_protocol.json'),
            trained_accelerator=False)
        write(OUT/'result.json',packet);return
    import torch
    torch.set_num_threads(4)
    summaries={};incomplete=[]
    for label in parent['train']['arms']:
        folder=OUT/'models'/label;path=folder/'result.json'
        if not path.exists():incomplete.append(label);continue
        result=json.loads(path.read_text());history=json.loads((folder/'history.json').read_text())
        assert result['completed'] and result['protocol_sha256']==protocol['training_protocol_sha256']
        assert sha(folder/'best.pt')==result['model_sha256']
        assert [r['step'] for r in history]==list(range(0,parent['train']['steps']+1,parent['train']['every']))
        selected=min(history,key=lambda r:r['val']['composite'])
        assert selected['step']==result['selected_step']
        for split in ['train','val']:
            assert [r['seed'] for r in result[split]['roots']]==parent['splits'][split]
            for key,value in selected[split].items():
                if isinstance(value,(int,float)):
                    assert math.isclose(result[split][key],value,rel_tol=1e-6,abs_tol=1e-8),(label,split,key)
        packet=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        assert packet['step']==result['selected_step'] and packet['protocol_sha256']==protocol['training_protocol_sha256']
        for key in ['native','composite','excess_mean_mse','calibration_error']:
            assert torch.isfinite(torch.tensor(result['val'][key]))
        summaries[label]={key:result[key] for key in ['selected_step','steps','eligible_for_generation','model_sha256']}
        summaries[label]['val']={k:v for k,v in result['val'].items() if k!='roots'}
    validation_path=OUT/'validation/result.json'
    validation=json.loads(validation_path.read_text()) if validation_path.exists() else None
    if validation:assert validation['protocol_sha256']==protocol['training_protocol_sha256'] and validation['completed']
    status='validation_complete_needs_image_review' if validation and validation.get('generated') else 'stopped_at_validation_metric_gate' if validation else 'incomplete_training_or_validation'
    write(OUT/'audit.json',dict(passed=not incomplete and validation is not None,
        source_copies_verified=True,selected_checkpoints_and_full_curves_verified=not incomplete,
        incomplete_arms=incomplete,protocol_sha256=protocol['training_protocol_sha256'],
        audit_protocol_sha256=sha(OUT/'audit_protocol.json'),finished_utc=datetime.now(timezone.utc).isoformat(),
        limits='Integrity audit is not a quality/acceleration success claim. All data hashes verified during each fit; no new teacher/test computation here.'))
    write(OUT/'result.json',dict(completed=not incomplete and validation is not None,status=status,
        models=summaries,validation=validation,trained_accelerator=False,
        next_step='Inspect all conditional and final validation images and compare quality/diversity against the cached same-budget teacher. Do not launch four jumps from scalar loss alone.',
        protocol_sha256=protocol['training_protocol_sha256']))
    print('AUDIT',status,'incomplete',incomplete,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','run'])
    args=p.parse_args()
    if args.mode=='register':register();print('Registered CPU audit')
    else:run()
