"""Bounded covariance learning with the selected Exp13 mean held exactly fixed."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from gmmd.experiments import conditional_mean_training as Q
from gmmd.experiments import single_segment_recovery as R
from gmmd.experiments import gmm_first_training_v2 as E
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT, sha
from gmmd.experiments.transition_student import setup

OUT = ROOT / 'outputs/exp14_frozen_mean_covariance_2026-11-30'
ARMS = ['native', 'composite']


class FrozenMeanCovStudent(nn.Module):
    def __init__(self, device, fixed_mean=None, covariance=None):
        super().__init__()
        self.fixed_mean = fixed_mean if fixed_mean is not None else Q.load_trained(SimpleNamespace(device=device), 'proxy')[0]
        self.fixed_mean.eval().requires_grad_(False)
        self.covariance = covariance if covariance is not None else R.initial_model(1, device)

    def forward(self, x, t):
        with torch.no_grad():
            self.fixed_mean.eval()
            mean = self.fixed_mean(x, t)[1]
        logw, _, variance, factors = self.covariance(x, t)
        assert logw.shape[1] == 1
        return torch.zeros_like(logw), mean, variance, factors


def register():
    parent = json.loads((Q.OUT / 'protocol.json').read_text())
    selected = json.loads((Q.OUT / 'models/proxy/result.json').read_text())
    assert selected['completed'] and selected['eligible_for_generation']
    sources = {**parent['sources'], str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))}
    assert all(sha(ROOT / rel) == digest for rel, digest in sources.items())
    protocol = dict(stage='Frozen selected Exp13 mean; paired covariance-only native/composite likelihood control',
        sources=sources, parent_protocol_sha256=sha(Q.OUT / 'protocol.json'),
        frozen_mean_checkpoint_sha256=sha(Q.OUT / 'models/proxy/best.pt'),
        frozen_mean_selected_step=selected['selected_step'],
        covariance_initial_checkpoint_sha256=parent['covariance_model_sha256'],
        splits=parent['splits'], branches=8,
        collection_manifests={f'collect_trainval_shard{i}_complete.json': sha(R.SOURCE/f'collect_trainval_shard{i}_complete.json') for i in range(4)},
        model='K1 coherent full RGB Gaussian, native diagonal plus rank4 covariance unchanged. Mean is exactly the selected projected Exp13 mean. Covariance network starts from original Exp11 K1. Only its covariance outputs are used; no weight or mean output enters the predictive distribution.',
        diagnostic=dict(roots=E.SPLITS['train'][:4],steps=1200,every=400,
            gate='Composite covariance-only fit must reduce training pooled absolute log-variance error by25%, improve composite score by0.01, preserve native NLL within0.02 and preserve mean MSE. This is empirical optimization only, not unseen-root evidence.'),
        train=dict(arms=ARMS,steps=6000,every=1000,batch=4,lr=.0002,weight_decay=.0001,seed=20261130,
            objective='Control=native NLL/D. Alternative=native NLL/D+mean exact pooled marginal NLL/D at4,16,64,256. Same fixed mean, covariance init, data, optimizer, branch/root sequence and budget; no objective-weight sweep.',
            selection='Minimum full64-root validation composite score among checkpoints with native NLL no worse than initialization+0.02; initialization eligible. All256 train/all64 val roots and all8 targets measured each interval.'),
        evaluation=dict(seeds=parent['evaluation']['seeds'],draws=8,
            gate='Selected full-validation native NLL within0.02; composite improvement>=0.01; pooled covariance log-ratio error reduction>=15%; frozen mean invariant. Only an efficiency screen, not a success claim.',
            limits='Repeatedly exposed validation, no new test. Three small student forwards for trained covariance models, one full RGB Gaussian draw,1616 teacher calls. Mean is still imperfect and rank4/data adequacy unresolved. No compressed accelerator claim.'),
        baseline_protocol_sha256=parent['baseline_protocol_sha256'],baseline_groups=parent['baseline_groups'],
        no_new_transition_collection=True,no_test=True,no_four_jump=True)
    OUT.mkdir(exist_ok=True)
    path=OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==protocol, 'Frozen Exp14 design changed'
    else:
        B.atomic_json(path,protocol)
        for rel in sources:
            dest=OUT/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    return protocol


def mean_invariant(first, last):
    keys=['mean_mse','excess_mean_mse','p16_mean_mse','p64_mean_mse','p256_mean_mse']
    return all(np.isclose(first[k],last[k],rtol=1e-6,atol=1e-8) for k in keys)


def eligible(first,last,reduction=.15):
    return bool(mean_invariant(first,last) and last['native']<=first['native']+.02
        and last['composite']<=first['composite']-.01
        and last['calibration_error']<=(1-reduction)*first['calibration_error'])


def fit(args,protocol,small=False):
    cfg=protocol['diagnostic'] if small else protocol['train'];train_cfg=protocol['train']
    folder=OUT/('diagnostic' if small else 'models')/args.arm;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    if not small:assert json.loads((OUT/'diagnostic/result.json').read_text())['passed']
    train=R.load_data('train',args.device,cfg['roots'] if small else None)
    val=train if small else R.load_data('val',args.device)
    torch.manual_seed(train_cfg['seed']);rng=np.random.default_rng(train_cfg['seed'])
    model=FrozenMeanCovStudent(args.device)
    opt=torch.optim.AdamW(model.covariance.parameters(),lr=train_cfg['lr'],weight_decay=train_cfg['weight_decay'])
    ph=sha(OUT/'protocol.json');history=[];best=float('inf');start=0;began=time.perf_counter()
    if (folder/'latest.pt').exists():
        packet=torch.load(folder/'latest.pt',map_location=args.device,weights_only=False)
        assert packet['protocol_sha256']==ph
        model.covariance.load_state_dict(packet['model']);opt.load_state_dict(packet['optimizer'])
        rng.bit_generator.state=packet['rng'];torch.set_rng_state(packet['torch_rng'].cpu())
        if str(args.device).startswith('cuda'):torch.cuda.set_rng_state(packet['cuda_rng'].cpu())
        history=packet['history'];best=packet['best'];start=packet['step']
    else:
        tr=R.metrics(model,train);va=R.metrics(model,val);history=[dict(step=0,train=tr,val=va)];best=va['composite']
        E.atomic_torch(folder/'best.pt',dict(model=model.covariance.state_dict(),step=0,protocol_sha256=ph))
        B.atomic_json(folder/'history.json',history)
    first=history[0]['val']
    for step in range(start,cfg['steps']):
        model.covariance.train();idx=rng.integers(len(train['seeds']),size=train_cfg['batch']);br=rng.integers(8,size=train_cfg['batch'])
        params=model(train['x'][idx],train['t'][idx]);target=train['y'][idx,br]
        loss=R.losses(target,params)[args.arm].mean() if args.arm=='composite' else R.M.nll(target,params).mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.covariance.parameters(),10.);assert torch.isfinite(grad);opt.step()
        if (step+1)%cfg['every']==0:
            tr=R.metrics(model,train);va=R.metrics(model,val)
            assert mean_invariant(history[0]['train'],tr) and mean_invariant(first,va),'Frozen mean changed'
            history.append(dict(step=step+1,train=tr,val=va,seconds=time.perf_counter()-began))
            improved=va['native']<=first['native']+.02 and va['composite']<best
            if improved:best=va['composite']
            packet=dict(model=model.covariance.state_dict(),optimizer=opt.state_dict(),step=step+1,protocol_sha256=ph,
                history=history,best=best,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
            if str(args.device).startswith('cuda'):packet['cuda_rng']=torch.cuda.get_rng_state()
            E.atomic_torch(folder/'latest.pt',packet)
            if improved:E.atomic_torch(folder/'best.pt',{k:v for k,v in packet.items() if k not in ['optimizer','rng','torch_rng','cuda_rng']})
            B.atomic_json(folder/'history.json',history)
            print('FROZEN MEAN COV',args.arm,step+1,'val native/composite/calibration',va['native'],va['composite'],va['calibration_error'],flush=True)
    packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False);model.covariance.load_state_dict(packet['model'])
    tr=R.metrics(model,train);va=R.metrics(model,val)
    result=dict(completed=True,arm=args.arm,steps=cfg['steps'],selected_step=packet['step'],train=tr,val=va,
        initial_train=history[0]['train'],initial_val=first,mean_frozen=True,
        eligible_for_generation=eligible(first,va),model_sha256=sha(folder/'best.pt'),protocol_sha256=ph)
    B.atomic_json(folder/'result.json',result);return result


def diagnostic(args,protocol):
    results={}
    for arm in ARMS:
        args.arm=arm;results[arm]=fit(args,protocol,small=True)
    alt=results['composite'];passed=eligible(alt['initial_train'],alt['train'],.25)
    result=dict(completed=True,passed=passed,results=results,protocol_sha256=sha(OUT/'protocol.json'),
        reason='Empirical covariance-only fitting passed; full-data paired fits released.' if passed else 'Empirical frozen-mean covariance fit failed registered gate; retain negative result, full fits and generation stop.',
        limits='Four training roots only; does not prove enough data, covariance capacity or unseen-root learning.')
    B.atomic_json(OUT/'diagnostic/result.json',result)
    print('COVARIANCE EMPIRICAL GATE',passed,flush=True)
    if not passed:raise RuntimeError(result['reason'])


def load_trained(args,label):
    if label=='mean_frozen':
        results=[json.loads((OUT/'models'/a/'result.json').read_text()) for a in ARMS]
        model,result=Q.load_trained(args,'proxy');result=dict(result)
        result['eligible_for_generation']=any(r['eligible_for_generation'] for r in results)
        return model,result
    folder=OUT/'models'/label;result=json.loads((folder/'result.json').read_text())
    assert sha(folder/'best.pt')==result['model_sha256']
    packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False)
    assert packet['protocol_sha256']==sha(OUT/'protocol.json')
    model=FrozenMeanCovStudent(args.device).eval();model.covariance.load_state_dict(packet['model']);model.requires_grad_(False)
    return model,result


def evaluate(args,protocol):
    loader=R.load_trained
    evaluation_protocol={**protocol,'train':{**protocol['train'],'arms':['mean_frozen',*ARMS]}}
    try:
        R.load_trained=load_trained;R.evaluate(args,evaluation_protocol)
    finally:
        R.load_trained=loader
    for rel,digest in protocol['sources'].items():assert sha(ROOT/rel)==digest and sha(OUT/'sources'/rel)==digest
    validation=json.loads((OUT/'validation/result.json').read_text())
    path=OUT/'validation/eligibility.json';packet=json.loads(path.read_text());packet['gate']=protocol['evaluation']['gate'];B.atomic_json(path,packet)
    B.atomic_json(OUT/'result.json',dict(completed=True,status='covariance_validation_complete_needs_review' if validation.get('generated') else 'stopped_at_covariance_gate',
        protocol_sha256=sha(OUT/'protocol.json'),validation=validation,mean_frozen=True,trained_accelerator=False,limits=protocol['evaluation']['limits']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['register','diagnostic','fit','evaluate'])
    parser.add_argument('--device',default='cuda');parser.add_argument('--arm',choices=ARMS,default='native')
    args=parser.parse_args();args.out=OUT;protocol=register()
    if args.mode=='register':print('Registered',OUT);return
    setup(args.device)
    path=OUT/f'execution_{args.mode}_{args.arm if args.mode=="fit" else "all"}.json'
    state=dict(status='running',job=os.getenv('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat());B.atomic_json(path,state)
    try:
        {'diagnostic':diagnostic,'fit':fit,'evaluate':evaluate}[args.mode](args,protocol)
        state.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:state.update(status='failed',error=repr(error));raise
    finally:B.atomic_json(path,state)


if __name__=='__main__':main()
