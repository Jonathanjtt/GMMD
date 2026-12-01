"""Automatically gated rank4/rank16 covariance diagnosis with a frozen mean.

The unlaunched first Exp14 planning protocol remains intact. This batch has its
own frozen protocols, independent per-rank gates, early stopping and reporting.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from gmmd.experiments import frozen_mean_covariance_training as F
from gmmd.experiments import conditional_mean_training as Q
from gmmd.experiments import single_segment_recovery as R
from gmmd.experiments import gmm_first_model_v2 as M
from gmmd.experiments import gmm_first_training_v2 as E
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT, sha
from gmmd.experiments.transition_student import setup

OUT=F.OUT/'batch2'


def expand_covariance(original,rank):
    """Keep learned rank4 columns; seed extra columns small but nonzero."""
    if rank==original.rank:return original
    assert original.k==1 and rank>original.rank
    model=M.Student(1,rank=rank).to(device=original.head.weight.device,dtype=original.head.weight.dtype)
    old=original.state_dict();new=model.state_dict()
    for key,value in old.items():
        if key not in ['head.weight','head.bias']:new[key].copy_(value)
    channels=6+3*original.rank
    new['head.weight'][:channels].copy_(old['head.weight'])
    new['head.bias'][:channels].copy_(old['head.bias'])
    model.load_state_dict(new)
    return model


class CovarianceStudent(F.FrozenMeanCovStudent):
    def __init__(self,device,rank):
        super().__init__(device)
        self.covariance=expand_covariance(self.covariance,rank)


def register():
    parent=json.loads((F.OUT/'protocol.json').read_text())
    assert sha(Q.OUT/'models/proxy/best.pt')==parent['frozen_mean_checkpoint_sha256']
    assert sha(R.SOURCE/'models/k1/best.pt')==parent['covariance_initial_checkpoint_sha256']
    sources={**parent['sources'],str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    assert all(sha(ROOT/rel)==digest for rel,digest in sources.items())
    general=dict(stage='Automated diagnostic batch: empirical fit, unseen-root calibration, covariance rank control, gated images and final report',
        sources=sources,superseded_unlaunched_planning_protocol_sha256=sha(F.OUT/'protocol.json'),
        ranks=[4,16],arms=['native','composite'],mean_checkpoint_sha256=parent['frozen_mean_checkpoint_sha256'],
        max_total_full_updates=48000,minimum_updates_before_early_stop=4000,
        early_stop='Stop a full-data arm after at least4000 updates and3000 updates since last eligible full-validation composite improvement. Keep best checkpoint and every curve; initial checkpoint eligible.',
        rank_initialization='Rank4 retains exact original covariance. Rank16 keeps all original network weights/4 factor columns and adds original-constructor tiny random factor columns; extra covariance is small but not identically zero, so added columns receive gradients. Matched initialization within rank; factor capacity is the cross-rank intervention.',
        decision_order=['Does covariance fit four training roots without changing mean or destroying native likelihood?',
            'Does full-data training improve train and held-out validation calibration, or only training?',
            'Does rank16 improve the matched rank4 outcome?',
            'Do eligible distributions improve conditional and final images against the frozen mean and same-budget teacher?'],
        execution='Two independent rank diagnostics; each passing diagnostic releases two full fits. One failed rank never blocks the other. Validation runs after both fits end for that rank and handles failed/incomplete fits. CPU final report runs after both validations end, even on scheduler failures.',
        limits='Exploratory reused validation; rank comparison cannot alone prove data sufficiency, Gaussian adequacy or optimizer optimality. No test, new transition collection, inference sweep or four-jump launch.')
    OUT.mkdir(exist_ok=True)
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==general
    else:B.atomic_json(path,general)
    for rank in general['ranks']:
        folder=OUT/f'rank{rank}';folder.mkdir(exist_ok=True)
        protocol={**parent,'sources':sources,'rank':rank,'batch_protocol_sha256':sha(path),
            'model':parent['model'].replace('rank4',f'rank{rank}'),
            'train':{**parent['train'],'steps':12000,'min_steps':4000,'patience_updates':3000},
            'evaluation':{**parent['evaluation'],'limits':parent['evaluation']['limits']+f' Covariance rank{rank}; early-stopped maximum12000 updates.'}}
        target=folder/'protocol.json'
        if target.exists():assert json.loads(target.read_text())==protocol
        else:
            B.atomic_json(target,protocol)
            for rel in sources:
                dest=folder/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    return general


def fit(args,protocol,small=False):
    if small:return ORIGINAL_FIT(args,protocol,small=True)
    cfg=protocol['train'];folder=F.OUT/'models'/args.arm;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    assert json.loads((F.OUT/'diagnostic/result.json').read_text())['passed']
    train=R.load_data('train',args.device);val=R.load_data('val',args.device)
    torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed']);model=CovarianceStudent(args.device,args.rank)
    opt=torch.optim.AdamW(model.covariance.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    ph=sha(F.OUT/'protocol.json');best=float('inf');start=0;began=time.perf_counter();best_step=0
    if (folder/'latest.pt').exists():
        packet=torch.load(folder/'latest.pt',map_location=args.device,weights_only=False);assert packet['protocol_sha256']==ph
        model.covariance.load_state_dict(packet['model']);opt.load_state_dict(packet['optimizer'])
        rng.bit_generator.state=packet['rng'];torch.set_rng_state(packet['torch_rng'].cpu())
        if str(args.device).startswith('cuda'):torch.cuda.set_rng_state(packet['cuda_rng'].cpu())
        history=packet['history'];best=packet['best'];best_step=packet['best_step'];start=packet['step']
    else:
        tr=R.metrics(model,train);va=R.metrics(model,val);history=[dict(step=0,train=tr,val=va)];best=va['composite']
        E.atomic_torch(folder/'best.pt',dict(model=model.covariance.state_dict(),step=0,protocol_sha256=ph))
        B.atomic_json(folder/'history.json',history)
    first=history[0]['val'];stop_reason='maximum_updates'
    stopped_early=start>=cfg['min_steps'] and start-best_step>=cfg['patience_updates']
    if stopped_early:stop_reason='validation_plateau'
    for step in range(start,cfg['steps']):
        if stopped_early:break
        model.covariance.train();idx=rng.integers(len(train['seeds']),size=cfg['batch']);br=rng.integers(8,size=cfg['batch'])
        params=model(train['x'][idx],train['t'][idx]);target=train['y'][idx,br]
        loss=R.losses(target,params)['composite'].mean() if args.arm=='composite' else M.nll(target,params).mean()
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.covariance.parameters(),10.);assert torch.isfinite(grad);opt.step()
        if (step+1)%cfg['every']==0:
            tr=R.metrics(model,train);va=R.metrics(model,val)
            assert F.mean_invariant(history[0]['train'],tr) and F.mean_invariant(first,va)
            history.append(dict(step=step+1,train=tr,val=va,seconds=time.perf_counter()-began))
            improved=va['native']<=first['native']+.02 and va['composite']<best
            if improved:best=va['composite'];best_step=step+1
            packet=dict(model=model.covariance.state_dict(),optimizer=opt.state_dict(),step=step+1,protocol_sha256=ph,
                history=history,best=best,best_step=best_step,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
            if str(args.device).startswith('cuda'):packet['cuda_rng']=torch.cuda.get_rng_state()
            E.atomic_torch(folder/'latest.pt',packet)
            if improved:E.atomic_torch(folder/'best.pt',{k:v for k,v in packet.items() if k not in ['optimizer','rng','torch_rng','cuda_rng']})
            B.atomic_json(folder/'history.json',history)
            print('BATCH COV',args.rank,args.arm,step+1,'val NLL/composite/calibration',va['native'],va['composite'],va['calibration_error'],flush=True)
            if step+1>=cfg['min_steps'] and step+1-best_step>=cfg['patience_updates']:
                stopped_early=True;stop_reason='validation_plateau'
    packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False);model.covariance.load_state_dict(packet['model'])
    tr=R.metrics(model,train);va=R.metrics(model,val)
    result=dict(completed=True,arm=args.arm,rank=args.rank,max_steps=cfg['steps'],steps=history[-1]['step'],selected_step=packet['step'],
        stopped_early=stopped_early,stop_reason=stop_reason,train=tr,val=va,initial_train=history[0]['train'],initial_val=first,
        mean_frozen=True,eligible_for_generation=F.eligible(first,va),model_sha256=sha(folder/'best.pt'),protocol_sha256=ph)
    B.atomic_json(folder/'result.json',result);return result


def evaluate(args,protocol):
    complete=[arm for arm in F.ARMS if (F.OUT/f'models/{arm}/result.json').exists()]
    incomplete=[arm for arm in F.ARMS if arm not in complete]
    if not complete:
        B.atomic_json(F.OUT/'result.json',dict(completed=False,status='no_completed_fits',incomplete=incomplete,trained_accelerator=False))
        return
    # The base loader's frozen reference depends on all arms; use only complete
    # fits so a scheduler failure in one control cannot discard another result.
    original_loader=F.load_trained
    def loader(a,label):
        if label=='mean_frozen':
            model,result=Q.load_trained(a,'proxy');result=dict(result)
            result['eligible_for_generation']=any(json.loads((F.OUT/f'models/{arm}/result.json').read_text())['eligible_for_generation'] for arm in complete)
            return model,result
        return original_loader(a,label)
    original_arms=F.ARMS
    F.load_trained=loader;F.ARMS=complete
    try:F.evaluate(args,{**protocol,'train':{**protocol['train'],'arms':complete}})
    finally:F.load_trained=original_loader;F.ARMS=original_arms
    path=F.OUT/'result.json';result=json.loads(path.read_text());result['incomplete_arms']=incomplete;B.atomic_json(path,result)


ORIGINAL_FIT=F.fit


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['register','diagnostic','fit','evaluate'])
    parser.add_argument('--rank',type=int,choices=[4,16],default=4);parser.add_argument('--arm',choices=F.ARMS,default='native');parser.add_argument('--device',default='cuda')
    args=parser.parse_args();register()
    if args.mode=='register':print('Registered automated batch',OUT);return
    args.out=OUT/f'rank{args.rank}';F.OUT=args.out
    protocol=json.loads((args.out/'protocol.json').read_text())
    F.FrozenMeanCovStudent=lambda device:CovarianceStudent(device,args.rank)
    F.fit=fit
    setup(args.device)
    path=args.out/f'execution_{args.mode}_{args.arm if args.mode=="fit" else "all"}.json'
    state=dict(status='running',job=os.getenv('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat());B.atomic_json(path,state)
    try:
        {'diagnostic':F.diagnostic,'fit':fit,'evaluate':evaluate}[args.mode](args,protocol)
        state.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:state.update(status='failed',error=repr(error));raise
    finally:B.atomic_json(path,state)


if __name__=='__main__':main()
