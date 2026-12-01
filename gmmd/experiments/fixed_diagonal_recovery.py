"""Exp15: freeze mean/diagonal noise and learn only covariance factor maps.

Cached frozen predictions remove two unnecessary network passes per training
update. Generation still executes the same three networks; no latency claim.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF

from gmmd.experiments import covariance_tradeoff_audit as A
from gmmd.experiments import batched_covariance_training as C
from gmmd.experiments import conditional_mean_training as Q
from gmmd.experiments import frozen_mean_covariance_training as G
from gmmd.experiments import single_segment_recovery as R
from gmmd.experiments import gmm_first_model_v2 as M
from gmmd.experiments import gmm_first_training_v2 as E
from gmmd.experiments import latent_bank as B
from gmmd.experiments.multiscale_transition import pool_parameters
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_student import setup

OUT=A.OUT
ARMS=('native','composite')


class FactorOnlyStudent(nn.Module):
    def __init__(self,device,rank,reference=None,covariance=None):
        super().__init__()
        self.reference=reference if reference is not None else Q.load_trained(SimpleNamespace(device=device),'proxy')[0]
        self.reference.eval().requires_grad_(False)
        self.covariance=covariance if covariance is not None else C.expand_covariance(R.initial_model(1,device),rank)

    def parameters_with_fixed(self,x,t,mean,diagonal):
        logw,_,_,u=self.covariance(x,t)
        assert logw.shape[1]==1
        return torch.zeros_like(logw),mean.detach(),diagonal.detach(),u

    def forward(self,x,t):
        with torch.no_grad():
            self.reference.eval();_,mu,d,_=self.reference(x,t)
        return self.parameters_with_fixed(x,t,mu,d)


@torch.no_grad()
def cache_fixed(model,data):
    """Each frozen prediction is computed once with the evaluation batch shape."""
    means=[];diagonals=[]
    for i in range(len(data['seeds'])):
        _,mu,d,_=model.reference(data['x'][i:i+1],data['t'][i:i+1])
        means.append(mu);diagonals.append(d)
    data['fixed_mean']=torch.cat(means).detach();data['fixed_diagonal']=torch.cat(diagonals).detach()
    return data


def root_metrics(params,target,seed):
    scores=R.losses(target,params)
    mean,marginal=M.physical_moments(params);empirical=target.var(0,unbiased=True)
    mse=(mean[0]-target.mean(0)).square().mean();floor=empirical.mean()/len(target)
    row=dict(seed=seed,**{k:float(v.mean()) for k,v in scores.items()},mean_mse=float(mse),
        mean_noise_floor=float(floor),excess_mean_mse=float(mse-floor),weights=params[0].exp()[0].cpu().tolist(),
        mean_diagonal_variance=float(params[2].mean()),mean_marginal_variance=float(marginal.mean()))
    errors=[]
    for p in [16,64,256]:
        pooled=pool_parameters(params,p);mu,v=M.physical_moments(pooled)
        y=TF.avg_pool2d(target.reshape(-1,3,256,256),p).flatten(1)
        actual=y.var(0,unbiased=True).mean();predicted=v.mean();ratio=predicted/actual
        row.update({f'p{p}_mean_mse':float((mu[0]-y.mean(0)).square().mean()),
            f'p{p}_mean_noise_floor':float(actual/len(y)),f'p{p}_variance_ratio':float(ratio)})
        errors.append(float(ratio.log().abs()))
    row['calibration_error']=float(np.mean(errors));return row


@torch.no_grad()
def metrics(data,parameters):
    rows=[root_metrics(parameters(i),data['y'][i],seed) for i,seed in enumerate(data['seeds'])]
    keys=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and k!='seed']
    return {**{k:float(np.mean([r[k] for r in rows])) for k in keys},'roots':rows}


@torch.no_grad()
def model_metrics(model,data):
    model.eval()
    return metrics(data,lambda i:model.parameters_with_fixed(data['x'][i:i+1],data['t'][i:i+1],
        data['fixed_mean'][i:i+1],data['fixed_diagonal'][i:i+1]))


def invariants(first,last):
    return G.mean_invariant(first,last) and np.isclose(first['mean_diagonal_variance'],last['mean_diagonal_variance'],rtol=1e-7,atol=1e-9)


def eligible(first,last):
    return bool(invariants(first,last) and G.eligible(first,last))


def register():
    parent=json.loads((C.OUT/'rank4/protocol.json').read_text())
    audit=json.loads((OUT/'counterfactual/protocol.json').read_text())
    sources={**parent['sources'],**audit['sources'],str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    assert all(sha(ROOT/rel)==digest for rel,digest in sources.items())
    assert sha(Q.OUT/'models/proxy/best.pt')==parent['frozen_mean_checkpoint_sha256']
    assert sha(R.SOURCE/'models/k1/best.pt')==parent['covariance_initial_checkpoint_sha256']
    protocol=dict(stage='Fixed Exp13 mean AND fixed original diagonal noise; factor-only learning, rank4/16 and native/composite controls',
        sources=sources,mean_checkpoint_sha256=parent['frozen_mean_checkpoint_sha256'],
        covariance_initial_checkpoint_sha256=parent['covariance_initial_checkpoint_sha256'],
        predecessor_protocol_sha256=sha(C.OUT/'protocol.json'),counterfactual_protocol_sha256=sha(OUT/'counterfactual/protocol.json'),
        splits=parent['splits'],collection_manifests=parent['collection_manifests'],ranks=[4,16],
        direct=dict(roots=parent['splits']['train'][:4],steps=2000,every=500,lr=.002,batch=4,seed=20261130,
            objective='Unamortized factor-only native+mean exact pooled NLL at4/16/64/256, original fixed mean and diagonal. All8 endpoints/root reused for empirical optimization; no independent branch/generalization claim.',
            purpose='Compare per-root free factor optimization with network factors in the same covariance family. Direct success only establishes empirical feasibility, not a usable conditional predictor.'),
        train=dict(arms=list(ARMS),steps=12000,every=1000,batch=4,lr=.0002,weight_decay=.0001,seed=20261130,
            min_steps=4000,patience_updates=3000,
            objective='Native NLL/D control vs native NLL/D+mean exact pooled NLL/D at4/16/64/256. Only low-rank factor outputs enter the trainable distribution; original diagonal output and selected mean are frozen.',
            selection='Minimum full64-root validation composite with native NLL<=initial+0.02, initialization eligible. Full256 train and64 validation roots/all8 endpoints evaluated every1000 updates.',
            execution='Bounded full-data fits are independent experiments and run after the counterfactual finishes even if its explanation is negative. Direct-fit diagnostics do NOT gate these independent full fits. Failed numerical execution is recorded, not interpreted as a scientific pass.',
            cache='Frozen mean and diagonal precomputed once per cached root in-memory, same singleton evaluation shape. Each update needs one trainable network forward instead of three. Inference still needs three networks.'),
        evaluation={**parent['evaluation'],'gate':'Native validation NLL<=initial+0.02; composite gain>=0.01; pooled calibration error improves>=15%; mean and diagonal invariant. Only passing arms receive generation.',
            'limits':'16 repeatedly exposed validation roots, no test. Mean imperfect; diagonal noise deliberately fixed, total marginal variance may change through factors. Three student forwards and1616 teacher calls; no compressed acceleration claim.'},
        baseline_protocol_sha256=parent['baseline_protocol_sha256'],baseline_groups=parent['baseline_groups'],
        no_new_transition_collection=True,no_test=True,no_four_jump=True,
        rationale='Exp14 composite trades native likelihood for spatial calibration on4 roots. Counterfactual diagonal restoration tests attribution; fixing diagonal removes that adaptation path without changing targets, score weights or native coordinates.')
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Frozen Exp15 source/settings changed'
    else:
        B.atomic_json(path,protocol)
        for rel in sources:
            dest=OUT/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    return protocol


def parameter_packet(model,ph,step,history,best,**extra):
    return dict(model=model.covariance.state_dict(),protocol_sha256=ph,step=step,history=history,best=best,**extra)


def fit(args,protocol):
    cfg=protocol['train'];folder=OUT/f'rank{args.rank}/models/{args.arm}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed']);model=FactorOnlyStudent(args.device,args.rank)
    train=cache_fixed(model,R.load_data('train',args.device));val=cache_fixed(model,R.load_data('val',args.device))
    opt=torch.optim.AdamW(model.covariance.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    ph=sha(OUT/'protocol.json');start=0;best_step=0;began=time.perf_counter()
    if (folder/'latest.pt').exists():
        packet=torch.load(folder/'latest.pt',map_location=args.device,weights_only=False);assert packet['protocol_sha256']==ph
        model.covariance.load_state_dict(packet['model']);opt.load_state_dict(packet['optimizer']);rng.bit_generator.state=packet['rng']
        torch.set_rng_state(packet['torch_rng'].cpu())
        if str(args.device).startswith('cuda'):torch.cuda.set_rng_state(packet['cuda_rng'].cpu())
        history=packet['history'];best=packet['best'];best_step=packet['best_step'];start=packet['step']
    else:
        tr=model_metrics(model,train);va=model_metrics(model,val);history=[dict(step=0,train=tr,val=va)];best=va['composite']
        E.atomic_torch(folder/'best.pt',parameter_packet(model,ph,0,history,best));B.atomic_json(folder/'history.json',history)
    first=history[0]['val'];stopped=start>=cfg['min_steps'] and start-best_step>=cfg['patience_updates']
    for step in range(start,cfg['steps']):
        if stopped:break
        model.covariance.train();idx=rng.integers(len(train['seeds']),size=cfg['batch']);branch=rng.integers(8,size=cfg['batch'])
        params=model.parameters_with_fixed(train['x'][idx],train['t'][idx],train['fixed_mean'][idx],train['fixed_diagonal'][idx])
        target=train['y'][idx,branch]
        loss=R.losses(target,params)['composite'].mean() if args.arm=='composite' else M.nll(target,params).mean()
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.covariance.parameters(),10.);assert torch.isfinite(grad);opt.step()
        if (step+1)%cfg['every']==0:
            tr=model_metrics(model,train);va=model_metrics(model,val)
            assert invariants(history[0]['train'],tr) and invariants(first,va),'Frozen predictions changed'
            history.append(dict(step=step+1,train=tr,val=va,seconds=time.perf_counter()-began))
            improved=va['native']<=first['native']+.02 and va['composite']<best
            if improved:best=va['composite'];best_step=step+1
            packet=parameter_packet(model,ph,step+1,history,best,optimizer=opt.state_dict(),rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),best_step=best_step)
            if str(args.device).startswith('cuda'):packet['cuda_rng']=torch.cuda.get_rng_state()
            E.atomic_torch(folder/'latest.pt',packet)
            if improved:E.atomic_torch(folder/'best.pt',{k:v for k,v in packet.items() if k not in ['optimizer','rng','torch_rng','cuda_rng']})
            B.atomic_json(folder/'history.json',history)
            print('FIXED DIAGONAL',args.rank,args.arm,step+1,'val native/composite/calibration',va['native'],va['composite'],va['calibration_error'],flush=True)
            stopped=step+1>=cfg['min_steps'] and step+1-best_step>=cfg['patience_updates']
    packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False);model.covariance.load_state_dict(packet['model'])
    tr=model_metrics(model,train);va=model_metrics(model,val)
    B.atomic_json(folder/'result.json',dict(completed=True,rank=args.rank,arm=args.arm,steps=history[-1]['step'],max_steps=cfg['steps'],
        selected_step=packet['step'],stop_reason='validation_plateau' if stopped else 'maximum_updates',
        train=tr,val=va,initial_train=history[0]['train'],initial_val=first,
        eligible_for_generation=eligible(first,va),mean_frozen=True,diagonal_frozen=True,
        model_sha256=sha(folder/'best.pt'),protocol_sha256=ph))


def direct(args,protocol):
    cfg=protocol['direct'];folder=OUT/f'rank{args.rank}/direct';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed']);model=FactorOnlyStudent(args.device,args.rank)
    data=cache_fixed(model,R.load_data('train',args.device,cfg['roots']))
    with torch.no_grad():
        initial=torch.cat([model.covariance(data['x'][i:i+1],data['t'][i:i+1])[3] for i in range(len(data['seeds']))])
    factors=nn.Parameter(initial.clone());opt=torch.optim.Adam([factors],lr=cfg['lr'])
    def params(i):
        return factors.new_zeros(1,1),data['fixed_mean'][i:i+1],data['fixed_diagonal'][i:i+1],factors[i:i+1]
    ph=sha(OUT/'protocol.json');history=[];start=0;best_step=0;began=time.perf_counter()
    if (folder/'latest.pt').exists():
        packet=torch.load(folder/'latest.pt',map_location=args.device,weights_only=False);assert packet['protocol_sha256']==ph
        with torch.no_grad():factors.copy_(packet['factors'])
        opt.load_state_dict(packet['optimizer']);rng.bit_generator.state=packet['rng'];history=packet['history'];best=packet['best'];start=packet['step']
    else:
        first=metrics(data,params);history=[dict(step=0,train=first)];best=first['composite']
        E.atomic_torch(folder/'best.pt',dict(factors=factors.detach(),step=0,protocol_sha256=ph))
    first=history[0]['train']
    for step in range(start,cfg['steps']):
        idx=rng.integers(len(data['seeds']),size=cfg['batch']);branch=rng.integers(8,size=cfg['batch'])
        pp=(factors.new_zeros(len(idx),1),data['fixed_mean'][idx],data['fixed_diagonal'][idx],factors[idx])
        loss=R.losses(data['y'][idx,branch],pp)['composite'].mean();assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_([factors],10.);assert torch.isfinite(grad);opt.step()
        if (step+1)%cfg['every']==0:
            result=metrics(data,params);assert invariants(first,result)
            history.append(dict(step=step+1,train=result,seconds=time.perf_counter()-began))
            if result['native']<=first['native']+.02 and result['composite']<best:
                best=result['composite'];best_step=step+1
                E.atomic_torch(folder/'best.pt',dict(factors=factors.detach(),step=step+1,protocol_sha256=ph))
            E.atomic_torch(folder/'latest.pt',dict(factors=factors.detach(),step=step+1,history=history,best=best,
                optimizer=opt.state_dict(),rng=rng.bit_generator.state,protocol_sha256=ph))
            B.atomic_json(folder/'history.json',history)
            print('DIRECT FACTORS',args.rank,step+1,'native/composite/calibration',result['native'],result['composite'],result['calibration_error'],flush=True)
    packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False)
    with torch.no_grad():factors.copy_(packet['factors'])
    result=metrics(data,params)
    B.atomic_json(folder/'result.json',dict(completed=True,rank=args.rank,steps=cfg['steps'],selected_step=packet['step'],initial_train=first,
        train=result,latest_train=history[-1]['train'],empirical_gate_passed=eligible(first,result),
        protocol_sha256=ph,model_sha256=sha(folder/'best.pt'),
        limits=cfg['purpose']+' Direct factors are never used as an inference accelerator or for validation images.'))


def load_trained(args,label):
    folder=OUT/f'rank{args.rank}'
    if label=='mean_frozen':
        results=[json.loads((folder/f'models/{arm}/result.json').read_text()) for arm in ARMS if (folder/f'models/{arm}/result.json').exists()]
        model,result=Q.load_trained(args,'proxy');result=dict(result)
        result['eligible_for_generation']=any(r['eligible_for_generation'] for r in results)
        return model,result
    path=folder/f'models/{label}';result=json.loads((path/'result.json').read_text())
    assert sha(path/'best.pt')==result['model_sha256']
    packet=torch.load(path/'best.pt',map_location=args.device,weights_only=False);assert packet['protocol_sha256']==sha(OUT/'protocol.json')
    model=FactorOnlyStudent(args.device,args.rank).eval();model.covariance.load_state_dict(packet['model']);model.requires_grad_(False)
    return model,result


def evaluate(args,protocol):
    folder=OUT/f'rank{args.rank}';folder.mkdir(exist_ok=True);args.out=folder
    # Shared protocol bytes are copied exactly because the unchanged engine
    # hashes args.out/protocol.json into every artifact.
    target=folder/'protocol.json'
    if target.exists():assert target.read_bytes()==(OUT/'protocol.json').read_bytes()
    else:target.write_bytes((OUT/'protocol.json').read_bytes())
    complete=[a for a in ARMS if (folder/f'models/{a}/result.json').exists()]
    if not complete:
        B.atomic_json(folder/'result.json',dict(completed=False,status='no_completed_fits',trained_accelerator=False));return
    loader=R.load_trained
    try:
        R.load_trained=load_trained
        R.evaluate(args,{**protocol,'train':{**protocol['train'],'arms':['mean_frozen',*complete]}})
    finally:R.load_trained=loader
    validation=json.loads((folder/'validation/result.json').read_text())
    ep=folder/'validation/eligibility.json';entry=json.loads(ep.read_text());entry['gate']=protocol['evaluation']['gate'];B.atomic_json(ep,entry)
    for rel,digest in protocol['sources'].items():assert sha(ROOT/rel)==digest and sha(OUT/'sources'/rel)==digest
    B.atomic_json(folder/'result.json',dict(completed=True,status='validation_complete_needs_review' if validation.get('generated') else 'stopped_at_generation_gate',
        validation=validation,incomplete_arms=[a for a in ARMS if a not in complete],mean_frozen=True,diagonal_frozen=True,
        protocol_sha256=sha(OUT/'protocol.json'),trained_accelerator=False,limits=protocol['evaluation']['limits']))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['register','direct','fit','evaluate'])
    parser.add_argument('--rank',type=int,choices=[4,16],default=4);parser.add_argument('--arm',choices=ARMS,default='native');parser.add_argument('--device',default='cuda')
    args=parser.parse_args();protocol=register()
    if args.mode=='register':print('Registered fixed-diagonal recovery',OUT);return
    setup(args.device);folder=OUT/f'rank{args.rank}';folder.mkdir(exist_ok=True)
    path=folder/f'execution_{args.mode}_{args.arm if args.mode=="fit" else "all"}.json'
    state=dict(status='running',job=os.getenv('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat());B.atomic_json(path,state)
    try:
        {'direct':direct,'fit':fit,'evaluate':evaluate}[args.mode](args,protocol)
        state.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:state.update(status='failed',error=repr(error));raise
    finally:B.atomic_json(path,state)


if __name__=='__main__':main()
