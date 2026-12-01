"""Matched low-frequency mean learning: measured endpoints vs projected proxy.

Covariance is frozen to original K1, supplied by a separate frozen network.
Each resulting predictive distribution is still a coherent full-RGB Gaussian.
This isolates mean learning; it is not a new full-GMM likelihood fit.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from gmmd.experiments import single_segment_recovery as R
from gmmd.experiments import conditional_mean_teacher_probe as Q
from gmmd.experiments import gmm_first_training_v2 as E,gmm_first_model_v2 as M,latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_student import setup

OUT=Q.OUT/'mean_training'
ARMS=['branches','proxy']
POOL=16


def projected_mean(original,proposed,height=256,width=256,pool=POOL):
    """Orthogonal block-mean replacement; preserve all original high frequencies."""
    shape=original.shape
    old=original.reshape(-1,3,height,width);new=proposed.reshape(-1,3,height,width)
    difference=F.avg_pool2d(new-old,pool)
    correction=difference.repeat_interleave(pool,-2).repeat_interleave(pool,-1)
    return (old+correction).reshape(shape)


class MeanCovStudent(nn.Module):
    def __init__(self,device):
        super().__init__()
        self.mean_model=R.initial_model(1,device)
        self.covariance_model=E.load_model(R.SOURCE,1,device)

    def forward(self,x,t):
        with torch.no_grad():weights,original,variance,factors=self.covariance_model(x,t)
        means=projected_mean(original,self.mean_model(x,t)[1])
        return weights,means,variance,factors


def register():
    probe=json.loads((Q.OUT/'probe_result.json').read_text())
    assert probe['completed']
    # Raw proxy FAILED the original native-mean gate and is never used raw.
    # Orthogonal projection gives an exact empirical MSE identity, measured
    # here on already exposed validation roots, not a new independent test.
    first=probe['summaries']['val']['initial'];proxy=probe['summaries']['val']['proxy']
    hybrid=first['p1_excess_mse']+proxy['p16_excess_mse']-first['p16_excess_mse']
    assert hybrid<=.75*first['p1_excess_mse'] and proxy['p16_excess_mse']<=.75*first['p16_excess_mse'],'Projected mean labels failed measured gate.'
    old=json.loads((R.OUT/'protocol.json').read_text())
    sources={**old['sources'],str(Path(Q.__file__).relative_to(ROOT)):sha(Path(Q.__file__)),
             str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    assert all(sha(ROOT/rel)==h for rel,h in sources.items())
    labels={f'{s}/{seed}.npz':sha(Q.OUT/f'labels/{s}/{seed}.npz') for s in ['train','val'] for seed in E.SPLITS[s]}
    protocol=dict(stage='POOLED-MEAN CONTROLLED TRAINING; original high-frequency mean and full RGB covariance frozen, not a full-GMM likelihood fit',
        sources=sources,probe_protocol_sha256=sha(Q.OUT/'protocol.json'),probe_result_sha256=sha(Q.OUT/'probe_result.json'),
        raw_proxy_passed=probe['passed'],pool=POOL,projected_proxy_native_excess_mse=hybrid,
        label_gate='Raw teacher mean proxy failed and is NOT treated as ground truth. Pool16 is selected from the exposed validation diagnostic. Orthogonal block-mean replacement has exact empirical MSE=initial native MSE+proxy pooled MSE-initial pooled MSE; its measured risk and pooled proxy risk both improve>=25%. This adaptive validation design needs fresh final test before any population claim.',
        label_hashes=labels,splits={s:E.SPLITS[s] for s in ['train','val']},
        initial_model_sha256=sha(R.SOURCE/'models/k1/best.pt'),covariance_model_sha256=sha(R.SOURCE/'models/k1/best.pt'),
        train=dict(arms=ARMS,steps=6000,every=1000,batch=4,lr=.0002,weight_decay=.0001,seed=20261130,
            objective='Squared mean error of16x16 block averages ONLY. Branches arm uses actual independently seeded reverse-teacher endpoint;proxy arm uses only16x16 block averages of score-derived bridge-mean labels. Identical architecture/init/root and branch sequence/optimizer/budget.',
            selection='Minimum full64-root validation mean MSE against ACTUAL8 reverse-teacher endpoints/root; initial checkpoint eligible. Proxy-label error does not select checkpoints.'),
        inference='Mean=original K1 mean + nearest block lift of(pool16 new mean -pool16 original mean). High-frequency mean and covariance stay exactly original.2 small student-network forwards/image,1 full RGB Gaussian draw. Every native coordinate retains sampled noise. Zero external teacher calls before jump;16+800 fine teacher suffix unchanged. Not a compressed single-forward student.',
        evaluation=dict(seeds=E.SPLITS['val'][:16],draws=8,
            gate='At least15% reduction in BOTH native and16x16 actual-validation branch-noise-corrected mean MSE vs original K1. This only permits validation generation,not a success claim.',
            engine='Reuse unmodified Exp12 validation engine,inject only this module checkpoint loader; algorithm,noise streams,repair and cached native/equal-budget teacher reference are unchanged.',
            limits='16 exposed validation roots,no fresh test. Covariance calibration is deliberately NOT learned or repaired in this control. Improvement identifies mean contribution,not complete conditional density recovery.'),
        baseline_protocol_sha256=old['baseline_protocol_sha256'],baseline_groups=old['baseline_groups'],
        no_new_transition_collection=True,no_test=True,no_four_jump=True)
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Frozen mean-training design changed'
    else:
        B.atomic_json(path,protocol)
        for rel in sources:
            dest=OUT/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    return protocol


def labels(split,device,protocol):
    values=[]
    for seed in E.SPLITS[split]:
        path=Q.OUT/f'labels/{split}/{seed}.npz';assert sha(path)==protocol['label_hashes'][f'{split}/{seed}.npz']
        with np.load(path) as a:
            assert str(a['protocol_sha256'])==protocol['probe_protocol_sha256']
            values.append(a['proxy_residual'].reshape(-1))
    return torch.as_tensor(np.stack(values),device=device)


def eligible(first,last):
    return all(first[key]>0 and last[key]<=.85*first[key] for key in ['excess_mean_mse','pooled_excess_mean_mse16'])


@torch.no_grad()
def metrics(model,data,proxy):
    m=R.metrics(model,data)
    m['pooled_excess_mean_mse16']=m['p16_mean_mse']-m['p16_mean_noise_floor']
    errors=[]
    for lo in range(0,len(proxy),4):
        mean=model.mean_model(data['x'][lo:lo+4],data['t'][lo:lo+4])[1][:,0]
        pred=F.avg_pool2d(mean.reshape(-1,3,256,256),POOL)
        reference=F.avg_pool2d(proxy[lo:lo+4].reshape(-1,3,256,256),POOL)
        errors.extend((pred-reference).square().flatten(1).mean(1).cpu().tolist())
    m['proxy_pooled_mean_mse']=float(np.mean(errors));return m


def fit(args,protocol):
    cfg=protocol['train'];folder=OUT/'models'/args.arm;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    train=R.load_data('train',args.device);val=R.load_data('val',args.device)
    train_proxy=labels('train',args.device,protocol);val_proxy=labels('val',args.device,protocol)
    torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed']);model=MeanCovStudent(args.device)
    opt=torch.optim.AdamW(model.mean_model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    ph=sha(OUT/'protocol.json');history=[];best=float('inf');start=0;began=time.perf_counter()
    if (folder/'latest.pt').exists():
        packet=torch.load(folder/'latest.pt',map_location=args.device,weights_only=False);assert packet['protocol_sha256']==ph
        model.mean_model.load_state_dict(packet['model']);opt.load_state_dict(packet['optimizer'])
        rng.bit_generator.state=packet['rng'];torch.set_rng_state(packet['torch_rng'].cpu())
        if str(args.device).startswith('cuda'):torch.cuda.set_rng_state(packet['cuda_rng'].cpu())
        history=packet['history'];best=packet['best'];start=packet['step']
    else:
        tr=metrics(model,train,train_proxy);va=metrics(model,val,val_proxy);history=[dict(step=0,train=tr,val=va)];best=va['mean_mse']
        E.atomic_torch(folder/'best.pt',dict(model=model.mean_model.state_dict(),step=0,protocol_sha256=ph))
        B.atomic_json(folder/'history.json',history)
    for step in range(start,cfg['steps']):
        model.mean_model.train();idx=rng.integers(len(train['seeds']),size=cfg['batch']);br=rng.integers(8,size=cfg['batch'])
        target=train['y'][idx,br] if args.arm=='branches' else train_proxy[idx]
        mean=model.mean_model(train['x'][idx],train['t'][idx])[1][:,0]
        pred=F.avg_pool2d(mean.reshape(-1,3,256,256),POOL)
        truth=F.avg_pool2d(target.reshape(-1,3,256,256),POOL)
        loss=(pred-truth).square().mean();assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.mean_model.parameters(),10.);assert torch.isfinite(grad);opt.step()
        if (step+1)%cfg['every']==0:
            tr=metrics(model,train,train_proxy);va=metrics(model,val,val_proxy)
            history.append(dict(step=step+1,train=tr,val=va,seconds=time.perf_counter()-began))
            improved=va['mean_mse']<best
            if improved:best=va['mean_mse']
            packet=dict(model=model.mean_model.state_dict(),optimizer=opt.state_dict(),step=step+1,protocol_sha256=ph,
                history=history,best=best,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
            if str(args.device).startswith('cuda'):packet['cuda_rng']=torch.cuda.get_rng_state()
            E.atomic_torch(folder/'latest.pt',packet)
            if improved:E.atomic_torch(folder/'best.pt',{k:v for k,v in packet.items() if k not in ['optimizer','rng','torch_rng','cuda_rng']})
            B.atomic_json(folder/'history.json',history)
            print('MEAN TRAIN',args.arm,step+1,'actual val excess',va['excess_mean_mse'],'pool16 excess',va['pooled_excess_mean_mse16'],'proxy pooled MSE',va['proxy_pooled_mean_mse'],flush=True)
    packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False);model.mean_model.load_state_dict(packet['model'])
    tr=metrics(model,train,train_proxy);va=metrics(model,val,val_proxy)
    B.atomic_json(folder/'result.json',dict(completed=True,stage='pooled-mean train with frozen high frequencies and covariance',arm=args.arm,steps=cfg['steps'],selected_step=packet['step'],
        train=tr,val=va,initial_train=history[0]['train'],initial_val=history[0]['val'],eligible_for_generation=eligible(history[0]['val'],va),
        model_sha256=sha(folder/'best.pt'),covariance_model_sha256=protocol['covariance_model_sha256'],protocol_sha256=ph))


def load_trained(args,label):
    folder=OUT/'models'/label;result=json.loads((folder/'result.json').read_text());assert sha(folder/'best.pt')==result['model_sha256']
    packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False);assert packet['protocol_sha256']==sha(OUT/'protocol.json')
    model=MeanCovStudent(args.device).eval();model.mean_model.load_state_dict(packet['model']);model.requires_grad_(False)
    return model,result


def evaluate(args,protocol):
    loader=R.load_trained
    try:
        R.load_trained=load_trained
        R.evaluate(args,protocol)
    finally:R.load_trained=loader
    validation=json.loads((OUT/'validation/result.json').read_text())
    eligibility_path=OUT/'validation/eligibility.json'
    eligibility=json.loads(eligibility_path.read_text())
    eligibility['gate']=protocol['evaluation']['gate']
    eligibility['skipped']={label:'Failed registered native-and-pooled mean-improvement gate' for label in eligibility['skipped']}
    B.atomic_json(eligibility_path,eligibility)
    for rel,h in protocol['sources'].items():assert sha(ROOT/rel)==h and sha(OUT/'sources'/rel)==h
    summary=dict(completed=True,status='mean_only_validation_complete_needs_review' if validation.get('generated') else 'stopped_at_mean_validation_gate',validation=validation,
        protocol_sha256=sha(OUT/'protocol.json'),covariance_frozen=True,student_network_forwards_per_image=2,
        trained_accelerator=False,limits=protocol['evaluation']['limits'])
    B.atomic_json(OUT/'result.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','fit','evaluate']);p.add_argument('--device',default='cuda');p.add_argument('--arm',choices=ARMS,default='branches')
    args=p.parse_args();args.out=OUT;protocol=register()
    if args.mode!='register':
        setup(args.device);path=OUT/f'execution_{args.mode}_{args.arm if args.mode=="fit" else "all"}.json'
        state=dict(status='running',job=os.getenv('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat());B.atomic_json(path,state)
        try:{'fit':fit,'evaluate':evaluate}[args.mode](args,protocol);state.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
        except Exception as e:state.update(status='failed',error=repr(e));raise
        finally:B.atomic_json(path,state)
