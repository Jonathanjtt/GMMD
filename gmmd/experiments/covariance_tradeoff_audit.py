"""Cached Exp14 diagonal/factor counterfactuals; no fitting or teacher calls."""
import argparse
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from gmmd.experiments import batched_covariance_training as C
from gmmd.experiments import conditional_mean_training as Q
from gmmd.experiments import single_segment_recovery as R
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_student import setup

OUT=ROOT/'outputs/exp15_fixed_diagonal_2026-11-30'


def replace_covariance(initial,proposed,kind):
    w,mu,d,u=initial;_,_,newd,newu=proposed
    if kind=='initial':return initial
    if kind=='adapted':return w,mu,newd,newu
    if kind=='restore_diagonal':return w,mu,d,newu
    if kind=='restore_factors':return w,mu,newd,u
    if kind=='preserve_marginals':
        total=d+u.square().sum(-1)
        norm=newu.square().sum(-1)
        shrink=(.95*total/norm.clamp_min(torch.finfo(norm.dtype).tiny)).sqrt().clamp_max(1)
        factors=newu*shrink[...,None]
        return w,mu,total-factors.square().sum(-1),factors
    raise ValueError(kind)


def register():
    sources={**json.loads((C.OUT/'rank4/protocol.json').read_text())['sources'],
        str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    checkpoints={f'rank{rank}/{arm}/{name}':sha(C.OUT/f'rank{rank}/diagnostic/{arm}/{name}.pt')
        for rank in [4,16] for arm in ['native','composite'] for name in ['best','latest']}
    protocol=dict(stage='TRAINING-ROOT COUNTERFACTUAL ONLY; diagonal/factor attribution, not new fitting or held-out performance',
        sources=sources,checkpoints=checkpoints,mean_checkpoint_sha256=sha(Q.OUT/'models/proxy/best.pt'),
        roots=R.E.SPLITS['train'][:4],branches=8,
        interventions=['initial','adapted','restore_diagonal','restore_factors','preserve_marginals'],
        decomposition='Native NLL/D=diagonal-only Gaussian NLL/D+exact low-rank correction. All counterfactuals retain exactly the selected Exp13 mean.',
        limits='Counterfactuals reuse exposed training roots and learned checkpoints. They do not establish generalization, image quality, an accelerator or optimal covariance capacity.',
        no_teacher=True,no_test=True)
    OUT.mkdir(exist_ok=True);folder=OUT/'counterfactual';folder.mkdir(exist_ok=True)
    path=folder/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:
        B.atomic_json(path,protocol)
        for rel in sources:
            dest=folder/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    return protocol


class Counterfactual(nn.Module):
    def __init__(self,reference,adapted,kind):
        super().__init__();self.reference=reference;self.adapted=adapted;self.kind=kind

    def forward(self,x,t):return replace_covariance(self.reference(x,t),self.adapted(x,t),self.kind)


@torch.no_grad()
def run(args,protocol):
    folder=OUT/'counterfactual';data=R.load_data('train',args.device,protocol['roots'])
    reference=Q.load_trained(args,'proxy')[0].eval();records=[]
    for rank in [4,16]:
        for arm in ['native','composite']:
            adapted=C.CovarianceStudent(args.device,rank).eval()
            path=C.OUT/f'rank{rank}/diagnostic/{arm}/latest.pt'
            assert sha(path)==protocol['checkpoints'][f'rank{rank}/{arm}/latest']
            packet=torch.load(path,map_location=args.device,weights_only=False)
            assert packet['protocol_sha256']==sha(C.OUT/f'rank{rank}/protocol.json')
            adapted.covariance.load_state_dict(packet['model'])
            for kind in protocol['interventions']:
                model=Counterfactual(reference,adapted,kind).eval();metrics=R.metrics(model,data)
                diagonal=[];correction=[];marginal=[]
                for i in range(len(data['seeds'])):
                    w,mu,d,u=model(data['x'][i:i+1],data['t'][i:i+1]);y=data['y'][i].double()
                    diag=.5*(math.log(2*math.pi)+d[0,0].double().log()+(y-mu[0,0].double()).square()/d[0,0].double()).mean()
                    total=R.M.nll(y,(w,mu,d,u)).mean()
                    diagonal.append(float(diag));correction.append(float(total-diag));marginal.append(float((d+u.square().sum(-1)).mean()))
                row=dict(rank=rank,arm=arm,step=packet['step'],intervention=kind,metrics=metrics,
                    diagonal_nll=float(np.mean(diagonal)),lowrank_nll_correction=float(np.mean(correction)),
                    mean_marginal_variance=float(np.mean(marginal)))
                records.append(row)
                print('COUNTERFACTUAL',rank,arm,kind,'native/calibration',metrics['native'],metrics['calibration_error'],flush=True)
    for rel,digest in protocol['sources'].items():assert sha(ROOT/rel)==digest
    B.atomic_json(folder/'result.json',dict(completed=True,records=records,protocol_sha256=sha(folder/'protocol.json'),
        limits=protocol['limits'],finished_utc=datetime.now(timezone.utc).isoformat()))
    lines=['# 已有权重的协方差替换诊断','','仅4个已见训练条件；不代表泛化或生成质量。',
        '','|rank|原训练目标|替换|原生NLL|对角项|低秩修正|区域方差校准误差|',
        '|---|---|---|---:|---:|---:|---:|']
    for row in records:
        m=row['metrics'];lines.append(f"|{row['rank']}|{row['arm']}|{row['intervention']}|{m['native']:.6f}|{row['diagonal_nll']:.6f}|{row['lowrank_nll_correction']:.6f}|{m['calibration_error']:.6f}|")
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['register','run']);parser.add_argument('--device',default='cuda')
    args=parser.parse_args();protocol=register()
    if args.mode=='register':print('Registered counterfactual audit');return
    setup(args.device);state=dict(status='running',job=os.getenv('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    path=OUT/'counterfactual/execution.json';B.atomic_json(path,state)
    try:run(args,protocol);state.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:state.update(status='failed',error=repr(error));raise
    finally:B.atomic_json(path,state)


if __name__=='__main__':main()
