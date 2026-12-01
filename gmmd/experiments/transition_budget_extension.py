"""Continue the exact Exp7 optimizer/data stream to20k steps, without new targets."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments import transition_student as S

OUT=ROOT/'outputs/exp8_transition_budget_2026-11-29'


def register(out):
    parent=json.loads((S.OUT/'protocol.json').read_text())
    protocol=dict(source_sha256=sha(Path(__file__)),engine_sha256=sha(ROOT/'gmmd/experiments/transition_student.py'),
        parent_protocol_sha256=sha(S.OUT/'protocol.json'),
        original_checkpoints={str(k):dict(latest=sha(S.OUT/f'models/k{k}/latest.pt'),best=sha(S.OUT/f'models/k{k}/best.pt')) for k in (1,4)},
        steps=20000,batch=parent['training']['batch'],validation_every=parent['training']['validation_every'],
        training='Restore saved4000-step weights, optimizer and NumPy data RNG; same old64 train/8 validation roots, loss, architecture, lr and data ordering. No oracle-condition data enter neural training. GPU roundoff may differ across devices.',
        selection='Best validation NLL among original and continued checkpoints; no test-based checkpoint selection.',
        purpose='Single budget control for premature stopping, not a hyperparameter sweep.',
        evaluation='Compare both frozen4k and extended20k checkpoints in the independent fixed-condition diagnostic.')
    path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:B.atomic_json(path,protocol);(out/'source.py').write_bytes(Path(__file__).read_bytes())
    return protocol


def fit(args,protocol):
    train=S.load_data(S.OUT,'train');val=S.load_data(S.OUT,'val')
    model=S.MixtureStudent(args.k).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.0001)
    folder=args.out/f'models/k{args.k}';folder.mkdir(parents=True,exist_ok=True)
    latest=folder/'latest.pt'
    source=latest if latest.exists() else S.OUT/f'models/k{args.k}/latest.pt'
    packet=torch.load(source,map_location=args.device,weights_only=False)
    expected=sha(args.out/'protocol.json') if source==latest else sha(S.OUT/'protocol.json')
    assert packet['protocol_sha256']==expected
    model.load_state_dict(packet['model']);optimizer.load_state_dict(packet['optimizer'])
    rng=np.random.default_rng();rng.bit_generator.state=packet['rng'];torch.set_rng_state(packet['torch_rng'].cpu())
    best=packet['best'];history=packet['history'];start=packet['step'];began=time.perf_counter()
    if not (folder/'best.pt').exists():
        original=torch.load(S.OUT/f'models/k{args.k}/best.pt',map_location='cpu',weights_only=False)
        original['parent_protocol_sha256']=original['protocol_sha256'];original['protocol_sha256']=sha(args.out/'protocol.json')
        torch.save(original,folder/'best.pt')
    for step in range(start,protocol['steps']):
        model.train();indices=rng.integers(len(train),size=protocol['batch']);branches=rng.integers(2,size=protocol['batch'])
        flip=rng.random(protocol['batch'])<.5
        state,clean,scales,times,target=S.prepare_batch(train,indices,branches,args.device,flip)
        optimizer.zero_grad(set_to_none=True);loss,nll,_=S.mixture_loss(target,model(state,clean,scales,times))
        assert torch.isfinite(loss);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.);assert torch.isfinite(grad);optimizer.step()
        if (step+1)%protocol['validation_every']==0:
            result=S.validation(model,val,args.device);improved=result['nll_per_dim']<best
            if improved:best=result['nll_per_dim']
            history.append(dict(step=step+1,train_nll=float(nll.mean()),validation=result,seconds_since_resume=time.perf_counter()-began))
            saved=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),k=args.k,step=step+1,best=best,
                history=history,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),protocol_sha256=sha(args.out/'protocol.json'),
                parent_protocol_sha256=protocol['parent_protocol_sha256'])
            tmp=folder/'latest.tmp';torch.save(saved,tmp);tmp.replace(latest)
            if improved:
                tmp=folder/'best.tmp';torch.save({k:v for k,v in saved.items() if k not in ('optimizer','rng','torch_rng')},tmp);tmp.replace(folder/'best.pt')
            B.atomic_json(folder/'history.json',history)
            print('EXTEND',args.k,step+1,'val',result['nll_per_dim'],'best',best,'seconds',round(time.perf_counter()-began,1),flush=True)
    B.atomic_json(folder/'fit_complete.json',dict(completed=True,steps=protocol['steps'],best_nll_per_dim=best,
        model_sha256=sha(folder/'best.pt'),protocol_sha256=sha(args.out/'protocol.json'),seconds=time.perf_counter()-began))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--k',type=int,choices=[1,4],required=True)
    args=p.parse_args();protocol=register(args.out);S.setup(args.device)
    state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    path=args.out/f'execution_k{args.k}.json';B.atomic_json(path,state)
    try:fit(args,protocol);state['status']='complete'
    except Exception as e:state.update(status='failed',error=repr(e));B.atomic_json(path,state);raise
    state['completed_utc']=datetime.now(timezone.utc).isoformat();B.atomic_json(path,state)


if __name__=='__main__':main()
