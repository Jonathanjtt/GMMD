"""Production-matched empirical initialization for BOTH K1 and K4; v1/v2 trials remain archived."""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from gmmd.experiments import gmm_first_model_v2 as M, latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT, sha

OUT = ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'
CENTERS = torch.tensor([[-1.,-1.,0.],[-1.,1.,0.],[1.,-1.,0.],[1.,1.,0.]])
SHIFT = torch.tensor([.4,-.25,.15])


def data(k, count, gen, device, fixed=None):
    s = torch.rand(count,generator=gen)*2-1 if fixed is None else torch.full((count,),float(fixed))
    labels = torch.randint(k,(count,),generator=gen)
    center = (CENTERS if k==4 else torch.tensor([[.3,.1,-.2]]))[labels]+s[:,None]*SHIFT
    y = center[:,:,None,None]+.25*torch.randn(count,3,16,16,generator=gen)
    state = s[:,None,None,None].expand(-1,3,16,16).clone()
    return state.to(device), torch.zeros(count,4,device=device), y.to(device)


@torch.no_grad()
def assess(model, device):
    result=[]
    for i,s in enumerate((-.8,0.,.8)):
        state,times,target = data(model.k,256,torch.Generator().manual_seed(6000+i),device,s)
        parameters=model(state[:1],times[:1])
        value=float(M.nll(target.flatten(1),parameters).mean())
        true=(CENTERS if model.k==4 else torch.tensor([[.3,.1,-.2]]))+s*SHIFT
        shape=(1,model.k,3*16*16)
        means=true[:,:,None,None].expand(-1,-1,16,16).reshape(shape).to(device)
        oracle=(torch.full((1,model.k),-np.log(model.k),device=device),means,
                torch.full(shape,.25**2,device=device),torch.zeros(1,model.k,3*16*16,4,device=device))
        optimum=float(M.nll(target.flatten(1),oracle).mean())
        predicted=parameters[1].reshape(model.k,3,16,16).mean((2,3)).cpu().numpy()
        error=min(float(np.square(predicted[list(p)]-true.numpy()).mean()**.5)
                  for p in itertools.permutations(range(model.k)))
        probabilities=parameters[0].exp()[0].cpu().numpy()
        result.append(dict(condition=s,nll=value,oracle_nll=optimum,gap=value-optimum,
                           center_rmse=error,weights=probabilities.tolist(),means=predicted.tolist(),
                           weight_l1=float(np.abs(probabilities-1/model.k).sum())))
    return dict(conditions=result,max_gap=max(r['gap'] for r in result),
                max_center_rmse=max(r['center_rmse'] for r in result),
                max_weight_l1=max(r['weight_l1'] for r in result))


def run(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    folder=args.out/'sanity';folder.mkdir(parents=True,exist_ok=True)
    protocol=dict(source_sha256=sha(Path(__file__)),model_sha256=sha(Path(M.__file__)),
        density_source_sha256=sha(ROOT/'gmmd/experiments/transition_student.py'),steps=args.steps,
        cases=['k1_data_init','k4_random','k4_data_init'],conditional=True,
        rule='Fresh targets every update; fixed held-out conditions; data initialization uses a separate training sample only. Full-network unmodified NLL/D gradients.',
        gate=dict(max_gap=.03,max_center_rmse=.12,max_weight_l1=.25),
        limits='Small synthetic conditional density. Passing does not establish real-image learnability or sample sufficiency.')
    p=folder/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:
        B.atomic_json(p,protocol)
        (folder/'source.py').write_bytes(Path(__file__).read_bytes())
        (folder/'model_source.py').write_bytes(Path(M.__file__).read_bytes())
    cases={}
    for name,k,initialization in [('k1_data_init',1,True),('k4_random',4,False),('k4_data_init',4,True)]:
        path=folder/f'{name}.json'
        if path.exists():
            case=json.loads(path.read_text());assert case['protocol_sha256']==sha(p)
            cases[name]=case;continue
        torch.manual_seed(1100+k)
        model=M.Student(k,width=8).to(args.device)
        init=None
        if initialization:
            _,_,targets=data(k,512,torch.Generator().manual_seed(51211),args.device)
            init=M.initialize_from_samples(model,targets.cpu().numpy())
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.0001)
        gen=torch.Generator().manual_seed(991+k)
        history=[dict(step=0,validation=assess(model,args.device))]
        started=time.perf_counter()
        for step in range(args.steps):
            model.train();state,times,target=data(k,8,gen,args.device)
            optimizer.zero_grad(set_to_none=True)
            loss=M.nll(target.flatten(1),model(state,times)).mean()
            assert torch.isfinite(loss)
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            assert torch.isfinite(grad);optimizer.step()
            if (step+1)%500==0:
                model.eval();value=assess(model,args.device)
                history.append(dict(step=step+1,validation=value))
                B.atomic_json(folder/'progress.json',dict(case=name,step=step+1,validation=value,job=os.getenv('SLURM_JOB_ID')))
                print('SANITY',name,step+1,'gap',value['max_gap'],'centers',value['max_center_rmse'],flush=True)
        model.eval();final=assess(model,args.device)
        criteria=protocol['gate']
        passed=all(final[key]<=limit for key,limit in criteria.items())
        case=dict(protocol_sha256=sha(p),completed=True,passed=passed,initialization=init,
                  final=final,history=history,seconds=time.perf_counter()-started)
        B.atomic_json(path,case)
        torch.save(dict(model=model.state_dict(),protocol_sha256=sha(p),case=name),folder/f'{name}.pt')
        cases[name]=case
    passed=cases['k1_data_init']['passed'] and cases['k4_data_init']['passed']
    B.atomic_json(folder/'result.json',dict(completed=True,passed=passed,protocol_sha256=sha(p),
        real_training_initialization='training-only empirical RGB clustering',cases=cases,
        next_action='Proceed to single real transition collection/training' if passed else 'Stop real jobs; inspect optimization failure'))
    print('SANITY GATE',passed,flush=True)
    if not passed:raise RuntimeError('Known conditional density gate failed; real teacher jobs must not run')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=2500)
    run(p.parse_args())
